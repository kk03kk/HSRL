"""Research capture of the complete frozen PPO microbatch, including its loss."""

import ast
from contextlib import nullcontext
from pathlib import Path
from textwrap import dedent, indent

import torch


START = "            out = model_output(model, *x, args.precision)"
END = "            if args.defer_metrics:"


def play_group_entropy(prob):
    """Count ordinary plays once per hand slot. Keep distinct magnetize targets."""
    if prob.ndim != 2 or prob.shape[1] != 335:
        raise ValueError("Unexpected 37.2 action layout")
    play = prob[:, 46:174].reshape(-1, 16, 8).sum(-1)
    groups = torch.cat((prob[:, :46], play, prob[:, 174:]), dim=-1)
    return -(groups * groups.clamp_min(torch.finfo(groups.dtype).tiny).log()).sum(-1).mean()


def prepare_loss_block(block, ctx):
    if getattr(ctx, "kl_anchor", None):
        pattern = "distribution(ref.logits, x[2])"
        if block.count(pattern) != 1 or block.count("+ anchor * anchor_kl") != 1:
            raise ValueError("Unrecognized parent KL loss")
        block = block.replace(pattern, "distribution(ref.logits.float() / args.temperature, x[2])")
        block = "anchor = _parent_coef\nreference = _parent_ref\n" + block
    objective = getattr(ctx, "recipe", {}).get("entropy_objective", "action")
    if objective == "play-group-v1":
        pattern = "entropy = -(prob * logp).sum(-1).mean()"
        if block.count(pattern) != 1:
            raise ValueError("Unrecognized entropy loss")
        ctx.trainer._play_group_entropy = play_group_entropy
        block = block.replace(pattern, "entropy = _play_group_entropy(prob)")
    elif objective != "action":
        raise ValueError("Unknown entropy objective")
    return block


class MicrobatchGraph:
    def __init__(self, model, eager, args, x, y, rows):
        self.parameters = tuple(model.parameters())
        assert all(p.grad is None for p in self.parameters)
        self.x = tuple(t.detach().clone() for t in x)
        self.y = {k: t.detach().clone() for k, t in y.items()}
        self.stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            for _ in range(2):
                model.zero_grad(set_to_none=True)
                eager(model, None, self.x, self.y, args, 0.0, rows)
        current.wait_stream(self.stream)
        model.zero_grad(set_to_none=True)
        self.first_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.first_graph, stream=self.stream):
            self.first_metrics = eager(model, None, self.x, self.y, args, 0.0, rows)
        self.gradients = tuple(p.grad for p in self.parameters)
        assert all(g is not None for g in self.gradients)
        torch._foreach_zero_(self.gradients)
        self.add_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.add_graph, stream=self.stream):
            self.add_metrics = eager(model, None, self.x, self.y, args, 0.0, rows)
        assert all(p.grad is g for p, g in zip(self.parameters, self.gradients, strict=True))

    def __call__(self, x, y, first):
        for target, value in zip(self.x, x, strict=True):
            target.copy_(value)
        for key, target in self.y.items():
            target.copy_(y[key])
        return self.replay(first)

    def replay(self, first):
        if first:
            self.first_graph.replay()
            for parameter, grad in zip(self.parameters, self.gradients, strict=True):
                parameter.grad = grad
            return self.first_metrics
        assert all(p.grad is g for p, g in zip(self.parameters, self.gradients, strict=True))
        self.add_graph.replay()
        return self.add_metrics


def enable_microbatch_graph(ctx, *, indexed_inputs=False, weight_casts=None, strict_replay=False):
    if not ctx.main_model_only or ctx.arguments.precision != "bf16":
        raise ValueError("PPO microbatch capture requires a headless BF16 policy")
    trainer = ctx.trainer
    path = Path(trainer.__file__)
    source = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "update")
    body = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    if strict_replay:
        guard = 'before["log_ratio_rms"] > 0.03 or before["max_abs_log_ratio"] > 0.15'
        assert body.count(guard) == 1
        body = body.replace(guard, 'before["log_ratio_rms"] >= 1e-5 or before["max_abs_log_ratio"] >= 5e-4')
    assert body.count(START) == 1
    begin = body.index(START)
    finish = body.index(END, begin)
    block = dedent(body[begin:finish])
    assert block.endswith("values = torch.stack((pg, vf, aux, entropy, anchor_kl, fraction, loss)).detach()\n")
    block = prepare_loss_block(block, ctx)
    helper = "def _eager_micro(model, reference, x, y, args, anchor, rows):\n"
    exec(compile(helper + indent(block + "return n, values\n", "    "), str(path), "exec"), vars(trainer))
    eager = trainer._eager_micro
    graph = None

    def micro(model, reference, x, y, args, anchor, rows, first):
        nonlocal graph
        if anchor or len(rows) != args.minibatch or len(x[0]) != args.microbatch:
            return eager(model, reference, x, y, args, anchor, rows)
        if weight_casts is not None:
            weight_casts.refresh()
        if graph is None:
            assert first
            with weight_casts if weight_casts is not None else nullcontext():
                graph = MicrobatchGraph(model, eager, args, x, y, rows)
        return graph(x, y, first)

    trainer._captured_micro = micro
    dispatch = "            n, values = _captured_micro(model, reference, x, y, args, anchor, rows, start == 0)\n"
    if indexed_inputs:
        # For a resident rollout the gather can write straight into the captured
        # graph inputs. A partial minibatch still needs its actual loss divisor.
        def indexed(model, reference, batch, ids, args, anchor, rows, first):
            if (graph is None or anchor or not isinstance(ids, torch.Tensor)
                    or len(ids) != args.microbatch or len(rows) != args.minibatch):
                x, y = trainer.index_tensors(batch, ids)
                return micro(model, reference, x, y, args, anchor, rows, first)
            if weight_casts is not None:
                weight_casts.refresh()
            for key, target in zip(("features", "cards", "mask"), graph.x, strict=True):
                torch.index_select(batch[key], 0, ids, out=target)
            for key, target in graph.y.items():
                torch.index_select(batch[key], 0, ids, out=target)
            return graph.replay(first)

        gather = "            x, y = index_tensors(batch, rows[start : start + args.microbatch])\n"
        assert body[:begin].endswith(gather)
        begin -= len(gather)
        trainer._indexed_micro = indexed
        dispatch = ("            n, values = _indexed_micro(model, reference, batch, "
                    "rows[start : start + args.microbatch], args, anchor, rows, start == 0)\n")
    exec(compile(body[:begin] + dispatch + body[finish:], str(path), "exec"), vars(trainer))
