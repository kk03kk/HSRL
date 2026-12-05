"""Research capture of the complete frozen PPO microbatch, including its loss."""

import ast
from pathlib import Path
from textwrap import dedent, indent

import torch


START = "            out = model_output(model, *x, args.precision)"
END = "            if args.defer_metrics:"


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
        if first:
            self.first_graph.replay()
            for parameter, grad in zip(self.parameters, self.gradients, strict=True):
                parameter.grad = grad
            return self.first_metrics
        assert all(p.grad is g for p, g in zip(self.parameters, self.gradients, strict=True))
        self.add_graph.replay()
        return self.add_metrics


def enable_microbatch_graph(ctx):
    if not ctx.main_model_only or ctx.arguments.precision != "bf16":
        raise ValueError("PPO microbatch capture requires a headless BF16 policy")
    trainer = ctx.trainer
    path = Path(trainer.__file__)
    source = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "update")
    body = "\n".join(source.splitlines()[node.lineno - 1:node.end_lineno])
    assert body.count(START) == 1
    begin = body.index(START)
    finish = body.index(END, begin)
    block = dedent(body[begin:finish])
    assert block.endswith("values = torch.stack((pg, vf, aux, entropy, anchor_kl, fraction, loss)).detach()\n")
    helper = "def _eager_micro(model, reference, x, y, args, anchor, rows):\n"
    exec(compile(helper + indent(block + "return n, values\n", "    "), str(path), "exec"), vars(trainer))
    eager = trainer._eager_micro
    graph = None

    def micro(model, reference, x, y, args, anchor, rows, first):
        nonlocal graph
        if anchor or len(rows) != args.minibatch or len(x[0]) != args.microbatch:
            return eager(model, reference, x, y, args, anchor, rows)
        if graph is None:
            assert first
            graph = MicrobatchGraph(model, eager, args, x, y, rows)
        return graph(x, y, first)

    trainer._captured_micro = micro
    dispatch = "            n, values = _captured_micro(model, reference, x, y, args, anchor, rows, start == 0)\n"
    exec(compile(body[:begin] + dispatch + body[finish:], str(path), "exec"), vars(trainer))
