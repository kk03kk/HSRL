"""Execution-only optimizations for single-field, resident V3.0 PPO."""
import ast
from copy import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from ppo_microbatch_graph import enable_microbatch_graph
from v13_performance import ORIGINAL, PolicyGraph, enable, enable_core_graph


class PolicyCasts(TorchDispatchMode):
    """Refresh BF16 graph inputs when their FP32 master parameters change."""

    def __init__(self, ctx):
        super().__init__()
        self.sources = {p.data_ptr(): p for p in ctx.model.parameters() if p.dtype == torch.float32}
        self.copies = {}
        self.dirty = False
        self.generation = 0
        ctx.optimizer.register_step_post_hook(self.invalidate)
        ctx.model.register_load_state_dict_post_hook(self.invalidate)

    def invalidate(self, *_):
        self.dirty = True
        self.generation += 1

    @torch.no_grad()
    def refresh(self):
        if self.dirty and self.copies:
            keys = list(self.copies)
            torch._foreach_copy_([self.copies[k] for k in keys], [self.sources[k] for k in keys])
        self.dirty = False

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.ops.aten._to_copy.default and kwargs.get("dtype") == torch.bfloat16:
            value = args[0]
            key = value.data_ptr()
            parameter = self.sources.get(key)
            if (parameter is not None and value.shape == parameter.shape
                    and value.stride() == parameter.stride() and value.device == parameter.device):
                # The first encounter is on the warm-up stream before graph capture.
                if key not in self.copies:
                    if torch.cuda.is_current_stream_capturing():
                        return func(*args, **kwargs)
                    with torch.inference_mode(False), torch.no_grad():
                        self.copies[key] = func(*args, **kwargs)
                # Autograd attaches this use's ToCopyBackward to a fresh wrapper;
                # the persistent storage retains no gradient history.
                return self.copies[key].detach()
        return func(*args, **kwargs)


class PrefixGraph(PolicyGraph):
    accepts_prefix = True

    def __init__(self, forward, inputs, casts):
        self.casts = casts
        self.previous = len(inputs[0])
        with casts:
            super().__init__(forward, inputs)

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, inputs):
        self.casts.refresh()
        n = len(inputs[0])
        for target, value in zip(self.inputs, inputs, strict=True):
            target[:n].copy_(value)
            if n < self.previous:
                target[n:self.previous].zero_()
        self.previous = n
        self.graph.replay()
        return self.output


def enable_sampling_buckets(ctx, casts):
    """Use calibrated BF16 shapes only for sampling; replay uses the 256-row reference."""
    from taverngym.entity_policy import EntityPolicy

    model = ctx.model
    full = model.forward
    graphs = {}
    checked = {}
    disabled = set()
    hits = {w: 0 for w in (32, 64, 96, 224)}
    checks = {w: 0 for w in hits}

    class ActiveEncoder(torch.nn.Module):
        def __init__(self, width):
            super().__init__()
            self.width = width
            self.encoder = model.encoder

        def forward(self, tokens, *, src_key_padding_mask):
            encoded = self.encoder(tokens[:self.width], src_key_padding_mask=src_key_padding_mask[:self.width])
            return F.pad(encoded, (0, 0, 0, 0, 0, len(tokens) - self.width))

    def encoder_graph(width, inputs):
        # Share parameters, cached embeddings, and the unmodified policy heads.
        # The global-token projection must see the original 256-row GEMM shape.
        view = copy(model)
        view._modules = model._modules.copy()
        view.encoder = ActiveEncoder(width)

        def fixed_projections(*values):
            wide = tuple(F.pad(t, (0, 0, 0, model.width_per_forward - width)) for t in values)
            output = EntityPolicy.forward(view, *wide)
            return type(output)(*(t[:width] for t in output))

        return PrefixGraph(fixed_projections, inputs, casts)

    def forward(x, cards, mask):
        n = len(x)
        if (not torch.is_inference_mode_enabled() or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16 or n > 224):
            return full(x, cards, mask)
        width = next(w for w in hits if w >= n)
        if width in disabled:
            return full(x, cards, mask)
        inputs = (x, cards, mask)
        key = (width, tuple(t.dtype for t in inputs))
        if key not in graphs:
            padded = tuple(F.pad(t, (0, 0, 0, width - n)) for t in inputs)
            graphs[key] = encoder_graph(width, padded)
        result = graphs[key](inputs)
        result = type(result)(*(t[:n] for t in result))
        if checked.get(key) != casts.generation:
            reference = full(x, cards, mask)
            checks[width] += 1
            # These are the two tensors consumed by the rollout. Run the check
            # before multinomial, so falling back never consumes an extra draw.
            if not (torch.equal(result.logits, reference.logits) and torch.equal(result.value, reference.value)):
                disabled.add(width)
                return reference
            checked[key] = casts.generation
        hits[width] += 1
        return result

    model.forward = forward
    ctx.bucket_stats = lambda: dict(hits=hits.copy(), checks=checks.copy(), disabled=sorted(disabled))


def install_sampler(trainer, acquire_storage=None):
    path = Path(trainer.__file__)
    source = path.read_text(encoding="utf8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "sample")
    body = "\n".join(source.splitlines()[node.decorator_list[0].lineno - 1:node.end_lineno])
    start = body.index("                    features, cards, masks = (")
    end = body.index("                    forward_start", start)
    body = body[:start] + """                    if len(pending) == 1:
                        features, cards, masks = pending[0][1:4]
                    else:
                        features, cards, masks = (np.concatenate([p[k] for p in pending]) for k in (1, 2, 3))
                    device_inputs = tuple(torch.from_numpy(v).to("cuda", non_blocking=True)
                                          for v in (features, cards, masks))
""" + body[end:]
    start = body.index("                    dist = torch.distributions.Categorical")
    end = body.index(ORIGINAL, start) + len(ORIGINAL)
    # Categorical normalizes with logsumexp, then softmax for multinomial. Keep
    # both operations and the RNG shape identical, transfer validation in-band.
    body = body[:start] + """                    logits = result.logits.float() / temperature
                    normalized = logits - logits.logsumexp(dim=-1, keepdim=True)
                    probs = normalized.softmax(-1)
                    # An invalid softmax row is all NaNs. Sampling a harmless placeholder
                    # lets the existing host finite check reject it before arena.step.
                    picked = torch.multinomial(probs.nan_to_num(nan=1.), 1, generator=generator)
                    logp = normalized.gather(1, picked).squeeze(1)
                    values = torch.stack((picked[:, 0].float(), logp, result.value.float())).cpu().numpy()
                    selected, logp, value = values[0].astype(np.int64), values[1], values[2]
                    if not masks[np.arange(len(selected)), selected].all():
                        raise RuntimeError("Sampler selected an illegal action")""" + body[end:]
    if acquire_storage is not None:
        trainer._acquire_rollout_storage = acquire_storage
        column_start = body.index("    columns = ")
        column_end = body.index("    trajectories = ", column_start)
        body = body[:column_start] + "    storage = _acquire_rollout_storage()\n" + body[column_end:]
        device_line = "                    device_inputs = tuple("
        body = body.replace(device_line, "                    features, cards, masks = storage.reserve(features, cards, masks)\n" + device_line)
        begin = body.index("                    for column, data in zip(")
        end = body.index("                    cursor = 0", begin)
        body = body[:begin] + "                    storage.record(selected, logp, value)\n" + body[end:]
        concat = "    batch = {k: np.concatenate(rows) for k, rows in columns.items()}"
        assert body.count(concat) == 1
        body = body.replace(concat, "    batch = storage.batch()")
        # In the usual case every slot has a decision. Store directly from
        # the native read-only bytes into the writable, contiguous rollout.
        mask_line = "                    feats = np.frombuffer"
        body = body.replace(mask_line, "                    take = slice(None) if choice.all() else choice\n" + mask_line)
        body = body.replace("OBS_FLOATS)[choice]", "OBS_FLOATS)[take]").replace("OBS_CARDS)[choice]", "OBS_CARDS)[take]")
        body = body.replace("feats, cards, masks[choice]", "feats, cards, masks[take]")
    exec(compile(body, str(path), "exec"), vars(trainer))


def install_kl(trainer):
    original = trainer.policy_kl

    @torch.no_grad()
    def policy_kl(model, batch, rows, microbatch, precision, *, defer_metrics=False, temperature=1.):
        if not defer_metrics or not isinstance(rows, torch.Tensor):
            return original(model, batch, rows, microbatch, precision, defer_metrics=defer_metrics,
                            temperature=temperature)
        summaries = []
        for ids in rows.split(microbatch):
            x = [batch[key].index_select(0, ids) for key in ("features", "cards", "mask")]
            out = trainer.model_output(model, *x, precision)
            action = batch["actions"].index_select(0, ids).unsqueeze(1)
            selected = F.log_softmax(out.logits.float() / temperature, dim=-1).gather(1, action)
            delta = selected.squeeze(1) - batch["old_logp"].index_select(0, ids)
            summaries.append(torch.stack((trainer.approximation(delta).sum(), delta.square().sum(),
                                          delta.abs().max())))
        values = torch.stack(summaries).double()
        total, square, largest = torch.stack((values[:, 0].sum(), values[:, 1].sum(),
                                               values[:, 2].max())).tolist()
        if not np.isfinite([total, square, largest]).all():
            raise RuntimeError("Nonfinite policy log ratio")
        return dict(kl=total / len(rows), log_ratio_rms=(square / len(rows))**.5, max_abs_log_ratio=largest)
    trainer.policy_kl = policy_kl


def overlap_digest(ctx):
    """Hash the finalized immutable arrays while PPO consumes its device copy."""
    trainer = ctx.trainer
    path = Path(trainer.__file__)
    source = path.read_text(encoding="utf8")
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "finish_batch")
    body = ast.get_source_segment(source, node)
    synchronous = ("    digest = hashlib.sha256()\n    for array in batch.values():\n"
                   "        digest.update(memoryview(array))")
    if body.count(synchronous) != 1 or body.count('"rollout_sha256": digest.hexdigest()') != 1:
        raise ValueError("Unrecognized frozen rollout digest")
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rollout-hash")

    def digest(arrays):
        result = hashlib.sha256()
        for value in arrays:
            result.update(memoryview(value))
        return result.hexdigest()

    trainer._submit_digest = lambda batch: pool.submit(digest, tuple(batch.values()))
    body = body.replace(synchronous, "    pending = _submit_digest(batch)")
    body = body.replace('"rollout_sha256": digest.hexdigest()', '"_pending_digest": pending')
    exec(compile(body, str(path), "exec"), vars(trainer))

    def finish(metrics):
        metrics["rollout_sha256"] = metrics.pop("_pending_digest").result()

    ctx.finish_rollout = finish


def install(ctx, *, learner_casts=False, reuse_storage=True, sampling_buckets=True):
    if not ctx.main_model_only or not ctx.arguments.resident_rollout:
        raise ValueError("V3.0 throughput path requires the resident main policy")
    enable(ctx)
    casts = PolicyCasts(ctx)
    enable_core_graph(ctx, lambda f, x: PrefixGraph(f, x, casts))
    if sampling_buckets:
        enable_sampling_buckets(ctx, casts)
    if reuse_storage:
        from v3_rollout_storage import install_storage
        acquire_storage = install_storage(ctx)
    else:
        acquire_storage = None
    install_sampler(ctx.trainer, acquire_storage)
    install_kl(ctx.trainer)
    enable_microbatch_graph(ctx, indexed_inputs=True, weight_casts=casts if learner_casts else None,
                            strict_replay=sampling_buckets)
    overlap_digest(ctx)

