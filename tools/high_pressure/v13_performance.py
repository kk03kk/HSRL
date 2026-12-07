"""Reduce redundant GPU work in the frozen V1.3 PPO execution path."""
import ast
from pathlib import Path

import torch
from torch.nn import functional as F

ORIGINAL = """                    selected = picked.cpu().numpy()
                    logp = dist.log_prob(picked).cpu().numpy()
                    value = result.value.float().cpu().numpy()"""
PACKED = """                    values = torch.stack((picked.float(), dist.log_prob(picked), result.value.float())).cpu().numpy()
                    selected, logp, value = values[0].astype(np.int64), values[1], values[2]"""


def bind_economy_indices(guide):
    if guide is None or torch.is_tensor(guide.play):
        return
    for module, names in ((guide, ("buy", "play", "refresh")), (guide.parent, ("buy", "play"))):
        for name in names:
            setattr(module, name, torch.tensor(getattr(module, name), device="cuda"))


def pack_readback(trainer):
    # V1.3's 335 action IDs round-trip exactly through FP32.
    path = Path(trainer.__file__)
    source = path.read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "sample")
    sample = "\n".join(source.splitlines()[node.decorator_list[0].lineno - 1:node.end_lineno])
    if sample.count(ORIGINAL) != 1:
        raise ValueError("Frozen sampler no longer matches the readback receipt")
    compiled = compile(sample.replace(ORIGINAL, PACKED), str(path), "exec")
    exec(compiled, vars(trainer))


def enable(ctx, *, cache_cards=True, defer_metrics=True):
    from taverngym.entity_policy import _sym_log

    base = ctx.trainer.model_output
    model = ctx.model
    embed = model._embed_cards
    with torch.no_grad():
        static = _sym_log(model.static_cards)
        ids = torch.arange(model.card_id.num_embeddings, device=static.device)
    static_version = model.static_cards._version
    cache = None
    cache_valid = False

    def project(ids):
        if model.static_cards._version != static_version:
            return embed(ids)
        ids = ids.long()
        return model.card_id(ids) + model.card_static(static[ids]) + model.card_rules(model.rule_cards[ids])

    def gather(ids):
        if torch.is_grad_enabled() or cache is None or model.static_cards._version != static_version:
            return project(ids)
        return F.embedding(ids.long(), cache, padding_idx=0)

    def forward(net, features, cards, legal, precision):
        nonlocal cache, cache_valid
        if net is not model or precision != "bf16" or torch.is_grad_enabled() or not cache_cards:
            return base(net, features, cards, legal, precision)
        if not cache_valid:
            with torch.autocast("cuda", torch.bfloat16):
                projected = project(ids)
                if cache is None:
                    # Sampling runs in inference mode, KL checks run in no-grad mode.
                    with torch.inference_mode(False):
                        cache = projected.clone()
                else:
                    # CUDA Graph replay retains this buffer's address through optimizer steps.
                    cache.copy_(projected)
                cache_valid = True
        return base(net, features, cards, legal, precision)

    def invalidate(*_):
        nonlocal cache_valid
        cache_valid = False

    bind_economy_indices(ctx.guide)
    model._embed_cards = gather
    ctx.optimizer.register_step_post_hook(invalidate)
    ctx.trainer.model_output = forward
    ctx.arguments.defer_metrics = defer_metrics
    pack_readback(ctx.trainer)


class PolicyGraph:
    """Capture fixed input buffers and read the live model weights on replay."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, forward, inputs):
        self.inputs = tuple(x.detach().clone() for x in inputs)
        self.graph = torch.cuda.CUDAGraph()
        origin = torch.cuda.current_stream()
        warmup = torch.cuda.Stream()
        warmup.wait_stream(origin)
        with torch.cuda.stream(warmup), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            for _ in range(3):
                forward(*self.inputs)
        origin.wait_stream(warmup)
        # FP32 weights can change after each AdamW step, so recast them on each replay.
        with torch.cuda.graph(self.graph), torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
            self.output = forward(*self.inputs)

    @torch.inference_mode(False)
    @torch.no_grad()
    def __call__(self, inputs):
        for target, value in zip(self.inputs, inputs, strict=True):
            target.copy_(value)
        self.graph.replay()
        return self.output


def enable_core_graph(ctx, graph_factory=PolicyGraph):
    """Capture the base policy. The economic head retains its full eager batch."""
    model = ctx.model
    original = model.forward
    graphs = {}
    bind_economy_indices(ctx.guide)

    def forward(features, cards, legal):
        if (torch.is_grad_enabled() or not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16):
            return original(features, cards, legal)
        width = model.width_per_forward
        batch = features, cards, legal
        key = tuple(value.dtype for value in batch)
        graph = graphs.get(key)
        outputs = []
        for start in range(0, len(features), width):
            data = tuple(value[start:start + width] for value in batch)
            count = len(data[0])
            if count < width and not getattr(graph, "accepts_prefix", False):
                data = tuple(F.pad(value, (0, 0, 0, width - count)) for value in data)
            if graph is None:
                graph = graphs[key] = graph_factory(original, data)
            result = graph(data)
            if len(features) <= width:
                return type(result)(*(value[:count] for value in result))
            # Subsequent replays overwrite the output buffers.
            outputs.append(tuple(value[:count].clone() for value in result))
        return type(result)(*(torch.cat(parts) for parts in zip(*outputs, strict=True)))

    model.forward = forward
    ctx.arguments.defer_metrics = True


def enable_head_graph(ctx):
    """Capture the frozen unified score correction during no-gradient calls."""
    enable_core_graph(ctx)
    guide = ctx.guide
    captured_logits = getattr(guide, "apply_logits", None)
    if captured_logits is None:
        if not hasattr(guide, "delayed_actions"):
            raise ValueError("Head graph requires the unified economic policy")

        def captured_logits(features, cards, legal, logits):
            vector, support = guide.context(features, cards, legal, logits)
            return guide.revise(logits, vector, support, legal)
    eager = guide.apply
    width = ctx.config["policy_batch_size"]
    graphs = {}

    def scores(features, cards, legal, logits):
        with torch.autocast("cuda", enabled=False):
            return captured_logits(features, cards, legal, logits)

    def apply(output, features, cards, legal):
        if torch.is_grad_enabled():
            return eager(output, features, cards, legal)
        batch = features, cards, legal, output.logits
        key = tuple(tensor.dtype for tensor in batch)
        graph = graphs.get(key)
        chunks = []
        for start in range(0, len(features), width):
            data = tuple(value[start:start + width] for value in batch)
            count = len(data[0])
            if count < width:
                data = tuple(F.pad(value, (0, 0, 0, width - count)) for value in data)
            if graph is None:
                graph = graphs[key] = PolicyGraph(scores, data)
            result = graph(data)[:count]
            if len(features) <= width:
                return output._replace(logits=result)
            chunks.append(result.clone())
        return output._replace(logits=torch.cat(chunks))

    guide.apply = apply


def enable_core_packed(ctx):
    """Reuse the policy graph and transfer sampled actions, log-probs and values together."""
    enable_core_graph(ctx)
    pack_readback(ctx.trainer)


def enable_core_cache(ctx):
    """Reuse card projections across graph replays at the current weights."""
    if not ctx.main_model_only:
        raise ValueError("Cached policy graph is reserved for the headless policy")
    enable(ctx)
    enable_core_graph(ctx)
