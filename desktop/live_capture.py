"""Pair a physical client viewport with one freshly bracketed log snapshot."""

from dataclasses import asdict, dataclass
import hashlib
from io import BytesIO
from time import monotonic


@dataclass(frozen=True)
class CaptureBinding:
    stream: str
    match: str
    game_id: str
    build: str
    revision: int
    ui_revision: int
    cursor: int
    phase: str
    turn: int | None
    request: int | None
    choices: tuple[int, ...]
    hand_count: int
    board_count: int = 0
    shop_count: int = 0
    outcome: str | None = None

    @property
    def sample_key(self):
        return self.stream, self.match, self.phase, self.turn, self.request, self.choices, self.outcome

    @property
    def layout_keys(self):
        if self.phase != "recruit":
            return set()
        return {(self.build, zone, count) for zone, count in
                (("hand", self.hand_count), ("board", self.board_count), ("shop", self.shop_count))}


@dataclass(frozen=True)
class ClientCapture:
    image: object
    binding: CaptureBinding
    viewport: dict
    started_at: float
    finished_at: float
    rendered_zones: dict | None = None

    def frame(self, regions, *, selected=(), hand=None, shop=None, board=None):
        """Attach regions proved by a detector consuming this image."""
        from geometry import FrameProof, PixelSample

        if any(not region.within(*self.image.size) for region in regions.values()):
            raise ValueError("A detected region is outside the captured client")
        b = self.binding
        samples = {}
        for zone, cards in (("hand", hand), ("shop", shop), ("board", board)):
            if cards is None:
                continue
            ordered = tuple(sorted(cards, key=lambda card: card.position))
            expected = tuple(sorted((card.entity_id, card.position, card.card_id) for card in ordered))
            rendered = (self.rendered_zones or {}).get(zone, {})
            if (b.phase != "recruit" or getattr(b, f"{zone}_count") != len(ordered)
                    or len(ordered) != len({card.entity_id for card in ordered})
                    or [card.position for card in ordered] != list(range(1, len(ordered) + 1))
                    or not rendered.get("ready") or rendered.get("capture_consistent") is False
                    or tuple(map(tuple, rendered.get("expected", ()))) != expected
                    or tuple(map(tuple, rendered.get("observed", ()))) != expected):
                raise ValueError(f"Current {zone} entities and client playback do not agree")
            boxes = [regions.get(f"entity:{card.entity_id}") for card in ordered]
            if (any(box is None for box in boxes)
                    or any(boxes[i].center[0] >= boxes[i + 1].center[0] for i in range(len(boxes) - 1))
                    or any(box.overlaps(other) for i, box in enumerate(boxes) for other in boxes[i + 1:])):
                raise ValueError(f"Current {zone} requires distinct visible hit regions in slot order")
            samples[zone] = {card.entity_id: PixelSample.from_image(self.image, box)
                             for card, box in zip(ordered, boxes, strict=True)}
        return FrameProof(self.viewport["window"], b.build, b.stream, b.game_id, b.revision, b.ui_revision,
                          self.started_at, self.image.size, regions.copy(), selected=selected,
                          origin=self.viewport["origin"], match_token=b.match, log_position=b.cursor,
                          hand_samples=samples.get("hand"), process_id=self.viewport.get("process_id"),
                          dpi=self.viewport.get("dpi"), slot_samples=samples)


def capture_client(window, log, binding, *, clock=monotonic, grab=None):
    from legacy_protocol.client_objects import bind_capture

    if binding is None or log.capture_binding(refresh=False) != binding:
        return None, "awaiting_paired_log"
    viewport = window.current()
    if viewport is None or not window.clear_for_capture(viewport):
        return None, "client_pixels_not_clear"
    x, y = viewport["origin"]
    width, height = viewport["width"], viewport["height"]
    before_layout = log.capture_layout(binding)
    try:
        if grab is None:
            from PIL import ImageGrab

            grab = ImageGrab.grab
        with window.physical_coordinates() as physical:
            if not physical:
                return None, "physical_coordinates_unavailable"
            started = clock()
            image = grab(bbox=(x, y, x + width, y + height), all_screens=True).convert("RGB")
            finished = clock()
    except (ImportError, OSError):
        return None, "client_capture_unavailable"
    if image.size != (width, height):
        return None, "client_capture_size_changed"
    if window.current() != viewport or not window.clear_for_capture(viewport):
        return None, "client_pixels_changed_during_capture"
    if log.capture_binding() != binding:
        return None, "log_cursor_changed_during_capture"
    if not 0 <= clock() - started <= .35:
        return None, "client_capture_expired"
    layout = bind_capture(before_layout, log.capture_layout(binding))
    return ClientCapture(image, binding, viewport, started, finished, layout), "paired"


class CaptureJournal:
    def __init__(self, directory, *, max_frames=160, max_bytes=128 * 1024 * 1024):
        self.directory = directory
        self.max_frames = max_frames
        self.max_bytes = max_bytes
        self.sampled = set()
        self.layouts = set()
        self.choice_samples = set()
        self.count = 0
        self.bytes = 0
        self.full = False

    def layout_keys(self, binding, viewport, rendered_zones, *, captured=False):
        size = tuple((viewport or {}).get(key) for key in ("width", "height", "dpi"))
        usable = set()
        for build, zone, count in binding.layout_keys:
            facts = (rendered_zones or {}).get(zone, {})
            if not facts.get("ready") or (captured and not facts.get("capture_consistent")):
                continue
            expected = tuple(map(tuple, facts.get("expected", ())))
            if (expected != tuple(map(tuple, facts.get("observed", ()))) or len(expected) != count
                    or sorted(slot for _, slot, _ in expected) != list(range(1, count + 1))
                    or len({eid for eid, _, _ in expected}) != count or any(not card_id for _, _, card_id in expected)):
                continue
            usable.add((build, *size, zone, count))
        return usable

    def due(self, binding, *, viewport=None, rendered_zones=None, choice_offer=False):
        return (not self.full and binding is not None and self.count < self.max_frames and self.bytes < self.max_bytes
                and (binding.sample_key not in self.sampled or
                     bool(self.layout_keys(binding, viewport, rendered_zones) - self.layouts) or
                     (choice_offer and binding.sample_key not in self.choice_samples)))

    def save(self, capture, *, hero_portraits=(), discover_regions=None):
        layouts = self.layout_keys(capture.binding, capture.viewport, capture.rendered_zones, captured=True)
        key = capture.binding.sample_key
        new_choice = bool(hero_portraits or discover_regions) and key not in self.choice_samples
        if (not self.due(capture.binding, viewport=capture.viewport, rendered_zones=capture.rendered_zones, choice_offer=new_choice)
                or (key in self.sampled and not new_choice and not layouts - self.layouts)):
            return None
        with BytesIO() as stream:
            capture.image.save(stream, format="PNG", compress_level=3)
            data = stream.getvalue()
        if self.bytes + len(data) > self.max_bytes:
            self.full = True
            return None
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"frame-{self.count + 1:04d}.png"
        with path.open("xb") as stream:
            stream.write(data)
        self.sampled.add(key)
        self.layouts.update(layouts)
        if new_choice:
            self.choice_samples.add(key)
        self.count += 1
        self.bytes += len(data)
        return {"capture_path": str(path), "capture_sha256": hashlib.sha256(data).hexdigest(),
                "capture_bytes": len(data), "capture_size": capture.image.size,
                "capture_ms": round((capture.finished_at - capture.started_at) * 1000, 2),
                "viewport": capture.viewport, "capture_binding": asdict(capture.binding),
                "rendered_zones": capture.rendered_zones,
                "layout_rows_ready": sorted((zone, count) for *_, zone, count in layouts),
                **({"hero_portrait_candidates": tuple(asdict(box) for box in hero_portraits)} if hero_portraits else {}),
                **({"discover_candidates": {name: asdict(box) for name, box in discover_regions.items()}}
                   if discover_regions else {})}
