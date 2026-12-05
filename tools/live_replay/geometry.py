"""Resolve a model intent against verified regions of one Windows capture."""

from dataclasses import dataclass
import hashlib

from legacy_protocol.magnetic import magnetic_context
from legacy_protocol.model import Kind
from model_actions import Intent, targeted_spell
from transactions import Transaction


@dataclass(frozen=True)
class Rectangle:
    x: int
    y: int
    width: int
    height: int

    @property
    def center(self):
        return self.x + self.width // 2, self.y + self.height // 2

    def within(self, width, height):
        return (self.width > 0 and self.height > 0 and self.x >= 0 and self.y >= 0
                and self.x + self.width <= width and self.y + self.height <= height)

    def contains(self, point):
        x, y = point
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def overlaps(self, other):
        return (self.x < other.x + other.width and other.x < self.x + self.width
                and self.y < other.y + other.height and other.y < self.y + self.height)


@dataclass(frozen=True)
class PixelSample:
    region: Rectangle
    sha256: str

    @staticmethod
    def crop(image, region, origin=(0, 0)):
        x, y = region.x - origin[0], region.y - origin[1]
        return image.crop((x, y, x + region.width, y + region.height)).convert("RGB")

    @classmethod
    def from_image(cls, image, region):
        if not region.within(*image.size) or min(region.width, region.height) < 5:
            raise ValueError("A hand region does not contain enough current pixels")
        patch = cls.crop(image, region)
        if max(hi - lo for lo, hi in patch.getextrema()) < 12:
            raise ValueError("A hand region has no independent visual detail")
        return cls(region, hashlib.sha256(patch.tobytes()).hexdigest())

    def matches(self, image, origin):
        local = Rectangle(self.region.x - origin[0], self.region.y - origin[1], self.region.width, self.region.height)
        return (local.within(*image.size)
                and hashlib.sha256(self.crop(image, self.region, origin).tobytes()).hexdigest() == self.sha256)


@dataclass(frozen=True)
class FrameProof:
    window: int
    build: str
    session: str
    game_id: str
    revision: int
    ui_revision: int
    observed_at: float
    viewport: tuple[int, int]
    regions: dict[str, Rectangle]
    selected: tuple[int, ...] = ()
    origin: tuple[int, int] | None = None
    match_token: str | None = None
    log_position: int | None = None
    hand_samples: dict[int, PixelSample] | None = None
    process_id: int | None = None
    dpi: int | None = None
    slot_samples: dict[str, dict[int, PixelSample]] | None = None


@dataclass(frozen=True)
class Gesture:
    frame: FrameProof
    kind: str
    start: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    press_samples: tuple[PixelSample, ...] = ()


def current_frame(frame, observation, *, foreground, now, max_age=.35):
    return (frame.window and frame.window == foreground and frame.build == observation.build
            and frame.game_id == observation.game_id and frame.revision == observation.revision
            and (frame.log_position is None or frame.log_position == observation.log_position)
            and frame.ui_revision == observation.ui_revision and 0 <= now - frame.observed_at <= max_age)


def plan(intent: Intent, transaction: Transaction, current, frame: FrameProof, *, foreground, now,
         max_age=.35, confirm_choice=False):
    """Plan one gesture. Receipt matching and driver validation occur separately."""
    if (not current_frame(frame, current, foreground=foreground, now=now, max_age=max_age)
            or not transaction.still_authorized(frame.session, current) or intent.action != transaction.action
            or intent.placement != transaction.placement):
        raise ValueError("Current client, frame and action authorization do not agree")
    action = intent.action
    if action.kind == Kind.END and action.evidence == "verified_phase_wait":
        return Gesture(frame, "wait")

    def point(key):
        rect = frame.regions.get(key)
        if rect is None or not rect.within(*frame.viewport):
            raise ValueError(f"Required verified region is absent or outside the client: {key}")
        center = rect.center
        if any(other.contains(center) for name, other in frame.regions.items() if name != key):
            raise ValueError(f"Region has an ambiguous center: {key}")
        return center

    source_key = f"entity:{action.source}"
    if action.kind == Kind.CHOOSE:
        if confirm_choice:
            if (frame.selected != (action.source,) or current.interaction is None
                    or current.interaction.request_id != action.choice_id
                    or current.interaction.display_state in ("waiting", "hidden")
                    or tuple(card.entity_id for card in current.choices)
                    != tuple(card.entity_id for card in transaction.before.choices)):
                raise ValueError("The exact selected choice and held request are not witnessed")
            return Gesture(frame, "confirm", point("control:confirm"))
        return Gesture(frame, "select", point(source_key))
    if action.kind in (Kind.BUY, Kind.SELL, Kind.PLAY):
        press_samples = ()
        zone = {Kind.PLAY: 'hand', Kind.BUY: 'shop', Kind.SELL: 'board'}[action.kind]
        ids = [card.entity_id for card in sorted(getattr(current, zone), key=lambda card: card.position)]
        captured_row = frame.slot_samples is not None and zone in ('shop', 'board')
        if transaction.timewarp is None and (action.source in ids or captured_row):
            samples = ((frame.slot_samples or {}).get(zone) if zone != 'hand' else frame.hand_samples)
            if samples is not None:
                if action.source not in ids or set(ids) != samples.keys():
                    raise ValueError(f"The {zone} pixel proof does not cover the current entities")
                slot = ids.index(action.source)
                neighbors = ids[max(0, slot - 1):slot + 2]
                if any(samples[eid].region != frame.regions.get(f"entity:{eid}") for eid in neighbors):
                    raise ValueError(f"The current {zone} hit regions disagree with their pixel proof")
                press_samples = tuple(samples[eid] for eid in neighbors)
            elif zone == 'hand' and len(ids) > 10:
                raise ValueError("An expanded hand requires current visual evidence for every slot")
            elif captured_row:
                raise ValueError(f"A {zone} action requires current visual evidence for its source row")
        if action.kind == Kind.BUY:
            destination = "drop:hand"
        elif action.kind == Kind.SELL:
            destination = "drop:sell"
        elif intent.placement is None and targeted_spell(current, action):
            destination = f"entity:{action.target}"
        elif action.interaction and action.interaction.placement == "magnetize":
            if not magnetic_context(current, action):
                raise ValueError("Magnetic play has no authorized friendly host")
            host = f"entity:{action.target}"
            host_x, _ = point(host)
            box = frame.regions[host]
            destination = f"magnetize:{action.target}"
            drop_x, drop_y = point(destination)
            board_ids = [card.entity_id for card in current.board]
            position = board_ids.index(action.target)
            left_neighbor = point(f"entity:{board_ids[position - 1]}")[0] if position else -1
            if not (left_neighbor < drop_x < host_x and box.y <= drop_y < box.y + box.height):
                raise ValueError("Magnetic drop is not in the verified gap left of its host")
        elif intent.placement is not None and any(
            card.entity_id == action.source and card.card_type == "MINION" for card in current.hand
        ):
            destination = f"placement:{intent.placement}"
        elif intent.placement == 0 and action.target is None:
            destination = "drop:cast"
        else:
            raise ValueError("Play requires separately validated target or insertion geometry")
        start, end = point(source_key), point(destination)
        if start == end:
            raise ValueError("Source and destination resolve to the same point")
        return Gesture(frame, "drag", start, end, press_samples)
    if action.kind in (Kind.REFRESH, Kind.FREEZE, Kind.UPGRADE, Kind.HERO_POWER, Kind.ACTIVATE):
        key = source_key if action.source is not None else f"control:{action.kind}"
        if action.target is None:
            return Gesture(frame, "click", point(key))
    raise ValueError("The requested action requires a different verified interaction sequence")
