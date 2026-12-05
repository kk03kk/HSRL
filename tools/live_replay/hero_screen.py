"""Detect the owned hero portrait row and its separate confirmation stage."""

from dataclasses import dataclass
from time import monotonic

from geometry import Rectangle
from hero_selection import owned_hero_offer
from lobby_screen import RacePanelRead, hero_banner_rows, race_panel_region, text_polygons


def color_regions(image, *, hue, saturation, value, close, search=None):
    # The archived detector used HSV in OpenCV's 0–179 hue units. Work at a
    # bounded resolution, with PIL's 0–255 hue units, then map back to pixels.
    import numpy as np
    from PIL import Image
    from scipy import ndimage

    width, height = image.size
    scale = min(1.0, 1040 / width)
    hsv = np.asarray(image.resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR).convert('HSV'))
    h, s, v = np.moveaxis(hsv, -1, 0)
    lo, hi = (round(x * 255 / 179) for x in hue)
    mask = (h >= lo) & (h <= hi) & (s >= saturation) & (v >= value)
    if search is not None:
        top, bottom, left, right = search
        low, high = round(top * mask.shape[0]), round(bottom * mask.shape[0])
        start, end = round(left * mask.shape[1]), round(right * mask.shape[1])
        mask[:low] = False
        mask[high:] = False
        mask[:, :start] = False
        mask[:, end:] = False
    if close > 1:
        mask = ndimage.binary_closing(mask, structure=np.ones((close, close), dtype=bool))
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=count + 1)
    for label, region in enumerate(ndimage.find_objects(labels), 1):
        if region is None or areas[label] < 30:
            continue
        rows, columns = region
        left, top = round(columns.start / scale), round(rows.start / scale)
        right, bottom = round(columns.stop / scale), round(rows.stop / scale)
        yield Rectangle(left, top, right - left, bottom - top), areas[label] / (scale * scale)


def portrait_row(image, count):
    if count not in (2, 3, 4):
        return ()
    width, height = image.size
    colour = dict(hue=(130, 174), saturation=65, value=55, close=5)
    for search in (None, (.28, .54, .10, .90)):
        boxes = sorted((box for box, _ in color_regions(image, **colour, search=search)
                        if .09 * width < box.width < .24 * width and .20 * height < box.height < .55 * height
                        and .20 * height < box.y < .50 * height), key=lambda box: box.x)
        if aligned_portraits(boxes, count, width, height):
            return tuple(boxes)
    return ()


def aligned_portraits(boxes, count, width, height):
    if len(boxes) != count:
        return False
    centers = [box.center[0] for box in boxes]
    gaps = [right - left for left, right in zip(centers, centers[1:])]
    if (any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])) or max(gaps) > 1.20 * min(gaps)
            or abs((centers[0] + centers[-1]) / 2 - width / 2) > .10 * width
            or max(box.y for box in boxes) - min(box.y for box in boxes) > .035 * height
            or max(box.width for box in boxes) > 1.25 * min(box.width for box in boxes)
            or max(box.height for box in boxes) > 1.20 * min(box.height for box in boxes)):
        return False
    return True


def selected_portraits(image, portraits):
    selected = set()
    for halo, area in color_regions(image, hue=(35, 90), saturation=160, value=160, close=1):
        for slot, box in enumerate(portraits):
            w, h = box.width, box.height
            if (.65 * w < halo.width < 1.45 * w and .55 * h < halo.height < 1.5 * h
                    and box.x - .20 * w < halo.x < box.x + .15 * w
                    and box.y - .35 * h < halo.y < box.y + .12 * h
                    and halo.x + halo.width > box.x + .55 * w and halo.y + halo.height > box.y + .55 * h
                    and area > .025 * w * h):
                selected.add(slot)
    return selected


def confirmation_button(image):
    width, height = image.size
    boxes = [box for box, _ in color_regions(image, hue=(88, 125), saturation=65, value=100, close=5,
                                             search=(.70, .90, .40, .60))
             if .045 * width < box.width < .17 * width and .02 * height < box.height < .10 * height]
    return boxes[0] if len(boxes) == 1 else None


def capture_scope(capture, observation):
    b = capture.binding
    context = observation.interaction
    if (not owned_hero_offer(observation) or context is None or context.request_id != b.request
            or b.phase != 'choice' or not b.match or observation.client_task_list is not None
            or (observation.game_id, observation.build, observation.revision, observation.log_position)
            != (b.game_id, b.build, b.revision, b.cursor)
            or tuple(c.entity_id for c in observation.choices) != b.choices
            or len(set(b.choices)) != len(b.choices)
            or any(c.card_type != 'HERO' or not c.card_id or c.position != slot
                   for slot, c in enumerate(observation.choices, 1))):
        raise ValueError('Current pixels do not belong to a complete owned hero offer')
    v = capture.viewport
    return (b.stream, b.match, b.game_id, b.build, b.request, b.choices, tuple(c.card_id for c in observation.choices),
            v['window'], v['origin'], capture.image.size, v.get('process_id'), v.get('dpi'))


@dataclass(frozen=True)
class HeroPortraits:
    scope: tuple
    boxes: tuple[Rectangle, ...]

    @classmethod
    def read(cls, capture, observation):
        scope = capture_scope(capture, observation)
        boxes = portrait_row(capture.image, len(capture.binding.choices))
        if not boxes or selected_portraits(capture.image, boxes):
            raise ValueError('Current hero row is not visible as a complete unselected offer')
        return cls(scope, boxes)

    def selection_frame(self, capture, observation, race_panel):
        if capture_scope(capture, observation) != self.scope:
            raise ValueError('The hero offer changed')
        if selected_portraits(capture.image, self.boxes):
            raise ValueError('An existing selection must be resolved before choosing again')
        boxes = portrait_row(capture.image, len(self.boxes))
        if (not boxes or any(abs(current.center[0] - prior.center[0]) > .08 * prior.width
                             or abs(current.center[1] - prior.center[1]) > .08 * prior.height
                             for prior, current in zip(self.boxes, boxes, strict=True))):
            raise ValueError('The measured hero row moved')
        regions = {f'entity:{cid}': Rectangle(box.x + round(.30 * box.width), box.y + round(.20 * box.height),
                                               round(.40 * box.width), round(.25 * box.height))
                   for cid, box in zip(capture.binding.choices, boxes, strict=True)}
        if any(race_panel.overlaps(region) for region in regions.values()):
            raise ValueError('The race panel covers an offered hero hit region')
        regions['panel:available_races'] = race_panel
        return capture.frame(regions)

    def confirmation_frame(self, capture, observation):
        if capture_scope(capture, observation) != self.scope:
            raise ValueError('Selection and confirmation do not belong to the same hero offer')
        selected = selected_portraits(capture.image, self.boxes)
        confirm = confirmation_button(capture.image)
        if len(selected) != 1 or confirm is None:
            raise ValueError('A unique selected portrait and enabled confirmation must be visible')
        slot, = selected
        return capture.frame({'control:confirm': confirm}, selected=(capture.binding.choices[slot],))


@dataclass(frozen=True)
class HeroOpening:
    portraits: HeroPortraits
    area: Rectangle
    race_panel: RacePanelRead
    read_at: float

    @classmethod
    def read(cls, capture, observation, ocr, *, clock=monotonic):
        portraits = HeroPortraits.read(capture, observation)
        detected = text_polygons(capture.image, ocr)
        area = race_panel_region(capture.image, ocr, detected=detected)
        frame = portraits.selection_frame(capture, observation, area)
        race_panel = RacePanelRead.read(capture.image, frame, ocr, banner=hero_banner_rows(detected))
        return cls(portraits, area, race_panel, max(capture.finished_at, clock()))

    def selection_inputs(self, capture, observation):
        if capture.started_at <= self.read_at:
            raise ValueError('The decision needs a new capture after the race panel was read')
        frame = self.portraits.selection_frame(capture, observation, self.area)
        self.race_panel.for_same_match(capture.image, frame)
        return frame, {'foreground': frame.window, 'hero_image': capture.image, 'race_panel': self.race_panel}
