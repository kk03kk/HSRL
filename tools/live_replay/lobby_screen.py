"""Recognize the Chinese 37.2 solo Battlegrounds lobby from saved pixels."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from statistics import fmean
from time import perf_counter


def clean(text):
    return re.sub(r"[\W_]+", "", text)


def solo_start(rows):
    # The archived HSAI title/start checks remain necessary. The release's
    # eight-player caption distinguishes solo from a Duos start button.
    blockers = {"重新连接", "连接失败", "验证码", "正在匹配", "取消匹配", "搜寻对手", "寻找对手", "发生错误", "确定", "确认"}
    if any(score >= .85 and clean(text) in blockers for text, score, _ in rows):
        return None
    zones = {
        "title": (.24, 0., .54, .12),
        "solo": (.12, .71, .62, .89),
        "start": (.65, .65, .95, .90),
    }
    labels = {"title": {"酒馆战棋"}, "solo": {"八位参赛选手只有一位可以胜出"}, "start": {"开始", "开始匹配"}}
    proven = {}
    for kind, names in labels.items():
        left, top, right, bottom = zones[kind]
        matching = [(x, y) for text, score, (x, y) in rows if score >= .90 and clean(text) in names
                    and left < x < right and top < y < bottom]
        if len(matching) != 1:
            return None
        proven[kind] = matching[0]
    return proven


def load_ocr():
    from rapidocr import RapidOCR
    return RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 2,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 1})


def text_polygons(image, engine):
    import numpy as np
    from PIL import Image

    width = min(image.width, 1280)
    sample = image.convert("RGB").resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    detected = engine(np.asarray(sample), use_det=True, use_cls=True, use_rec=True)
    if detected is None or detected.txts is None or detected.boxes is None:
        return ()
    return tuple((text, score, tuple((x / sample.width, y / sample.height) for x, y in box))
                 for text, score, box in zip(detected.txts, detected.scores, detected.boxes, strict=True))


def visible_text(image, engine):
    return tuple((text, score, (fmean(x for x, _ in box), fmean(y for _, y in box)))
                 for text, score, box in text_polygons(image, engine))


def race_panel_region(image, engine, *, detected=None):
    """Find a unique labeled race list so the crop can be read independently."""
    from geometry import Rectangle
    from hero_selection import RACE_HEADERS, RACE_NAMES

    rows = []
    for text, score, box in text_polygons(image, engine) if detected is None else detected:
        xs, ys = zip(*box)
        left, right = round(min(xs) * image.width), round(max(xs) * image.width)
        top, bottom = round(min(ys) * image.height), round(max(ys) * image.height)
        if right > left and bottom > top:
            rows.append((clean(text), score, Rectangle(left, top, right - left, bottom - top)))
    rows.sort(key=lambda row: row[2].x)
    headings = []
    for i, (label, confidence, box) in enumerate(rows):
        if confidence < .88 or not label:
            continue
        for header in RACE_HEADERS:
            if not (label.startswith(header) or header.startswith(label)):
                continue
            text, parts = label, [box]
            for part, credibility, continuation in rows[i + 1:]:
                if text.startswith(header):
                    break
                last = parts[-1]
                if (credibility >= .88 and 0 <= continuation.x - last.x - last.width <= box.height
                        and abs(continuation.center[1] - box.center[1]) <= .50 * box.height):
                    joined = text + part
                    if header.startswith(joined) or joined.startswith(header):
                        parts.append(continuation)
                        text = joined
            if text.startswith(header):
                headings.append((header, text, parts))
    if len(headings) != 1:
        raise ValueError('A unique available-races heading is not visible')
    header, label, parts = headings[0]
    head, last = parts[0], parts[-1]
    height = max(part.height for part in parts)
    below = [box for text, _, box in rows
             if any(name in text for name in RACE_NAMES) and head.center[1] + .55 * height < box.center[1] <= head.y + 6 * height
             and box.x < last.x + last.width + 4 * height and box.x + box.width > head.x - 4 * height]
    if not below and label == header:
        raise ValueError('The available-races list is not visible next to its heading')
    parts.extend(below)
    pad = max(4, round(.25 * height))
    left, top = max(0, min(b.x for b in parts) - pad), max(0, min(b.y for b in parts) - pad)
    right, bottom = min(image.width, max(b.x + b.width for b in parts) + pad), min(image.height, max(b.y + b.height for b in parts) + pad)
    return Rectangle(left, top, right - left, bottom - top)


def hero_banner_rows(detected):
    """Use the HSAI banner's title and single centered roster line."""
    from hero_selection import HERO_OFFER_HEADER, races_from_panel

    rows = [(text, score, (fmean(x for x, _ in box), fmean(y for _, y in box))) for text, score, box in detected]
    headings = [row for row in rows if row[0].strip() == HERO_OFFER_HEADER and row[1] >= .95
                and .42 <= row[2][0] <= .58 and .09 <= row[2][1] <= .15]
    if len(headings) != 1:
        return ()
    heading, = headings
    x, y = heading[2]
    below = [row for row in rows if abs(row[2][0] - x) < .055 and .023 <= row[2][1] - y <= .075]
    if len(below) != 1:
        return ()
    try:
        races_from_panel((heading, *below))
    except ValueError:
        return ()
    return (heading, *below)


def available_races_crop(image, frame):
    area = frame.regions.get("panel:available_races")
    if image.size != frame.viewport or area is None or not area.within(*frame.viewport):
        raise ValueError("The race panel does not belong to this capture")
    bounds = (area.x, area.y, area.x + area.width, area.y + area.height)
    return image.crop(bounds).convert("RGB")


def panel_identity(frame):
    area = frame.regions["panel:available_races"]
    return (frame.window, frame.build, frame.session, frame.game_id, frame.match_token, frame.origin, frame.viewport,
            frame.process_id, frame.dpi, area)


def race_panel_lines(crop, engine):
    """Recognize complete lines so split detections retain their neighboring text."""
    import numpy as np
    from PIL import ImageOps

    sample = ImageOps.grayscale(crop).convert("RGB")
    detected = engine(np.asarray(sample), use_det=True, use_cls=False, use_rec=False)
    if detected is None or detected.boxes is None:
        return ()
    boxes = []
    for box in detected.boxes:
        x, y = zip(*box)
        left, top, right, bottom = int(min(x)), int(min(y)), int(max(x)), int(max(y))
        if right > left and bottom > top:
            boxes.append(((top + bottom) / 2, left, top, right, bottom))
    bands = []
    for box in sorted(boxes):
        if not bands or box[0] - bands[-1][0][0] > .45 * (box[4] - box[2]):
            bands.append([])
        bands[-1].append(box)
    rows = []
    for band in bands:
        left = min(box[1] for box in band)
        top = min(box[2] for box in band)
        right = max(box[3] for box in band)
        bottom = max(box[4] for box in band)
        margin = max(3, (bottom - top) // 8)
        line = sample.crop((max(0, left - margin), max(0, top - margin),
                            min(sample.width, right + margin), min(sample.height, bottom + margin)))
        read = engine(np.asarray(line), use_det=False, use_cls=False, use_rec=True)
        if read is not None and read.txts and len(read.txts) == len(read.scores) == 1:
            rows.append((read.txts[0], read.scores[0],
                         ((left + right) / (2 * sample.width), (top + bottom) / (2 * sample.height))))
    return tuple(rows)


@dataclass(frozen=True)
class RacePanelRead:
    identity: tuple
    fingerprint: str
    text: tuple

    @classmethod
    def read(cls, image, frame, engine, *, banner=()):
        from hero_selection import races_from_panel

        crop = available_races_crop(image, frame)
        rows = banner or race_panel_lines(crop, engine)
        try:
            races_from_panel(rows)
        except ValueError:
            rows = visible_text(crop, engine)
            races_from_panel(rows)
        return cls(panel_identity(frame), hashlib.sha256(crop.tobytes()).hexdigest(), rows)

    def for_same_match(self, image, frame):
        """Carry the match's fixed tribe roster across fresh frames and animated pixels."""
        if self.identity != panel_identity(frame) or image.size != frame.viewport:
            raise ValueError("The race panel belongs to a different match or viewport")
        return self.text


def main():
    from PIL import Image

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--images", type=Path, nargs=2, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    ocr = load_ocr()
    hits = []
    for path in args.images:
        with Image.open(path) as image:
            started = perf_counter()
            found = solo_start(visible_text(image, ocr))
            elapsed_ms = round((perf_counter() - started) * 1000, 2)
            hits.append({"image": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "pixels": image.size, "observed": found, "ocr_ms": elapsed_ms})
    first, second = (row["observed"] for row in hits)
    stable = False
    if first is not None and second is not None and hits[0]["sha256"] != hits[1]["sha256"]:
        stable = all(abs(left - right) <= .004 for key in first for left, right in zip(first[key], second[key], strict=True))
    result = {"mode": "screen evidence", "stable_solo_start": stable, "input_sent": False, "samples": hits}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stable_solo_start": stable, "ocr_ms": [row["ocr_ms"] for row in hits]}))


if __name__ == "__main__":
    main()
