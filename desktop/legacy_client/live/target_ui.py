"""Target preview checks adapted from the legacy modal and board detectors."""

import numpy as np


def targeting_arrow(image):
    """Look for a row of similar red dashes, rather than red card art."""
    import cv2

    width = min(1000, image.width)
    height = round(image.height * width / image.width)
    rgb = np.asarray(image.convert('RGB').resize((width, height)))
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (((hue < 8) | (hue > 170)) & (saturation > 150) & (value > 110)).astype('uint8')
    mask[:round(height * .25)] = 0
    mask[round(height * .88):] = 0
    mask[:, :round(width * .25)] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    parts = [(center, w, h) for (_, _, w, h, area), center in zip(stats[1:], centers[1:])
             if .025 * width < w < .12 * width and .015 * height < h < .14 * height
             and .65 < w / h < 2.8 and area > .42 * w * h]
    for i, (origin, w, h) in enumerate(parts):
        for other, _, _ in parts[i + 1:]:
            vector = other - origin
            distance = np.linalg.norm(vector)
            if distance < w * .6:
                continue
            axis = vector / distance
            normal = (-axis[1], axis[0])
            line = sorted(np.dot(center - origin, axis) for center, cw, ch in parts
                          if .65 < cw / w < 1.55 and .65 < ch / h < 1.55
                          and abs(np.dot(center - origin, normal)) < max(4, height * .012))
            if len(line) >= 3 and line[-1] - line[0] > width * .12:
                gaps = np.diff(line)
                if min(gaps) > w * .6 and max(gaps) < w * 2 and max(gaps) / min(gaps) < 1.8:
                    return True
    return False


def board_body(image, point):
    """Read both edges of the calibrated minion frame in multiple bands."""
    def measured_center(color):
        width, height = image.size
        x, y = point[0] * width, point[1] * height
        # The inherited 2560x1600 minion bounds are centred on the slot.
        w, h = width * .0725, height * .153
        left, top = x - w / 2, y - height * .078
        start = max(0, round(left - w * .08))
        stop = min(width, round(left + w * 1.08))
        pairs = []
        for low, high in ((.22, .34), (.35, .47), (.48, .60), (.61, .73)):
            patch = image.crop((start, round(top + low * h), stop, round(top + high * h)))
            pixels = np.asarray(patch.convert('RGB' if color else 'L'), dtype=np.float32)
            if color:
                gradient = np.max(np.abs(pixels[:, 2:] - pixels[:, :-2]), axis=2)
            else:
                gradient = np.abs(np.diff(pixels, axis=1))
            columns = np.flatnonzero((gradient.mean(axis=0) >= 10) & ((gradient > 12).mean(axis=0) >= .35))
            columns = columns + start + (1. if color else .5)
            lo = columns[columns <= left + w * .28]
            hi = columns[columns >= left + w * .72]
            if len(lo) and len(hi) and .65 * w <= hi[-1] - lo[0] <= 1.18 * w:
                pairs.append((lo[0], hi[-1]))
        if len(pairs) < 3:
            return None
        center = float(np.median(np.mean(pairs, axis=1)))
        if (np.any(np.ptp(pairs, axis=0) > w * .22) or abs(center - x) > w * .15
                or any(not a + 3 < x < b - 3 for a, b in pairs)):
            return None
        return center

    return measured_center(False) or measured_center(True)


def preview_pose(image, snapshot, binding, geometry):
    preview = snapshot.get('target_preview')
    data = snapshot['client']
    request = data.get('interaction') or {}
    if (not preview or binding.kind != 'target' or binding.target != binding.source
            or request.get('authority') != 'pinned_server_option' or request.get('mode') != 'target'
            or request.get('owner') != data.get('local_player_id') or request.get('request_id') != binding.choice_id
            or request.get('source_entity') != preview['source']['entity_id']
            or not any(c['entity_id'] == binding.target for c in data.get('board', ()))
            or not any(c['entity_id'] == binding.target for c in data.get('choices', ()))):
        return None
    points, _ = geometry.locations(snapshot)
    hit = points.get('entity:' + str(binding.target))
    if hit is None:
        return None
    # The inserted card animates under the arrow. Its border is not needed:
    # the hit itself must contain a body centred on the post-insertion slot.
    center = board_body(image, hit)
    if center is None:
        return None
    return hit, (center,)


def matching_centers(prior, current, width):
    return max(abs(a - b) for a, b in zip(prior, current)) <= width * .0035


def stable_preview_pose(first, second, snapshot, binding, geometry):
    if not targeting_arrow(first):
        return None
    prior = preview_pose(first, snapshot, binding, geometry)
    current = preview_pose(second, snapshot, binding, geometry)
    # Animated borders can breathe by a few pixels. The slot pitch is 8.1%
    # of the window width and cannot be crossed by this tolerance.
    if prior and current and matching_centers(prior[1], current[1], second.width):
        return current
    return None
