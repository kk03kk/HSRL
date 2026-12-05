"""Bind a visible Discover row to the server's current candidate order."""

from geometry import Rectangle
from hero_screen import color_regions


def discover_regions(image, count):
    if not 1 <= count <= 10:
        return ()
    width, height = image.size
    minimum_width, minimum_height = (.12, .29) if count <= 4 else (.045, .18)
    # The tighter green range excludes gold animations and most card art.
    for hue, saturation, value, close in (((35, 81), 160, 185, 7), ((35, 112), 95, 100, 5)):
        boxes = sorted((box for box, _ in color_regions(image, hue=hue, saturation=saturation, value=value, close=close)
                        if minimum_width * width < box.width < .30 * width
                        and minimum_height * height < box.height < .63 * height
                        and .18 * height < box.y < .48 * height and .30 < box.width / box.height < 1),
                       key=lambda box: box.x)
        if aligned_row(boxes, count, width, height):
            return tuple(Rectangle(box.x + round(box.width * .30), box.y + round(box.height * .25),
                                   round(box.width * .40), round(box.height * .30)) for box in boxes)
    return ()


def aligned_row(boxes, count, width, height):
    if len(boxes) != count or max(box.y for box in boxes) - min(box.y for box in boxes) > .045 * height:
        return False
    if abs((boxes[0].center[0] + boxes[-1].center[0]) / 2 - width / 2) > .10 * width:
        return False
    neighbors = tuple(zip(boxes, boxes[1:]))
    if neighbors:
        gaps = [right.center[0] - left.center[0] for left, right in neighbors]
        if (min(gaps) < width * (.15 if count <= 4 else .055) or max(gaps) > 1.20 * min(gaps)
                or any(left.overlaps(right) for left, right in neighbors)):
            return False
    return True


def discover_frame(capture, observation):
    binding = capture.binding
    context = observation.interaction
    ids = tuple(card.entity_id for card in observation.choices)
    if (context is None or context.choice_type != 'GENERAL' or context.protocol != 'server_single'
            or context.owner != observation.local_player_id or context.request_id != binding.request
            or observation.client_task_list is not None or not observation.ready or observation.options_pending
            or not binding.match or binding.phase != 'choice' or observation.phase != binding.phase
            or (observation.game_id, observation.build, observation.revision, observation.log_position)
            != (binding.game_id, binding.build, binding.revision, binding.cursor)
            or ids != binding.choices or len(ids) != len(set(ids))
            or any(not card.card_id or card.position != slot for slot, card in enumerate(observation.choices, 1))):
        raise ValueError('Discover capture does not match the current owned request')
    boxes = discover_regions(capture.image, len(ids))
    if not boxes:
        raise ValueError('A complete visible Discover row is not ready')
    return capture.frame({f'entity:{eid}': box for eid, box in zip(ids, boxes, strict=True)})
