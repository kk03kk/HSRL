"""Check the identity and position of the lifted card in a crowded hand."""
import numpy as np

from .lobby import normalized
from .vision import pixel_motion


_axis = np.arange(-20, 21)
_radius = np.hypot(_axis[:, None], _axis)
_center = _radius <= 12
_face = _radius <= 16
_ring = (_radius >= 12) & (_radius <= 20)


def badge_signature(frame, badges):
    """Read the tier or cost badge at every calibrated ordinal."""
    signature = []
    for x, y in badges:
        if not (20 <= x < frame.width-20 and 20 <= y < frame.height-20):
            return None
        patch = np.asarray(frame.crop((x-20, y-20, x+21, y+21)).convert('RGB'), dtype=np.int16)
        r, g, b = patch.transpose(2, 0, 1)
        purple = (r > g+24) & (b > g+24) & (r > 65)
        gold = (r > 150) & (r > g+12) & (g > 74) & (g > b+34)
        white = (r > 180) & (g > 180) & (b > 170) & (np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b]) < 62)
        if purple[_face].mean() > .22 and gold[_face].mean() > .008:
            signature.append('tier')
        elif gold[_face].mean() > .52 or (white[_center].mean() > .39 and gold[_ring].mean() > .23):
            signature.append('cost')
        else:
            return None
    return tuple(signature)


def badge_row_present(frame, badges):
    return bool(badge_signature(frame, badges))


def calibrated_fan(frame, profile, count):
    """Match exactly one witnessed fan size before trusting any fixed grip."""
    layouts = profile.get('crowded_hand_badges', {})
    expected = layouts.get(str(count), ())
    if frame.size != tuple(profile['client_size']) or len(expected) != count:
        return None
    def signature_for(n, badges):
        if n not in ('11','12'):
            return badge_signature(frame,badges)
        # A zero-cost badge tilts with the card. A few pixels of white digit
        # or ring at its centre can differ even between JPEG decoders. Keep
        # every ordinal mandatory and stay inside its own calibrated badge.
        signature=[]
        for x,y in badges:
            for dx,dy in ((0,0),(0,-4),(0,4),(-4,0),(4,0),(-4,-4),(4,-4),(-4,4),(4,4)):
                result=badge_signature(frame,[(x+dx,y+dy)])
                if result:
                    signature.extend(result)
                    break
            else:
                return None
        return tuple(signature)
    signature = signature_for(str(count),expected)
    if signature and not any(signature_for(n,badges) for n,badges in layouts.items() if n != str(count)):
        return signature
    return None


def visible_hand_grip(frame, point):
    """A cheap presence cue at a sparse hand's already authorized drag point."""
    if point is None:
        return False
    x, y = round(point[0] * frame.width), round(point[1] * frame.height)
    if not (23 <= x <= frame.width-24 and 28 <= y <= frame.height-26):
        return False
    patch = np.asarray(frame.crop((x-23, y-28, x+24, y+26)).convert('RGB'), dtype=np.int16)[::2, ::2]
    # Resting cards have artwork or printed detail at the grip. The empty
    # hand tray is largely smooth even across different board cosmetics.
    return float(np.abs(np.diff(patch, axis=0)).mean()) >= 8


def hovered_title(before, after, point, wanted, ocr, *, strip=False):
    """Require the exact title above the resting fan and an actually lifted card."""
    w, h = after.size
    radius = .12 if strip else .17
    left, right = max(0, round((point[0]-radius)*w)), min(w, round((point[0]+radius)*w))
    top, bottom = (round(.65*h), round(.81*h)) if strip else (round(.49*h), round(.855*h))
    region = (left, top, right, bottom)
    if pixel_motion(before, after, region) < 2:
        return None
    matches = []
    for row in ocr.locate(after.crop(region)):
        if row['confidence'] < .92 or normalized(row['text']).casefold() != wanted:
            continue
        x = round(left + row['point'][0]*(right-left))
        y = round(top + row['point'][1]*(bottom-top))
        box = (max(0, x-round(.034*w)), max(0, y-round(.014*h)),
               min(w, x+round(.034*w)), min(h, y+round(.014*h)))
        if pixel_motion(before, after, box) > 18:
            matches.append(box)
    return matches[0] if len(matches) == 1 else None
