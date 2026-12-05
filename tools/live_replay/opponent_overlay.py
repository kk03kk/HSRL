"""Bind compact opponent labels to exact portrait anchors of a current client frame."""

from dataclasses import dataclass

from geometry import Rectangle, current_frame
from legacy_protocol.model import Phase
from public_opponents import visible_opponents


@dataclass(frozen=True)
class Badge:
    player_id: int
    hero_entity: int
    area: Rectangle
    tier: int | None
    score: int | None

    @property
    def text(self):
        tier = f"{self.tier}本" if self.tier is not None else None
        score = str(self.score) if self.score is not None else None
        return " · ".join(value for value in (tier, score) if value is not None)


def overlaps(left, right):
    return (left.x < right.x + right.width and right.x < left.x + left.width
            and left.y < right.y + right.height and right.y < left.y + left.height)


def opponent_badges(state, observation, frame, *, foreground, monotonic_now, visible_names=None,
                    ratings=None, season_id=None, rating_now=None):
    """Names and `portrait:<entity>` regions must come from this observed match."""
    if (observation.mode != "GT_BATTLEGROUNDS" or observation.phase not in (Phase.RECRUIT, Phase.COMBAT)
            or not observation.ready or observation.options_pending or frame.origin is None
            or frame.log_position is None or frame.log_position != state.power_lines
            or state.revision != observation.revision or observation.game_id != f"power-{state.generation}"
            or state.build != observation.build or state.mode != observation.mode
            or state.local_player_id != observation.local_player_id
            or not current_frame(frame, observation, foreground=foreground, now=monotonic_now)):
        return ()
    opponents = visible_opponents(state, observation)
    matched = (ratings.match(visible_names or {}, season_id=season_id, now=rating_now)
               if ratings is not None and rating_now is not None else {})
    portraits = {hero.hero_entity: frame.regions.get(f"portrait:{hero.hero_entity}") for hero in opponents}
    anchors = {eid: rect for eid, rect in portraits.items() if rect is not None and rect.within(*frame.viewport)}
    badges = []
    for hero in opponents:
        portrait = anchors.get(hero.hero_entity)
        rank = matched.get(hero.player_id)
        score = rank.score if rank is not None else None
        if portrait is None or (hero.tavern_tier is None and score is None):
            continue
        if any(overlaps(portrait, other) for eid, other in anchors.items() if eid != hero.hero_entity):
            continue
        size = max(17, min(34, round(portrait.height * .55)))
        width = size * (4 if score is not None and hero.tavern_tier is not None else 3)
        area = Rectangle(portrait.x + portrait.width + max(4, portrait.width // 10),
                         portrait.center[1] - size // 2, width, size)
        if area.within(*frame.viewport) and not any(overlaps(area, other) for other in anchors.values()):
            badges.append(Badge(hero.player_id, hero.hero_entity, area, hero.tavern_tier, score))
    return tuple(badge for badge in badges
                 if all(badge is other or not overlaps(badge.area, other.area) for other in badges))
