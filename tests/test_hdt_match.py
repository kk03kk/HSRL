import json
from datetime import datetime, timezone

import pytest

from tools.hdt_match import compare


def test_hdt_match_requires_unique_time_and_hero_not_matching_outcome(tmp_path):
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    client = dict(game_id="sample", hero=dict(card_id="hero"),
                  board=[dict(card_id=k, attack=1, health=2) for k in "aba"])
    for name, data in (("result", dict(game_id="sample", placement="3")),
                       ("status", dict(client=client)), ("session", dict(started_at=stamp.timestamp()))):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    history = tmp_path / "history.xml"
    units = "".join(f'<Minion><CardId>{key}</CardId><Tags Tag="47" Value="1"/>'
                    '<Tags Tag="45" Value="2"/></Minion>' for key in "aab")
    game = (f'<Game Hero="hero" StartTime="{stamp.isoformat()}" Duos="false" FriendlyGame="false" '
            f'Placemenent="1" Rating="100" RatingAfter="118"><FinalBoard>{units}</FinalBoard></Game>')
    history.write_text(f'<History>{game}{game.replace("hero", "other")}</History>')
    row = compare(tmp_path, history)
    assert not row["placement_matches"] and row["rating_change"] == 18
    assert row["same_units_any_order"] == 3 and row["same_card_in_slot"] == 1
    for extra in [game * 2, game.replace("00:00:00", "00:02:00"), game.replace('Duos="false"', 'Duos="true"')]:
        history.write_text(f"<History>{extra}</History>")
        with pytest.raises(ValueError, match="expected one"):
            compare(tmp_path, history)
