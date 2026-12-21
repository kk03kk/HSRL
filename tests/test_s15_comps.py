"""Frozen and December S15 rules must coexist without changing the old labels."""
from collections import Counter
import json
from pathlib import Path

import pytest

from tools.hsrl_score import final_comp_report as report


CARDS = Path(__file__).resolve().parents[1] / "crates/taverngym/data/cards-37.2.json"
RULES = report.december_guides(CARDS)


def board(*names):
    return [(name, False, 2, 2, 0) for name in names]


def test_independent_project_combinations():
    pair = board("提克迪奥斯", "梦境审判官")
    assert list(report.project_combinations(pair)) == ["自伤恶魔双核"]
    four = pair + board("时空扭曲阿克蒙德", "舞蹈王子玛克扎尔")
    assert report.classify(four, RULES)[0] == report.UNFORMED
    assert list(report.project_combinations(four)) == ["自伤恶魔双核", "自伤恶魔四件"]
    assert not list(report.project_combinations(four[1:] + four[1:]))
    assert list(report.project_combinations(four + board("时空扭曲融合独行团"))) == [
        "自伤恶魔双核", "自伤恶魔四件"]
    assert list(report.project_combinations(board("硬锤英雄","偏折机器人","原型构筑机"))) == ["硬锤偏折原型"]


def test_snapshot_and_full_core_examples():
    data = json.loads(report.DEC13.read_bytes())
    assert Counter(r["tier"] for r in data["rules"].values()) == {"S": 1, "A": 7, "B": 11}
    assert len({key for r in data["rules"].values() for key in r["core"]}) == 55
    for name, rule in RULES.items():
        example = board(*rule["core"])
        assert report.classify(example, RULES)[0] == name
        assert report.classify(example[::-1], RULES)[0] == name
        assert set(rule["signature"]) <= set(rule["core"])
        for pattern in rule["patterns"] + rule["alternatives"]:
            assert len(pattern) >= 2 and set(pattern) <= set(rule["core"] + rule["support"])


def test_legacy_unchanged_and_card_binding(tmp_path):
    pirate = board("空军上将罗杰斯", "骄傲的私掠者")
    assert report.classify(pirate)[0] == "海盗 - 手速悬赏令"
    assert report.classify(pirate, RULES)[0] == report.UNFORMED
    assert len(report.GUIDES) == 13 and len(RULES) == 19
    wrong = tmp_path / "cards.json"
    wrong.write_bytes(b"{}")
    with pytest.raises(ValueError, match="frozen"):
        report.december_guides(wrong)


@pytest.mark.parametrize("names,label", [
    (["高效机师", "达卡莱附魔师", "神殿守卫", "布莱恩·铜须"], report.UNFORMED),
    (["鳄鱼人园丁"], report.UNFORMED),
    (["防御机械体", "偏折机器人", "硬锤英雄"], "硬锤磁力"),
    (["防御机械体", "偏折机器人", "神圣火花机器人"], "机械 - 圣盾"),
    (["布莱恩·铜须", "鳄鱼人园丁"], "鱼人 - 手速"),
    (["滑滑", "血鳍智者"], "鱼人 - 斯奎基学者"),
    (["大地之歌萨满祭司", "神殿守卫"], report.UNFORMED),
    (["大地之歌萨满祭司", "虚触大地祭司"], "野猪人 - 关键词"),
    (["大地之歌萨满祭司", "鲜血勇士", "小瞎眼"], "野猪人 - 回合结束时"),
    (["裂地元素", "巨大的金刚鹦鹉"], "元素 - 亡语"),
    (["年迈的枭兽", "巴琳达·斯通赫尔斯", "飞猴"], "野兽 - 月兽"),
    (["火铸唤魔师", "执念诗心龙", "老迈的船长", "空军上将罗杰斯", "骄傲的私掠者"], report.RED),
    (["被遗忘者纺织工", "老迈的船长", "空军上将罗杰斯", "骄傲的私掠者"], "亡灵 - 手速亡灵"),
    (["狂蝠恐惧卫士", "灰烬腐蚀者", "老迈的船长", "空军上将罗杰斯", "骄傲的私掠者"], "恶魔 - 法术/商店增益"),
])
def test_visible_evidence(names, label):
    assert report.classify(board(*names), RULES)[0] == label


def test_entry_pair_is_weaker_than_a_payoff():
    _, entry, _ = report.classify(board("布莱恩·铜须", "鳄鱼人园丁"), RULES)
    _, payoff, _ = report.classify(board("小瞎眼", "豪壮的新兵", "合唱鱼人"), RULES)
    assert entry["grade"] == 2 and payoff["grade"] == 3


def test_dec21_guide_consistency():
    snapshot = json.loads(report.DEC21.read_bytes())
    behavior = json.loads(report.DEC21.with_name("hsreplay_s15_20261221_behavior.json").read_bytes())
    rules = snapshot["rules"]
    assert snapshot["cards_sha256"] == behavior["cards_sha256"]
    assert len(rules) == len(behavior["behavioral_review"]) == 22
    assert Counter(r["tier"] for r in rules.values()) == {"S": 3, "A": 7, "B": 12}
    for entry in behavior["behavioral_review"]:
        rule = rules[entry["name"]]
        assert (entry["tier"], entry["core"]) == (rule["tier"], rule["core"])
    assert len(report.december_guides(CARDS)) == 19


@pytest.mark.parametrize("names,expected", [
    (["奥术守护者卡雷苟斯", "布莱恩·铜须"], "龙 - 战吼"),
    (["活化艾泽里特", "魔网浮灵"], "元素 - 活化艾泽里特"),
    (["灰烬腐蚀者", "梦境审判官", "提克迪奥斯"], "恶魔 - 自伤"),
    (["恶魔干扰者", "狂蝠恐惧卫士"], "恶魔 - 法术/商店增益"),
    (["灰烬腐蚀者", "梦境审判官"], report.UNFORMED),
    (["布莱恩·铜须", "神殿守卫"], report.UNFORMED),
])
def test_dec21_classification(names, expected):
    guides = report.december_guides(CARDS, report.DEC21)
    assert report.classify(board(*names), guides)[0] == expected
