"""按 HSReplay 第15赛季 14 条官方流派的"核心随从"对终局盘面分类。

只有命中某条流派 >=2 张核心牌才算该流派，其余（含项目自补的硬锤磁力、通用针对堆、
零件不齐的盘面）一律记 未成型。

用法: python3 comp_coverage.py --panel <含 final-comps/boards.jsonl.gz 的面板目录> [--json out.json]
"""
import argparse, gzip, json
from collections import Counter, defaultdict
from pathlib import Path

# (档位, 核心随从, 标志牌) —— 2026-12-09 HSReplay 页面原文
COMPS = [
 ('S', '亡灵 - 溢出',        ['古墓捣蛋鬼', '提图斯·瑞文戴尔', '雷鸣憎恶'], '古墓捣蛋鬼'),
 ('S', '恶魔 - 手速强化酒馆', ['空军上将罗杰斯', '骄傲的私掠者'], '空军上将罗杰斯'),
 ('S', '鱼人 - 手速',        ['鳄鱼人园丁', '布莱恩·铜须', '小瞎眼', '豪壮的新兵', '合唱鱼人', '原始鱼人画家'], '鳄鱼人园丁'),
 ('A', '野猪人 - 关键词',     ['大地之歌萨满祭司', '神殿守卫', '虚触大地祭司', '残暴的刺棘野猪人'], '大地之歌萨满祭司'),
 ('A', '龙 - 虚空幼龙',       ['达卡莱附魔师', '虚空幼龙', '时空扭曲彩鳞龙', '邪火咒龙'], '虚空幼龙'),
 ('A', '畸变怪 - 软泥怪',     ['蹒跚的暗影魔', '无面通灵师', '孢林感染者', '提图斯·瑞文戴尔', '噩兆软泥怪'], '噩兆软泥怪'),
 ('A', '茶壶',              ['巴琳达·斯通赫尔斯', '守门融合怪'], '守门融合怪'),
 ('B', '龙 - 巨龙风暴',       ['鳞甲龙君', '高效机师', '暮光截击飞龙', '达卡莱附魔师', '邪火咒龙'], '鳞甲龙君'),
 ('B', '野兽 - 戈德林',       ['巨狼戈德林', '提图斯·瑞文戴尔', '巨大的金刚鹦鹉', '下水道老鼠头目'], '巨狼戈德林'),
 ('B', '元素 - 关键词',       ['沙漠决斗者', '神殿守卫'], '沙漠决斗者'),
 ('B', '海盗 - 手速悬赏令',   ['空军上将罗杰斯', '老迈的船长', '骄傲的私掠者'], '老迈的船长'),
 ('B', '龙 - 手速火铸唤魔师', ['执念诗心龙', '火铸唤魔师', '空军上将罗杰斯', '骄傲的私掠者'], '火铸唤魔师'),
 ('B', '全种族光牙流',        ['达卡莱附魔师', '高效机师', '多面乐师'], '多面乐师'),
 ('B', '机械 - 圣盾',        ['电涌圣洁庇护机', '巴琳达·斯通赫尔斯', '防御机械体', '偏折机器人', '明光生成机'], '电涌圣洁庇护机'),
 # 项目补充第 16 条：恶魔自伤身材（与"手速强化酒馆"是两种玩法，不能混）
 ('补', '恶魔 - 自伤身材',    ['舞蹈王子玛克扎尔', '提克迪奥斯', '梦境审判官', '愤怒编织者', '灰烬腐蚀者', '狂蝠恐惧卫士'], '梦境审判官'),
]
MIN_HITS = 2
UNFORMED = '未成型'
# 每条路线的独立阈值（用户定义版）。未列出的用 DEFAULT_NEED。
NEED = {
    '亡灵 - 溢出': 2,          # 古墓捣蛋鬼/提图斯/雷鸣憎恶 三中取二
    '恶魔 - 手速强化酒馆': 3,   # 6 张取三
    '鱼人 - 手速': 2,          # 6 张取二
    '野猪人 - 关键词': 2,       # 4 张取二
    '茶壶': 2,                 # 两张必须都在
    '龙 - 巨龙风暴': 2,         # 5 张取二
    '海盗 - 手速悬赏令': 3,      # 三张必须都在
    '龙 - 手速火铸唤魔师': 3,    # 4 张取三
    '恶魔 - 自伤身材': 3,        # 6 张取三
}
DEFAULT_NEED = 2
# 需要看种族/身材，由 classify_board 单独判定，不参与通用牌名匹配
SPECIAL = {'恶魔 - 手速强化酒馆'}
DEMON_SUITE = '恶魔 - 手速强化酒馆'
DEMON_CARDS = ['空军上将罗杰斯', '骄傲的私掠者']   # 罗杰斯 + 双倍令(私掠者)
DEMON_MIN_DEMONS = 2                              # 场上至少 2 个恶魔
RACE_DEMON = 2
# 复合规则：任一子规则成立即算命中。子规则 = (牌面集合, 需要张数)。
RULES = {
    '龙 - 虚空幼龙': [
        (['达卡莱附魔师', '虚空幼龙'], 2),                              # 两张都在
        (['达卡莱附魔师', '时空扭曲彩鳞龙', '邪火咒龙'], 2),             # 三中取二
    ],
    # 巨龙风暴：龙君必须在场，且另外 4 张里至少再有 1 张（否则仅靠通用龙牌不够）
    '龙 - 巨龙风暴': [
        (['鳞甲龙君', '高效机师'], 2),
        (['鳞甲龙君', '暮光截击飞龙'], 2),
        (['鳞甲龙君', '达卡莱附魔师'], 2),
        (['鳞甲龙君', '邪火咒龙'], 2),
    ],
    # 野兽 - 戈德林：戈德林必须在场，且提图斯/金刚鹦鹉/老鼠头目 三中至少一个
    '野兽 - 戈德林': [
        (['巨狼戈德林', '提图斯·瑞文戴尔'], 2),
        (['巨狼戈德林', '巨大的金刚鹦鹉'], 2),
        (['巨狼戈德林', '下水道老鼠头目'], 2),
    ],
}
# 项目自补的第 15 条：四本硬锤磁力。
# 硬锤英雄卡面「友方随从失去圣盾后使你的随从 +1/+1；你磁力吸附后提升此效果」，
# 强度来自"反复破盾/回盾"，与纯身材无关。判定用「低战力 + 高圣盾数」的特征：
# 硬锤在场 且 带圣盾的随从数 > 3 且 全队 Σ(atk+hp) < 2000。
HAMMER = '机械 - 四本硬锤磁力（项目补充）'
HAMMER_CARD = '硬锤英雄'
HAMMER_MIN_SHIELDS = 3      # 带圣盾的随从数必须 > 3
HAMMER_MAX_POWER = 2000     # 全队战力总和必须 < 2000
KW_DIVINE_SHIELD = 2        # 关键词位：圣盾
# 项目自补的"四本硬锤磁力"不属于这 14 条官方路线；它常用 偏折机器人/防御机械体 等
# 机械圣盾的牌，会污染机械-圣盾的统计，因此含该牌的盘面一律归未成型。
EXCLUDE_CARD = '硬锤英雄'


def _subrules(name, cores):
    return RULES[name] if name in RULES else [(cores, NEED.get(name, DEFAULT_NEED))]


def classify(board_names, exclude=EXCLUDE_CARD):
    ns = set(board_names)
    if exclude and exclude in ns:
        return None, 0
    best, bestn, tie = None, 0, []
    for tier, name, cores, sig in COMPS:
        if name in SPECIAL:
            continue
        strength = 0
        for cards, need in _subrules(name, cores):
            hit = len(ns & set(cards))
            if hit >= need:
                strength = max(strength, hit)
        if not strength:
            continue
        if strength > bestn:
            best, bestn, tie = name, strength, [name]
        elif strength == bestn:
            tie.append(name)
    if best and len(tie) > 1:
        best = next((c for c in tie if next(s for t, n, _, s in COMPS if n == c) in ns), tie[0])
    return best, bestn


# ---------- 需要看身材的判定：第 15 条「硬锤磁力」 ----------
_CARDS = None
_SRC = None


def _load_cards(src=None):
    global _CARDS, _SRC
    if _CARDS is not None:
        return _CARDS
    import os
    cand = src or os.environ.get('HSRL_CARDS', '')
    if not cand:
        cand = str(Path.home() /
                   "projects/HSRL/artifacts/audits/37.2.1-v40-human-prx1oYXc/"
                   "runtime/source/crates/taverngym/data/cards-37.2.json")
    _CARDS = json.loads(Path(cand).read_bytes())["cards"]
    _SRC = cand
    return _CARDS


def card_name(idx):
    return _load_cards()[idx].get("name_zh", "")


def hammer_growth(board):
    """硬锤英雄相对基础值的 atk+hp 增幅；不在场返回 None（仅作诊断用）。"""
    cards = _load_cards()
    for m in board:
        c = cards[m["card"]]
        if c.get("name_zh") != HAMMER_CARD:
            continue
        base = 4 * 2 * (2 if str(c.get("id", "")).endswith("_G") else 1)
        return m["atk"] + m["hp"] - base
    return None


def board_shield_count(board):
    """带圣盾的随从数量（自身关键词或外部附加都算）。"""
    return sum(1 for m in board
               if (m.get("kw", 0) | m.get("bonus_kw", 0)) & KW_DIVINE_SHIELD)


def board_power(board):
    """全队战力总和 Σ(atk+hp)。"""
    return sum(m["atk"] + m["hp"] for m in board)


def hammer_ok(board):
    """硬锤判定：在场 且 圣盾随从数 > 3 且 全队战力 < 2000。"""
    if not any(card_name(m["card"]) == HAMMER_CARD for m in board):
        return False
    return (board_shield_count(board) > HAMMER_MIN_SHIELDS
            and board_power(board) < HAMMER_MAX_POWER)


def demon_suite_ok(board):
    """手速恶魔：罗杰斯 + 双倍令(骄傲的私掠者) 都在，且场上恶魔 >= 2。"""
    names = {card_name(m["card"]) for m in board}
    if not all(c in names for c in DEMON_CARDS):
        return False
    return sum(1 for m in board if m.get("races", 0) & RACE_DEMON) >= DEMON_MIN_DEMONS


def classify_board(board):
    """board = [{'card': idx, 'atk': .., 'hp': .., 'kw': .., 'bonus_kw': .., 'races': ..}, ...]。
    顺序：硬锤（低战力高圣盾）→ 手速恶魔（罗杰斯+双倍令+≥2恶魔）→ 14 条官方路线。"""
    if hammer_ok(board):
        return HAMMER, board_shield_count(board)
    if demon_suite_ok(board):
        return DEMON_SUITE, 3
    names = [card_name(m["card"]) for m in board]
    return classify(names, exclude=None)


def load(panel):
    p = Path(panel)
    f = p / 'boards.jsonl.gz'
    if not f.is_file():
        f = p / 'final-comps' / 'boards.jsonl.gz'
    if not f.is_file():
        raise SystemExit(f'找不到 {f}')
    with gzip.open(f, 'rt', encoding='utf8') as fh:
        return [json.loads(line) for line in fh]


def report(rows):
    agg = defaultdict(lambda: dict(n=0, win=0, top4=0, ranks=[]))
    detail = []
    hammer = 0
    for r in rows:
        names = [m[0] for m in r['board']]
        if EXCLUDE_CARD and EXCLUDE_CARD in names:
            hammer += 1
        comp, hits = classify(names)
        key = comp or UNFORMED
        a = agg[key]
        a['n'] += 1
        a['ranks'].append(r['rank'])
        a['win'] += r['rank'] == 1
        a['top4'] += r['rank'] <= 4
        detail.append(dict(seed=r.get('seed'), rank=r['rank'], comp=key, hits=hits))
    total = len(rows)
    out = []
    for tier, name, cores, sig in COMPS:
        a = agg.get(name, dict(n=0, win=0, top4=0, ranks=[]))
        out.append(dict(tier=tier, comp=name, n=a['n'], share=a['n'] / total,
                        win_rate=(a['win'] / a['n']) if a['n'] else None,
                        top4_rate=(a['top4'] / a['n']) if a['n'] else None,
                        mean_rank=(sum(a['ranks']) / a['n']) if a['n'] else None))
    a = agg[UNFORMED]
    out.append(dict(tier='—', comp=UNFORMED, n=a['n'], share=a['n'] / total,
                    win_rate=a['win'] / a['n'], top4_rate=a['top4'] / a['n'],
                    mean_rank=sum(a['ranks']) / a['n']))
    return total, out, dict(hammer_boards=hammer, detail=detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', required=True)
    ap.add_argument('--json')
    a = ap.parse_args()
    rows = load(a.panel)
    total, out, extra = report(rows)
    print(f'面板: {a.panel}   对局 {total}')
    print(f"{'档':<3}{'流派':<26}{'局数':>6}{'占比':>8}{'冠军':>8}{'前四':>8}{'均名':>7}")
    for r in out:
        win = '—' if r['win_rate'] is None else f"{100*r['win_rate']:.1f}%"
        top = '—' if r['top4_rate'] is None else f"{100*r['top4_rate']:.1f}%"
        mr = '—' if r['mean_rank'] is None else f"{r['mean_rank']:.2f}"
        print(f"{r['tier']:<3}{r['comp']:<26}{r['n']:>6}{100*r['share']:>7.1f}%{win:>8}{top:>8}{mr:>7}")
    covered = sum(r['n'] for r in out if r['comp'] != UNFORMED)
    played = sum(1 for r in out if r['comp'] != UNFORMED and r['n'] > 0)
    print(f"\n命中 14 条官方路线: {covered}/{total} = {100*covered/total:.1f}%，有样本的路线 {played}/14 条")
    print(f"含硬锤英雄（项目自补路线，已排除出 14 条）的盘面: {extra['hammer_boards']}/{total}")
    if a.json:
        Path(a.json).write_text(json.dumps(dict(panel=a.panel, total=total, table=out, **extra), ensure_ascii=False, indent=1) + '\n')
        print(f'明细已写 {a.json}')


if __name__ == '__main__':
    main()
