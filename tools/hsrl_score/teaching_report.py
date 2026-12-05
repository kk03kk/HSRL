"""Summarize paired v6 evaluations with the Season 15 terminal-board signatures."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median

from score import publish, read, sha


# Card DBFs use the frozen normal-card definitions, including PRE15 aliases.
# Each group requires at least one retained card. Precedence assigns one main
# route; all signatures are also kept independently to show hybrid engines.
ROUTES = {
    'devour': ('恶魔·手速强化酒馆', 'S', 2, ((120664,), (121687,), (116697,))),
    'murloc': ('鱼人·手速', 'S', 32, ((122281,), (134555,), (96786,))),
    'overflow': ('亡灵·溢出', 'S', 256, ((135238,), (114379, 126955), (97408,))),
    'fireforged': ('龙·手速火铸唤魔师', 'B', 68, ((120301,), (122516,), (122520,))),
    'storm': ('龙·巨龙风暴', 'B', 4, ((134535,), (101314,), (116025,))),
    'wolf': ('野兽·戈德林', 'A', 1, ((59955,), (62230, 97408))),
    'shaman': ('野猪人·关键词/回合结束', 'A', 128, ((130149,), (122566, 98946, 80755, 113154))),
    'nether': ('龙·虚空幼龙', 'A', 4, ((92397,), (101314, 116025))),
    'ooze': ('畸变怪·软泥怪', 'A', 512, ((135985,), (134615,))),
    'tea': ('茶壶', 'A', 0, ((133329,), (130298, 120299))),
    'musician': ('全种族光牙流', 'B', 0, ((136346,), (101314, 116025))),
    'bounty': ('海盗·手速悬赏令', 'B', 64, ((122516,), (122520,))),
    'sanctify': ('机械·六本法术圣盾', 'B', 16, ((135013,), (135023,))),
    'hammer': ('机械·硬锤圣盾磁力', '', 16, ((134549,), (135699, 134547, 123644, 61930, 136296, 132895, 136298, 135916, 126830))),
    'scrap': ('机械·枪骑磁力', '', 16, ((126830,), (134547, 135699, 136294))),
    'self_damage': ('恶魔·审判官自伤法术', '', 2, ((120664,), (99228, 121687, 127771))),
    'keywords': ('野猪人·虚触即时关键词', '', 128, ((134579,), (134587,), (136053,))),
    'discount': ('海盗·自由斗士折扣', '', 64, ((134577,), (98889, 122921))),
    'elemental': ('元素·关键词成长', '', 8, ((135876,), (135215,))),
    'unassigned': ('未归类', '', 0, ()),
}


def canonical_catalog(cards):
    index = {c['id']: c for c in cards}
    return {cid: index[record.get('normal') or cid] for cid, record in index.items()}


def diverse(board):
    # A single Amalgam cannot count as three different recipients.
    assignments = {0}
    for minion in board:
        bits = [1 << i for i in range(11) if minion['races'] & (1 << i)]
        assignments |= {old | bit for old in assignments for bit in bits if not old & bit}
        if any(x.bit_count() >= 3 for x in assignments):
            return True
    return False


def classify(row, canonical):
    board = row['terminal']['board']
    cards = [canonical[m['card']] for m in board]
    present = {c['dbf'] for c in cards}
    shields = sum(bool(m['shields'] and m['keywords'] & 2) for m in board)
    hits, partial = [], []
    for key, (_, _, _, groups) in ROUTES.items():
        if not groups:
            continue
        matches = all(present.intersection(group) for group in groups)
        if matches and key in ('sanctify','hammer'):
            matches = shields >= 2
        if matches and key in ('tea','musician'):
            matches = diverse(board)
        if matches:
            hits.append(key)
        elif present.intersection(groups[0]):
            partial.append(key)
    return dict(seed=row['seed'], rank=row['rank'], lobby=row['lobby'], hero=row['terminal']['hero'],
                turn=row['terminal']['turn'], tier=row['terminal']['tier'], shields=shields,
                power=sum(m['attack']+m['health'] for m in board), primary=hits[0] if hits else 'unassigned',
                signatures=hits, partial=partial,
                board=[dict(m,name_zh=c['name_zh']) for m,c in zip(board,cards,strict=True)],
                native_formations=row['formations'],
                devour_supply=present.issuperset({122516,122520}) or 134523 in present,
                storm_payoff=134533 in present, matches_last_end=row['terminal']['agrees_with_last_end'])


def panel(folder, evidence):
    computed, rows = {}, {}
    for f in sorted(folder.glob('*.json.gz')):
        shard_hash = sha(f)
        with gzip.open(f, 'rt', encoding='utf-8') as stream:
            block = json.load(stream)
        if block['iteration'] != evidence['iteration'] or block['identity']['checkpoint_sha256'] != evidence['checkpoint_sha256']:
            raise ValueError(f'Checkpoint identity changed in {f}')
        computed[f.name] = shard_hash
        for row in block['rows']:
            if row['seed'] in rows:
                raise ValueError(f'Duplicate seed in {f}')
            rows[row['seed']] = row
    if len(rows) != evidence['games'] or set(computed) != set(evidence['shard_sha256']):
        raise ValueError(f'Incomplete seed panel: {folder}')
    if Counter(r['rank'] for r in rows.values()) != Counter({int(rank): n for rank,n in evidence['rank_counts'].items()}):
        raise ValueError(f'Rank counts differ from score receipt: {folder}')
    return rows, computed


def percentiles(values):
    ordered = sorted(values)
    if not ordered:
        return None
    def linear(q):
        position = (len(ordered)-1)*q
        i = int(position)
        return ordered[i]+(ordered[min(i+1,len(ordered)-1)]-ordered[i])*(position-i)
    return {f'p{int(q*100)}':linear(q) for q in (.1,.25,.5,.75,.9)}


def round_records(panel):
    boards, battles = defaultdict(dict), defaultdict(dict)
    for seed,r in panel.items():
        installed = {(f['turn'],f['seat']): f for f in r['warband']['installed']}
        for b in r['rounds']:
            boards[b['turn']][seed] = dict(b, end_rank=r['rank'], is_last=b['turn']==r['rounds'][-1]['turn'])
        for f in r['warband']['focal_combats']:
            enemy = installed.get((f['turn'],f['opponent']))
            battles[f['turn']][seed] = dict(f, enemy_power=enemy['power'] if enemy else None)
    return boards,battles


def fight_summary(rows):
    n = len(rows)
    measured = [r['mechanism'] for r in rows if r.get('mechanism')]
    return dict(n=n, results=Counter(f['outcome'] for f in rows),
                damage_in=mean(f['damage'] if f['outcome']=='loss' else 0 for f in rows) if n else None,
                damage_out=mean(f['damage'] if f['outcome']=='win' else 0 for f in rows) if n else None,
                observed_opponent_boards=sum(r['enemy_power'] is not None for r in rows),
                opponent_power=percentiles(r['enemy_power'] for r in rows if r['enemy_power'] is not None),
                # Frozen bc.rs records the opponent side here (combat A=0,
                # B=1; stats[usize::from(is_a)]). Label it accordingly.
                opponent_mechanisms={key:mean(r[key] for r in measured) for key in (
                    'shields_lost','venom_kills','deathrattles','summons','reborns')}
                    if measured else None)


def round_summary(boards, fights):
    power=lambda b:b['attack']+b['health']
    return dict(n=len(boards), power=percentiles(map(power,boards.values())),
                attack=percentiles(b['attack'] for b in boards.values()),
                health=percentiles(b['health'] for b in boards.values()),
                median_tier=median(b['tier'] for b in boards.values()) if boards else None,
                final_round_nonwinner=sum(b['is_last'] and b['end_rank']!=1 for b in boards.values()),
                **{'fights':fight_summary(list(fights.values()))})


def paired_turns(before, after):
    panels = [round_records(p) for p in (before,after)]
    turns = sorted(set(panels[0][0]) | set(panels[1][0]))
    output = {}
    for t in turns:
        (ob,of),(nb,nf) = [(b[t],f[t]) for b,f in panels]
        match = ob.keys() & nb.keys()
        delta = [nb[s]['attack']+nb[s]['health']-ob[s]['attack']-ob[s]['health'] for s in match]
        both_fought = of.keys() & nf.keys()
        output[t] = dict(v12=round_summary(ob,of), new=round_summary(nb,nf), paired_n=len(match),
                         paired_power_change=percentiles(delta),
                         paired_fights=[fight_summary([f[s] for s in both_fought]) for f in (of,nf)])
    return output


def routes_summary(games, rewards):
    result = {}
    for key,(name,grade,mask,_) in ROUTES.items():
        primary = [g for g in games if g['primary']==key]
        results = [g['rank'] for g in primary]
        seen = [g for g in games if key in g['signatures']]
        result[key] = dict(name=name, grade=grade, primary=len(primary), signatures=len(seen),
                           partial=sum(key in g['partial'] for g in games),
                           open_lobby=sum(g['lobby'] & mask==mask for g in games),
                           hits_open=sum(g['lobby'] & mask==mask for g in seen),
                           first=results.count(1), top2=sum(r<=2 for r in results), top4=sum(r<=4 for r in results),
                           score=mean(rewards[r-1] for r in results) if results else None,
                           median_power=median(g['power'] for g in primary) if primary else None,
                           median_turn=median(g['turn'] for g in primary) if primary else None,
                           at_four=sum(g['tier']==4 for g in primary),
                           with_payoff=(sum(g['storm_payoff'] for g in seen) if key=='storm' else
                                        sum(g['devour_supply'] for g in seen) if key=='devour' else None))
    return result


def training(log, first_round):
    rows = []
    for line in log.read_text(encoding='utf-8').splitlines():
        if line.startswith('{'):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'iteration' in row and 'sampling' in row and 'optimization' in row:
                rows.append(row)
    if [r['iteration'] for r in rows] != list(range(first_round+1,rows[-1]['iteration']+1)):
        raise ValueError('Training history is missing or duplicated')

    def block(batch):
        counts = defaultdict(Counter)
        samples = [r['sampling'] for r in batch]
        updates = [r['optimization'] for r in batch]
        for row in samples:
            for key, stats in row['economy'].items():
                if key!='sample':
                    counts[key].update(stats)
        games = sum(s['terminal_events'] for s in samples)
        decisions = sum(s['decisions'] for s in samples)
        rollout = sum(s['rollout_seconds'] for s in samples)
        full = sum(s['rollout_seconds']+s['update_seconds']+s['checkpoint_seconds'] for s in samples)
        return dict(rounds=len(batch), games=games, decisions=decisions, economy=counts,
                    sample_decisions_s=decisions/rollout, full_decisions_s=decisions/full,
                    full_games_s=games/full, rollout_score=mean(s['fields']['seven']['utility'] for s in samples),
                    entropy=mean(u['entropy'] for u in updates), kl=median(u['after']['kl'] for u in updates),
                    clip=median(u['clip_fraction'] for u in updates), stops=Counter(u['stop'] for u in updates),
                    replacements=sum(len(s['turn_limit_replacements']) for s in samples))
    return dict(start=first_round, end=rows[-1]['iteration'], total=block(rows),
                first20=block(rows[:20]), last20=block(rows[-20:]))


def markdown(data, probes=None):
    score, train = data['score'], data['training']
    old, new = score['incumbent'],score['candidate']
    lines = [f'# V1.2 续训至第 {new["iteration"]} 轮 · 独立评测与教学诊断','',
             f'冻结火石 v6 的 {new["games"]:,} 局，覆盖 {new["lobbies"]} 种大厅种族组合。两模型使用相同种子、席位和 T1 七条供体。七个对手初始英雄也全部相同的样本为 {data["same_opponent_hero_lobbies"]:,} 局。',
             '[正式 HSRL Score 协议](37.2-hsrl-score.md) · [第 15 赛季流派](../battlegrounds_strategy_guide_s15.md)','',
             '## 正式棋力','',
             '| 模型 | HSRL Score | 平均名次 | 第一 | 前二 | 前四 | 第七 | 第八 | 1–8 名局数 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for name,key in [('V1.1','baseline'),('V1.2','incumbent'),('续训候选','candidate')]:
        value=score[key]
        n=value['games']
        ranks=[value['rank_counts'].get(str(i),0) for i in range(1,9)]
        rank=sum(i*x for i,x in enumerate(ranks,1))/n
        shares=[f'{x/n:.2%}' for x in (ranks[0],sum(ranks[:2]),sum(ranks[:4]),ranks[6],ranks[7])]
        lines.append(f'| {name} | {value["hsrl_score"]:.6f} | {rank:.3f} | '+ ' | '.join(shares) + f' | {" / ".join(map(str,ranks))} |')
    paired=score['paired']
    lines += ['',f'配对分差 **{paired["delta"]:+.6f}**，按大厅种族组合重采样，95% 区间 **[{paired["delta_ci95"][0]:+.6f}, {paired["delta_ci95"][1]:+.6f}]**。正式晋级判据**{"满足" if paired["promotion_supported"] else "未满足"}**。','',
              '## 逐回合战力','',
              '自身战力取结束招募时总攻血，百分位按当回合有盘面的样本计算。额外给出两个模型都到达同一回合的同种子盘面对照。淘汰会改变后期分母，样本少的回合只作描述。','',
              '| 回合 | V1.2 / 新存活盘面 | V1.2 P10／25／50／75／90 | 新 P10／25／50／75／90 | 同种子样本 | 配对攻血变化中位数 |',
              '| --- | ---: | --- | --- | ---: | ---: |']
    def quantiles(p):
        return '／'.join(f'{p[key]:,.0f}' for key in ('p10','p25','p50','p75','p90')) if p else '—'

    for t,r in data['turns'].items():
        a,b=r['v12'],r['new']
        p=r['paired_power_change']
        change=f'{p["p50"]:+,.0f}' if p else '—'
        lines.append(f'| T{t} | {a["n"]:,} / {b["n"]:,} | {quantiles(a["power"])} | {quantiles(b["power"])} | {r["paired_n"]:,} | {change} |')
    lines += ['', '### 战斗表现', '',
              '胜负来自实际模拟战斗。所受伤害是战斗扣血结算值，可能由护甲吸收。对手 P50 只统计能通过对手席位定位注入盘面的战斗，鬼魂等无对应席位的样本仍计入胜负。机制字段记录对方圣盾破裂、烈毒击杀、亡语、召唤、复生，保留在 JSON。', '',
              '| 回合 | V1.2 胜／平／负 | 新 胜／平／负 | 平均所受伤害 旧／新 | 对手攻血 P50 旧／新 | 最后盘面且未夺冠 旧／新 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    fmt=lambda x,n:f'{x:,.{n}f}' if x is not None else '—'
    for t,r in data['turns'].items():
        a,b=r['v12'],r['new']
        f=[a['fights'],b['fights']]
        outcomes=['／'.join(str(x['results'].get(k,0)) for k in ('win','tie','loss')) for x in f]
        dmg='／'.join(fmt(x['damage_in'],2) for x in f)
        p='／'.join(fmt((x['opponent_power'] or {}).get('p50'),0) for x in f)
        end=f'{a["final_round_nonwinner"]}／{b["final_round_nonwinner"]}'
        lines.append(f'| T{t} | {outcomes[0]} | {outcomes[1]} | {dmg} | {p} | {end} |')
    lines += ['', '## 终局流派','',
              '主流派每局最多一条，各行合计 100%。同局可能同时符合多条终局签名，另列签名次数和不足一套的核心露头次数。终局比例受存活、是否见到核心和卖掉过渡组件影响。公开 S/A/B 是攻略评价。', '',
              '| 流派 | 攻略 | V1.2 主流派 | 新型号主流派 | 新签名数 / 露头未齐 | 新前二 / 第一 | 新主流派 HSRL Score |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    base_routes,new_routes=data['routes']
    for key, r in sorted(new_routes.items(),key=lambda item:(item[0]=='unassigned',-item[1]['primary'])):
        v=base_routes[key]['primary']
        n=r['primary']
        lines.append(f'| {r["name"]} | {r["grade"] or "项目"} | {v}（{v/old["games"]:.2%}） | {n}（{n/new["games"]:.2%}） | '
                     f'{r["signatures"]} / {r["partial"]} | {r["top2"]} / {r["first"]} | {fmt(r["score"],3)} |')
    a,b=[sum(not g['matches_last_end'] for g in panel) for panel in data['games']]
    lines += ['',f'最终 `last_board` 与最后一次招募记录的攻血存在差异的盘面分别为 V1.2 **{a}** 局和候选 **{b}** 局。这些盘面用于终局流派，逐回合战力直接使用招募记录。匹配卡牌用常规版归并金色版。茶壶和光牙至少要能让三张棋子分别覆盖不同种族。恶魔三件套记录供法术支持，鱼人组件齐全无法证明经济链已跑起来。', '',
              '### 攻略判据之外的冠军盘面', '']
    elsewhere=[g for g in data['games'][1] if g['rank']==1 and g['primary']=='unassigned']
    for g in sorted(elsewhere,key=lambda row:-row['power'])[:4]:
        labels='、'.join(('金 ' if m['golden'] else '')+m['name_zh'] for m in g['board'])
        lines.append(f'- 种子 `{g["seed"]}`，T{g["turn"]}，{g["tier"]} 本，终局攻血 {g["power"]:,}。{labels}。')
    total=train['total']
    lines += ['', '## 训练与基础运营','',
              f'从 {train["start"]} 到 {train["end"]} 轮，共 {total["rounds"]:,} 轮、{total["games"]:,} 局和 {total["decisions"]:,} 次决策。采样阶段 {total["sample_decisions_s"]:,.0f} 决策/秒，含 PPO 更新与写断点 {total["full_decisions_s"]:,.0f} 决策/秒、{total["full_games_s"]:.2f} 局/秒。实际采样温度 2.0。独立评测用合法动作 argmax。', '',
              '| 训练区间 | 采样 HSRL Score | 策略熵 | 更新后中位 KL | Clip 比例中位数 | 回合上限替换局 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for key,label in [('first20','前 20 轮'),('last20','末 20 轮'),('total','全段')]:
        s=train[key]
        lines.append(f'| {label} | {s["rollout_score"]:.4f} | {s["entropy"]:.4f} | {s["kl"]:.5f} | {s["clip"]:.2%} | {s["replacements"]} |')
    lines += ['', '以下为高温采样时命中的决策机会和其中实际选择次数。一局可以贡献多次，金币或护甲条件本身无法排除施法触发等收益。末 20 轮属于训练轨迹，因果价值需要在开发局面分叉确认。', '',
              '| 局面 | 全段选择 / 机会 | 前 20 轮 | 末 20 轮 |', '| --- | ---: | ---: | ---: | ---: |']
    for key,action,label in (('apple_pirate','apple_first','T1 苹果与船员同场，先买苹果'),
                             ('t3_pirate_plus_three','pirate_first','T3 五金时先买两费船员'),
                             ('five_armor','cast','5 护甲且至多 1 金时打护甲储备'),
                             ('high_armor','cast','高于 5 护甲且至多 1 金时打护甲储备'),
                             ('zero_free','refresh','0 金且不能购买时用免费刷新'),
                             ('zero_coin','cast','0 金且不能购买时打酒馆币'),
                             ('zero_apple','cast','0 金且不能购买时打苹果')):
        ratios=[f'{s.get(action,0):,} / {s.get("opportunities",0):,}'
                for s in (train[window]['economy'].get(key,{}) for window in ('total','first20','last20'))]
        lines.append(f'| {label} | ' + ' | '.join(ratios) + ' |')
    if probes:
        lines += ['', '### 同局面重新打分', '',
                  '以下概率是同一盘面在温度 2.0 时的模型采样概率，两模型都用 CPU BF16 重算。配对输入一致，具体数值可能与 H100 推理略有差异。固定局面用于定位差异，结果不用于估计整场策略收益。', '',
                  '| 局面 | 动作 | V1.2 P(T=2) | 新 P(T=2) | V1.2 / 新首选 |', '| --- | --- | ---: | ---: | --- |']
        for key,name,targets in (('t1_apple','T1 苹果＋廉价船员',('Buy(3)','Buy(2)')),
                                 ('t3_crew','T3 雏龙＋廉价船员',('Buy(3)','Refresh')),
                                 ('t3_lasso','T3 换为两费附魔套索',('Buy(4)','Buy(3)')),
                                 ('t7_armor5','T7 5 护甲',('Play { hand: 0, pos: 0 }','EndTurn')),
                                 ('t7_armor10','T7 10 护甲',('Play { hand: 0, pos: 0 }','EndTurn')),
                                 ('t7_refresh','T7 0 金与一次免费刷新',('Refresh','EndTurn'))):
            ranked=probes['cases'][key]['first']
            heads=' / '.join(ranked[m][0]['action'] for m in ('v12','new'))
            for target in targets:
                values=[next((f'{r["p2"]:.6%}' for r in ranked[m] if r['action']==target),'非法') for m in ('v12','new')]
                lines.append(f'| {name} | `{target}` | {values[0]} | {values[1]} | `{heads}` |')
        lines += ['','条件动作链概率由每步概率相乘。']
        for key,name in [('t1_apple','先买、打苹果，再买、打船员'),('t3_crew','先买并打出船员，再买三张雏龙中的任一张')]:
            p=probes['cases'][key]['route_p2']
            lines.append(f'- {name}，V1.2 `{p["v12"]:.3g}`，续训候选 `{p["new"]:.3g}`。')
    lines += ['', '## 复现','',
              f'- 续训检查点 SHA-256 `{new["checkpoint_sha256"]}`。V1.2 完整断点 SHA-256 `{old["checkpoint_sha256"]}`。',
              f'- 卡表 SHA-256 `{data["card_table_sha256"]}`。两套逐局压缩结果和逐回合结构化摘要保存在本机 `runs/research/37.2-t20-teaching-report/`。',
              '- 终局棋盘由冻结评测器在模拟结束后额外读取。V1.2 八个分片去掉新增字段后逐行比对原归档。诊断只生成统计与候选局面，教学样本需从独立开发种子或指定局面另行提取。']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('score', type=Path)
    parser.add_argument('v12', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('card_table', type=Path)
    parser.add_argument('training_log', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--probes', type=Path)
    parser.add_argument('--markdown', type=Path)
    args = parser.parse_args()
    scores = read(args.score)
    canonical = canonical_catalog(read(args.card_table)['cards'])
    available = {c['dbf'] for c in canonical.values()}
    required = {cid for _,_,_,groups in ROUTES.values() for group in groups for cid in group}
    if required - available:
        raise ValueError(f'Missing route cards in the frozen table: {sorted(required - available)}')
    old,old_hashes = panel(args.v12,scores['incumbent'])
    new,new_hashes = panel(args.candidate,scores['candidate'])
    if new_hashes!=scores['candidate']['shard_sha256'] or old.keys()!=new.keys():
        raise ValueError('The new results do not correspond to the complete scored panel')
    same_opponent_heroes=0
    for seed,a in old.items():
        b=new[seed]
        t1=lambda r,field:{f['seat']:f[field] for f in r['warband']['installed'] if f['turn']==1}
        if (a['seat'],a['lobby'],t1(a,'donor'))!=(b['seat'],b['lobby'],t1(b,'donor')):
            raise ValueError(f'Paired evaluation context mismatch for {seed}')
        same_opponent_heroes+=t1(a,'hero')==t1(b,'hero')
    games = [[classify(row,canonical) for row in p.values()] for p in (old,new)]
    train = training(args.training_log,scores['incumbent']['iteration'])
    if train['end'] != scores['candidate']['iteration']:
        raise ValueError('Training log endpoint differs from the scored checkpoint')
    data=dict(score=scores, training=train, shards=dict(v12=old_hashes,new=new_hashes),
              card_table_sha256=sha(args.card_table),same_opponent_hero_lobbies=same_opponent_heroes,
              turns=paired_turns(old,new),routes=[routes_summary(g,scores['reward']) for g in games],games=games)
    probes=read(args.probes) if args.probes else None
    if probes:
        for name,evidence in [('v12',scores['incumbent']),('new',scores['candidate'])]:
            if probes['checkpoint_sha256'][name]!=evidence['checkpoint_sha256']:
                raise ValueError(f'Probe checkpoint differs from evaluated {name}')
        data['position_probes']=probes
    publish(args.out,data)
    if args.markdown:
        args.markdown.write_text(markdown(data,probes),encoding='utf-8')


if __name__ == '__main__':
    main()
