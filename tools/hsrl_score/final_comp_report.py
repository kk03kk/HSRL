"""Assign one comp to the final recruit board of each game on a registered V3 panel."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CATALOG = HERE / "hsreplay_s15_comps.json"
DEC13 = HERE / "hsreplay_s15_20261213.json"
DEC21 = HERE / "hsreplay_s15_20261221.json"
SNAPSHOTS = {"2026-12-13": DEC13, "2026-12-21": DEC21}
RED = "电表红龙"
RED_GUIDE = "龙 - 手速火铸唤魔师"
GUIDES = {(RED if name == RED_GUIDE else name): rule
          for name, rule in json.loads(CATALOG.read_bytes()).items()}
TECH = {"英勇的逆袭者", "螳螂妖女皇", "莽神火车王", "致命的孢子"}
# These variants retain the role used by the guide. Other timewarped cards keep their identities.
ALIASES = {"时空扭曲诗心龙":"执念诗心龙", "时空扭曲戈德林":"巨狼戈德林",
           "时空扭曲高效机师":"高效机师", "时空扭曲暮光截击飞龙":"暮光截击飞龙",
           "时空扭曲圣洁庇护机":"电涌圣洁庇护机"}
ENGINES = {"时空扭曲彩鳞龙":"彩鳞龙回合末成长", "时空船长钩尾":"钩尾施法成长",
           "时空扭曲钩尾":"钩尾施法成长", "时空扭曲融合独行团":"独行团出牌成长", "硬锤英雄":"硬锤磁力"}
# These engines often accompany another build. Use a separate label when they
# are the best remaining explanation, rather than crediting an absent payoff.
FLEX_ENGINES = {"执念诗心龙":"诗心龙战斗留存", "暮光截击飞龙":"暮光截击飞龙回合末",
                "萨满招潮者":"招潮者法术鱼人", "老迈的船长":"船长施法海盗",
                "时空扭曲鱼人画家":"时空鱼人画家回合末", "痛苦汇集者":"痛苦汇集者自伤身材"}
CUSTOM = [*dict.fromkeys(ENGINES.values()), *FLEX_ENGINES.values(), "战斗针对混编"]
# These cards can serve other builds. Resolve lone, shared pieces only after a
# distinctive guide or project engine, and retain the weaker basis in the ledger.
SECONDARY = {"空军上将罗杰斯":"海盗 - 手速悬赏令",
             "骄傲的私掠者":"海盗 - 手速悬赏令","冬拥食尸鬼":"亡灵 - 溢出",
             "鲜血精研者":"野猪人 - 关键词/回合结束","蹒跚的暗影魔":"畸变怪 - 软泥怪",
             "灰烬腐蚀者":"恶魔 - 手速强化酒馆","蓄能女沙皇":"机械 - 圣盾"}
UNFORMED = "未成型"
INVALID = "终局快照待核"

def december_guides(cards, source=DEC13):
    """Resolve the public guide's card IDs against the exact simulation catalog."""
    data = json.loads(source.read_bytes())
    raw = cards.read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["cards_sha256"]:
        raise ValueError("Guide requires its frozen 37.2.2 card table")
    by_id = defaultdict(list)
    for card in json.loads(raw)["cards"]:
        if card["kind"] == "minion" and card["reachable"] and not card.get("normal"):
            by_id[card.get("official_id") or card["id"]].append(card["name_zh"])

    def resolve(keys):
        if len(set(keys)) != len(keys) or any(len(by_id[k]) != 1 for k in keys):
            raise ValueError(f"Duplicate, ambiguous or missing minion in {keys}")
        return [by_id[k][0] for k in keys]

    guides = {}
    for name, item in data["rules"].items():
        rule = {key: resolve(item[key]) for key in ("core", "support", "signature")}
        for key in ("patterns", "alternatives"):
            rule[key] = [resolve(group) for group in item[key]]
        guides[RED if name == RED_GUIDE else name] = rule
    return guides


def classify(board, guides=GUIDES):
    """board rows are (normal card name, gold, attack, health, native race mask)."""
    stats = Counter()
    counts = Counter()
    gold = Counter()
    for raw, golden, atk, hp, _ in board:
        n = ALIASES.get(raw, raw)
        stats[n] += atk + hp
        counts[n] += 1
        gold[n] += int(golden)
    names = set(counts)
    candidates = {}
    evidence = {}
    for label, rule in guides.items():
        if (label==RED and "火铸唤魔师" not in names
                or label=="龙 - 巨龙风暴" and "鳞甲龙君" not in names):
            continue
        sig = names.intersection(rule["signature"])
        patterns = [set(p) for p in rule["patterns"] if names.issuperset(p)]
        alternatives = [set(p) for p in rule["alternatives"] if names.issuperset(p)]
        if not (sig or patterns or alternatives):
            continue
        core = names.intersection(rule["core"])
        support = names.intersection(rule["support"])
        anchors = sig.union(*patterns, *alternatives)
        # Guide-listed transition engines alone can be shared across several final comps.
        # A complete named payoff and its own support take precedence over generic economy.
        concrete = bool(sig and (len(core) > 1 or support))
        grade = 3 if patterns else 2 if alternatives or concrete else 1
        candidates[label] = (grade, len(core), len(support), sum(gold[n] for n in anchors),
                             sum(stats[n] for n in anchors))
        evidence[label] = dict(grade=grade,core=sorted(core),support=sorted(support))
        if guides is not GUIDES:
            evidence[label]["anchors"] = sorted(anchors)
    pirate = "海盗 - 手速悬赏令"
    demon = "恶魔 - 手速强化酒馆" if guides is GUIDES else "恶魔 - 法术/商店增益"
    fire = RED
    fire_payoff = fire in candidates and "火铸唤魔师" in names and (
        "执念诗心龙" in names or evidence[fire]["grade"]==3)
    demon_payoff = demon in candidates and "狂蝠恐惧卫士" in names and bool(
        names.intersection({"灰烬腐蚀者","散漫的睡魔","梦境审判官"}))
    undead_payoff = "亡灵 - 手速亡灵" in candidates and evidence["亡灵 - 手速亡灵"]["grade"] == 3
    if "恶魔 - 自伤" in guides:
        demon_payoff |= demon in candidates and {"狂蝠恐惧卫士", "恶魔干扰者"} <= names
    if pirate in candidates and (fire_payoff or demon_payoff or undead_payoff):
        # Shared pirate economy supports the identifiable payoff on this board.
        del candidates[pirate]
    if candidates:
        label = max(candidates,key=lambda k:(candidates[k],k))
        return label, evidence[label], list(evidence)
    secondary = SECONDARY if guides is GUIDES else {
        "冬拥食尸鬼": "亡灵 - 溢出", "蹒跚的暗影魔": "畸变怪 - 软泥怪",
        "灰烬腐蚀者": demon, "蓄能女沙皇": "机械 - 圣盾",
    }
    if "恶魔 - 自伤" in guides:
        secondary.pop("灰烬腐蚀者", None)
    for lookup, basis in ((ENGINES, "项目核心"), (FLEX_ENGINES, "独立核心"), (secondary, "方向牌推断")):
        matches = defaultdict(list)
        for n in names.intersection(lookup):
            matches[lookup[n]].append(n)
        if matches:
            def fit(label):
                anchors = matches[label]
                others = names.difference(anchors)
                corroboration = others.intersection(guides[label]["core"]+guides[label]["support"]) if label in guides else set()
                return (len(anchors), len(corroboration), sum(counts[n]+gold[n] for n in anchors),
                        sum(stats[n] for n in anchors), label)
            label = max(matches, key=fit)
            return label, dict(grade=0,basis=basis,anchors=sorted(matches[label])), sorted(matches)
    tech_slots = sum(counts[n] for n in TECH)
    keyword_partners = names.intersection({"神殿守卫","鳛芙的学徒"})
    if tech_slots and tech_slots + len(keyword_partners) >= 3:
        return "战斗针对混编", dict(grade=0,basis="针对随从与关键词配合",
                                   anchors=sorted((names & TECH) | keyword_partners)), []
    return UNFORMED, {}, []


def other_engines(board, primary, guides=GUIDES):
    names = {ALIASES.get(m[0],m[0]) for m in board}
    routes = {label for label,rule in guides.items() if names.intersection(rule["signature"])}
    if guides is not GUIDES:
        routes.update(label for label,rule in guides.items()
                      if any(names.issuperset(p) for p in rule["patterns"] + rule["alternatives"]))
    components = {"执念诗心龙":"火铸唤魔师", "暮光截击飞龙":"鳞甲龙君", "萨满招潮者":"原始鱼人画家"}
    for card,label in (ENGINES | FLEX_ENGINES).items():
        if card in names and components.get(card) not in names:
            routes.add(label)
    if guides is GUIDES and names.intersection({"空军上将罗杰斯","骄傲的私掠者"}) and primary!=RED:
        routes.add("海盗 - 手速悬赏令")
    return sorted(routes.difference({primary}))

def project_combinations(board):
    """Non-exclusive evidence, independent of the primary label and rank."""
    names = {m[0] for m in board}
    if {"硬锤英雄", "偏折机器人", "原型构筑机"} <= names:
        yield "硬锤偏折原型"
    if {"提克迪奥斯", "梦境审判官"} <= names:
        yield "自伤恶魔双核"
        if {"舞蹈王子玛克扎尔", "时空扭曲阿克蒙德"} <= names:
            yield "自伤恶魔四件"


def read(path):
    return json.loads(path.read_bytes())

def count(target, rank):
    target["games"] += 1
    target["top2"] += int(rank<=2)
    target["wins"] += int(rank==1)

def write_markdown(dest, report, guides=GUIDES):
    rows=report["comps"]
    n=sum(report["ranks"])
    ranks=report["ranks"]
    lines=[f'# {report["iteration"]} 终局阵容评测', '',
           f'{n:,} 局，平均名次 {report["mean_rank"]:.3f}，Score {report["score"]:+.4f}。'
           f'冠军 {ranks[0]}（{ranks[0]/n:.2%}），前二 {sum(ranks[:2])}（{sum(ranks[:2])/n:.2%}），'
           f'后两名 {sum(ranks[-2:])}（{sum(ranks[-2:])/n:.2%}）。','',
           '第一至第八名依次为 '+ '、'.join(map(str,ranks))+' 局。','',
           '| 终局主标签 | 局数 | 占全部 | 前二 | 冠军 | 类内前二率 | 类内夺冠率 | 单标志核心 | 方向牌推断 |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    if "guide_version" in report:
        lines[1:1] = ["", f'攻略快照 {report["guide_version"]}。规则命中只说明终盘留有组件。']
    for k in rows:
        r=rows[k]
        games=r["games"]
        rates=[f'{r[x]/games:.1%}' if games else '—' for x in ('top2','wins')]
        lone=report['guide_grades'].get(k,{}).get('1',0) if k in guides else '—'
        inferred=report['guide_grades'].get(k,{}).get('0',0) if k in guides else '—'
        lines.append(f'| {k} | {games} | {games/n:.1%} | {r["top2"]} | {r["wins"]} | {rates[0]} | {rates[1]} | {lone} | {inferred} |')
    lines+=['','每局按最后招募盘面计一个主标签。单核心命中表示只留有可辨认的标志牌，完整联动需另看逐局证据。'
            '电表红龙对应攻略“龙 - 手速火铸唤魔师”。先匹配可辨认的攻略核心，再匹配项目成长核心；只剩方向牌时按最适配攻略推断。快照校验异常单列。','',
            '[HSReplay 第 15 赛季中文攻略](https://hsreplay.net/zh-hans/battlegrounds/comps/)']
    if report.get("project_combinations"):
        lines += ["", "### 项目组合复核", "",
                  "仅统计通过核验的终盘。允许跨主标签重复命中，四件包含在双核中。", ""]
        for key, counts in report["project_combinations"].items():
            lines.append(f"- {key}共 {counts['games']} 局，前二 {counts['top2']} 局，"
                         f"冠军 {counts['wins']} 局，原标未成型 {counts['unformed']} 局。")
    dest.write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","contract","seeds","cards","output"):
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--legacy-dir",type=Path,help="Include a migration table from the frozen legacy labels")
    p.add_argument("--guide-version", choices=("legacy", *SNAPSHOTS), default="legacy")
    p.add_argument("--policy-sha256",help="Policy digest when evaluating a candidate override")
    p.add_argument("--iteration",type=int,help="Candidate iteration when overriding the release policy")
    a=p.parse_args()
    guides, source = GUIDES, CATALOG
    if a.guide_version in SNAPSHOTS:
        source = SNAPSHOTS[a.guide_version]
        guides = december_guides(a.cards, source)
        if a.output.exists() and any(a.output.iterdir()):
            p.error("Use a separate empty output directory for the new guide")
    spec=read(a.contract)
    policy=a.policy_sha256 or spec["policy"]["sha256"]
    if policy!=spec["policy"]["sha256"] and a.iteration is None:
        p.error("Candidate override requires its iteration")
    deck=read(a.cards)["cards"]
    index={c["id"]:c for c in deck}
    catalog=[(index[c.get("normal") or c["id"]],bool(c.get("normal"))) for c in deck]
    if a.legacy_dir:
        sys.path.insert(0,str(a.legacy_dir))
        from guide_routes import classify_board,units
    config=spec["evaluation"]
    seeds=read(a.seeds)
    assert hashlib.sha256(a.seeds.read_bytes()).hexdigest()==config["seeds_sha256"]
    assert len(seeds)==len(set(seeds))==config["games"]
    size=config["shard_size"]
    assert len(seeds)%size==0
    totals={k:Counter(games=0,top2=0,wins=0) for k in [*guides,*CUSTOM,UNFORMED,INVALID]}
    migration=defaultdict(lambda:defaultdict(Counter))
    combinations=defaultdict(lambda:Counter(games=0,top2=0,wins=0,unformed=0))
    grades=defaultdict(Counter)
    ranks=Counter()
    a.output.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.output/"boards.jsonl.gz","wt",encoding="utf8") as ledger:
        for i in range(len(seeds)//size):
            with gzip.open(a.panel/f"candidate-{i}.json.gz") as f:
                part=json.load(f)
            assert (part["policy_sha256"],part["bank"],part["engine"],part["precision"],part["seed_manifest"])==(
                policy,spec["arena"]["holdout_bank_sha256"],spec["arena"]["engine"],config["inference"],config["seeds_sha256"])
            for row,seed in zip(part["rows"],seeds[i*size:(i+1)*size],strict=True):
                t=row["terminal"]
                rank=row["rank"]
                assert row["seed"]==seed and row["seat"]==seed%8 and 1<=rank<=8
                if "fixed_lobby" in config:
                    assert row["lobby"]==config["fixed_lobby"]
                raw=[(m["card"]&65535,m["atk"],m["hp"],m["races"],m["kw"]|m["bonus_kw"],m["shield_hits"]) for m in t["board"]]
                board=[(catalog[k][0]["name_zh"],catalog[k][1],at,hp,race) for k,at,hp,race,_,_ in raw]
                valid=t["agrees_with_last_end"]
                label,why,options=classify(board,guides) if valid else (INVALID,{},[])
                if a.legacy_dir:
                    old=classify_board(units(raw,catalog),valid)["primary"]
                    count(migration[old][label],rank)
                count(totals[label],rank)
                if valid and source in SNAPSHOTS.values():
                    for key in project_combinations(board):
                        count(combinations[key],rank)
                        combinations[key]["unformed"] += int(label == UNFORMED)
                ranks[rank]+=1
                if why and label in guides:
                    grades[label][str(why["grade"])]+=1
                ledger.write(json.dumps(dict(seed=str(seed),rank=rank,comp=label,evidence=why,
                                  other_engines=other_engines(board,label,guides) if valid else [],
                                  candidates=options,board=board),ensure_ascii=False)+"\n")
    assert sum(v["games"] for v in totals.values())==len(seeds)
    mean=sum(k*v for k,v in ranks.items())/len(seeds)
    score=sum(config["score_weights"][k-1]*v for k,v in ranks.items())/len(seeds)
    report=dict(iteration=a.iteration if a.iteration is not None else spec["iteration"],
                panel=a.panel.name,policy_sha256=policy,mean_rank=mean,score=score,
                bank_sha256=spec["arena"]["holdout_bank_sha256"],seed_manifest=config["seeds_sha256"],
                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                classifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                ranks=[ranks[i] for i in range(1,9)],comps=totals,guide_grades=grades,from_legacy=migration)
    if source in SNAPSHOTS.values():
        report.update(guide_version=a.guide_version, cards_sha256=read(source)["cards_sha256"],
                      project_combinations=combinations)
    (a.output/"summary.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    write_markdown(a.output/"report.md",report,guides)

if __name__=="__main__":
    main()
