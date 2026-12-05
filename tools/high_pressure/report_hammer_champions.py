"""Summarize exact champion replays and preview final-combat counterfactuals."""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
from statistics import mean, median


SHIELD, WINDFURY, REBORN, VENOM, POISON, CLEAVE = 2, 4, 8, 16, 32, 512
HAMMER = "PRE15_134549"


def power(board):
    return sum(m["atk"]+m["hp"] for m in board if not m["destroyed"] and m["hp"]>0)


def quantiles(values):
    xs=sorted(values)
    return dict(min=xs[0], p10=xs[round((len(xs)-1)*.1)], p50=median(xs),
                p90=xs[round((len(xs)-1)*.9)], max=xs[-1]) if xs else None


def shield(m):
    return bool(m["kw"] & SHIELD and m["shield_hits"])


def show(m,cards):
    c=cards[m["card"]&65535]
    return dict(name=c["name_zh"] or c["name"], id=c["normal"] or c["id"],
                attack=m["atk"], health=m["hp"], counter=m["counter"], golden=m["golden"],
                kw=m["kw"], hits=m["shield_hits"], eid=m["eid"],
                attached=[cards[a&65535]["id"] for a in m["attached"]])


def compact(record,cards):
    row=record["row"]
    seat=row["seat"]
    turn=row["rounds"][-1]["turn"]
    last=record["battles"][str(turn)]["combat"]
    side=int(last["a"]!=seat)
    assert last["b"] is not None and last["winner"]==side
    other=last["a"] if side else last["b"]
    frames=[f["boards"] for f in last["frames"]]
    own,enemy=frames[0][side],frames[0][1-side]
    start=record["final_before"]
    start_power=power(own)
    enemy_power=power(enemy)
    receipt=next(e for e in row["warband"]["installed"] if (e["seat"],e["turn"])==(other,turn))
    own_stats,enemy_stats=last["warband_stats"][side],last["warband_stats"][1-side]
    board,foe=[show(m,cards) for m in own],[show(m,cards) for m in enemy]
    power_trace=[(power(pair[side]),power(pair[1-side])) for pair in frames]
    hammer_gains={}
    initial_sizes={m["eid"]:len(m.get("mods",())) for m in own}
    for pair in frames:
        for m in pair[side]:
            eid=m["eid"]
            gains=sum(x["atk"]+x["hp"] for x in m.get("mods",())[initial_sizes.get(eid,0):]
                      if x["src"] is not None and (cards[x["src"]&65535]["normal"] or cards[x["src"]&65535]["id"])==HAMMER)
            hammer_gains[eid]=max(gains,hammer_gains.get(eid,0))
    return dict(seed=row["seed"], seat=seat, opponent=other, turn=turn,
                hero=cards[start["players"][seat]["hero"]]["name_zh"],
                first_four=next(f["turn"] for f in row["rounds"] if f["tier"]==4),
                formed=next(f["turn"] for f in row["rounds"] if "hammer" in f.get("signatures",())),
                health=start["players"][seat]["health"]+start["players"][seat]["armor"],
                enemy_health=start["players"][other]["health"]+start["players"][other]["armor"],
                active=sum(p["alive"] for p in start["players"]), damage=last["damage"],
                enemy_tier=receipt["tier"], bank_power=receipt["power"], start_power=start_power,
                enemy_power=enemy_power, ratio=round(enemy_power/start_power,5),
                shields=sum(shield(m) for m in own), enemy_shields=sum(shield(m) for m in enemy),
                own_peak=max(p[0] for p in power_trace), enemy_peak=max(p[1] for p in power_trace),
                hammer_amp=sum(m["counter"]+1+int(m["golden"]) for m in board if m["id"]==HAMMER),
                hammer_instances=sum(m["id"]==HAMMER for m in board),
                hammer_gains=sum(hammer_gains.values()), own_stats=own_stats, enemy_stats=enemy_stats,
                board=board, foe=foe, power_trace=power_trace)


def preview(record, row, cards, n, cases=None):
    import taverngym as tg

    initial=record["final_before"]
    seat,other=row["seat"],row["opponent"]
    command=json.dumps(dict(cmd="combat_preview",a=seat,b=other,n=n,details=True))

    def fight(state, replacement=None):
        game=tg.Game.from_json(json.dumps(state,separators=(",",":")))
        if replacement is not None:
            index, card, attack, health=replacement
            game.debug(json.dumps(dict(cmd="remove",p=other,zone="board",index=index)))
            game.debug(json.dumps(dict(cmd="add_minion",p=other,zone="board",pos=index,
                                       card=card,atk=attack,hp=health)))
        x=json.loads(game.debug(command))
        assert all(not i["truncated"] for i in x["trials"])
        return x["win_a"], x["win_b"], x["tie"]

    outcomes={"original":fight(initial)} if cases is None else {}
    for scenario in cases or ("reset_hammer", "stats_plus_25pct", "stats_plus_50pct", "single_windfury",
                              "single_cleave", "single_shield", "single_poison", "cleave_and_shield"):
        hypothetical=deepcopy(initial)
        own=hypothetical["players"][seat]["board"]
        enemy=hypothetical["players"][other]["board"]
        lead=max(enemy[:3], key=lambda m:m["atk"])
        if scenario=="reset_hammer":
            for m in own:
                c=cards[m["card"]&65535]
                if (c["normal"] or c["id"])==HAMMER:
                    m["counter"]=0
                for i,att in enumerate(m["attached"]):
                    c=cards[att&65535]
                    if (c["normal"] or c["id"])==HAMMER and i<len(m["attachment_data"]):
                        m["attachment_data"][i]=0
        if scenario.startswith("stats_"):
            factor=1.25 if scenario=="stats_plus_25pct" else 1.5
            for m in enemy:
                for key in ("atk","hp","max_hp","peak_atk","peak_hp","temp_atk","temp_hp"):
                    m[key]=round(m[key]*factor)
        if scenario in ("single_cleave","cleave_and_shield"):
            lead["kw"]|=CLEAVE
        if scenario in ("single_shield","cleave_and_shield"):
            lead["kw"]|=SHIELD
            lead["shield_hits"]=max(lead["shield_hits"],1)
            lead["shield_max"]=max(lead["shield_max"],1)
        if scenario=="single_windfury":
            lead["kw"]|=WINDFURY
        if scenario=="single_poison":
            lead["kw"]|=VENOM
        if scenario=="one_blast_box":
            outcomes[scenario]=fight(hypothetical,(0,"BG36_620",enemy[0]["atk"],enemy[0]["hp"]))
        elif scenario=="one_leeroy":
            front=enemy[0]
            # Keep normal Leeroy fragile and preserve both aggregate stat totals.
            receiver=max(enemy[1:],key=lambda m:m["hp"])
            for field, base in (("atk",6),("hp",2)):
                receiver[field]+=front[field]-base
            receiver["max_hp"]=max(receiver["hp"],receiver["max_hp"])
            outcomes[scenario]=fight(hypothetical,(0,"BG23_318",6,2))
        else:
            outcomes[scenario]=fight(hypothetical)
    return outcomes


def aggregate(rows):
    keys=("health","enemy_health","shields","enemy_shields","start_power","bank_power","enemy_power",
          "ratio","own_peak","hammer_amp","hammer_instances","hammer_gains","damage")
    cards=Counter(c["name"] for r in rows for c in {x["name"]:x for x in r["board"]}.values())
    return dict(n=len(rows), turns=Counter(r["turn"] for r in rows), formed=Counter(r["formed"] for r in rows),
                four=Counter(r["first_four"] for r in rows), active=Counter(r["active"] for r in rows),
                heroes=Counter(r["hero"] for r in rows), quantities={k:quantiles([r[k] for r in rows]) for k in keys},
                own_shields=Counter(r["shields"] for r in rows), enemy_shields=Counter(r["enemy_shields"] for r in rows),
                opponent_keywords={label:sum(any(m["kw"]&bits for m in r["foe"]) for r in rows)
                    for label,bits in dict(reborn=REBORN,cleave=CLEAVE,windfury=WINDFURY,poison=VENOM|POISON).items()},
                cards=cards, ratio_5=sum(r["ratio"]>=5 for r in rows), ratio_10=sum(r["ratio"]>=10 for r in rows),
                power_mismatch=sum(r["bank_power"]!=r["enemy_power"] for r in rows),
                own_stats={k:quantiles([r["own_stats"][k] for r in rows]) for k in rows[0]["own_stats"]},
                opp_stats={k:sum(r["enemy_stats"][k]>0 for r in rows) for k in rows[0]["enemy_stats"]})


def review(work,catalog,n,extra):
    cards=json.loads(catalog.read_text(encoding="utf8"))["cards"]
    groups=defaultdict(list)
    for shard in sorted(work.glob("replay-*.json.gz")):
        with gzip.open(shard,"rt",encoding="utf8") as stream:
            data=json.load(stream)
        for name,records in data["arms"].items():
            for record in records:
                row=compact(record,cards)
                if name=="high" and n:
                    row["previews"]=preview(record,row,cards,n,extra)
                groups[name].append(row)
        print(shard.name,{k:len(v) for k,v in groups.items()},flush=True)
    assert {k:len(v) for k,v in groups.items()}==dict(high=76,previous=228,v6=131)
    for rows in groups.values():
        assert len({r["seed"] for r in rows})==len(rows)
        rows.sort(key=lambda r:(r["turn"],r["seed"]))
    summaries={k:aggregate(rows) for k,rows in groups.items()}
    if n:
        high=groups["high"]
        sims={}
        reference={r["seed"]:r["previews"]["original"][0] for r in high} if not extra else {
            r["seed"]:r["previews"]["original"][0]
            for r in json.loads((work/"hammer-details.json").read_text(encoding="utf8"))["high"]}
        for case in high[0]["previews"]:
            rates=[r["previews"][case][0] for r in high]
            drops=[r["previews"][case][0]-reference[r["seed"]] for r in high]
            sims[case]=dict(mean_win=mean(rates), median_win=median(rates),
                            drop_from_original=mean(drops), below_half=sum(x<.5 for x in rates))
        summaries["counterfactuals"]=dict(n_per_match=n,cases=sims)
    if extra:
        (work/"hammer-card-previews.json").write_text(json.dumps({
            "summary":summaries["counterfactuals"],
            "by_seed":{r["seed"]:r["previews"] for r in groups["high"]},
        },indent=2)+"\n", encoding="utf8")
        return
    (work/"hammer-details.json").write_text(json.dumps(groups,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (work/"hammer-summary.json").write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    with (work/"hammer-finals.tsv").open("w",encoding="utf-8-sig",newline="") as stream:
        columns=["field","seed","hero","turn","active","health","enemy_health","start_power","enemy_power",
                 "ratio","shields","enemy_shields","hammer_amp","own_peak","hammer_gains","damage","board","foe"]
        out=csv.DictWriter(stream,fieldnames=columns,delimiter="\t",extrasaction="ignore")
        out.writeheader()
        for name,rows in groups.items():
            for row in rows:
                lineup=lambda key:" | ".join(f"{m['name']} {m['attack']}/{m['health']}" for m in row[key])
                out.writerow(row|dict(field=name,board=lineup("board"),foe=lineup("foe")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("catalog",type=Path)
    p.add_argument("--simulations",type=int,default=0)
    p.add_argument("--extra",nargs="+",choices=("one_blast_box","one_leeroy"))
    args=p.parse_args()
    review(args.work,args.catalog,args.simulations,args.extra)
