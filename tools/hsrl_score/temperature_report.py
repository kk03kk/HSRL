"""Summarize the completed temperature trial and matched late-game evidence."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, median
import sys

from score import publish, read, sha


def ledger(directory):
    records = {}
    for shard in sorted(directory.glob('*.json.gz')):
        with gzip.open(shard, 'rt') as stream:
            for row in json.load(stream)['rows']:
                assert row['seed'] not in records
                records[row['seed']] = row
    return records


def late_game(before, after):
    assert before.keys() == after.keys() and len(before) == 2016
    same_heroes = 0
    for seed, a in before.items():
        b = after[seed]
        assert (a['seat'], a['lobby']) == (b['seat'], b['lobby'])
        first = [{item['seat']: item for item in r['warband']['installed'] if item['turn']==1} for r in (a,b)]
        assert {i:v['donor'] for i,v in first[0].items()} == {i:v['donor'] for i,v in first[1].items()}
        same_heroes += all(first[0][i]['hero']==first[1][i]['hero'] for i in first[0])
    rounds = {}
    for turn in range(9,16):
        boards = [{seed: p for seed,r in data.items() for p in r['rounds'] if p['turn']==turn}
                  for data in (before,after)]
        combats = [{seed: p for seed,r in data.items() for p in r['warband']['focal_combats'] if p['turn']==turn}
                   for data in (before,after)]
        both = boards[0].keys() & boards[1].keys()
        comp = combats[0].keys() & combats[1].keys()
        power = lambda row: row['attack']+row['health']
        damage = lambda r: r['damage'] if r['outcome']=='loss' else 0
        rounds[str(turn)] = dict(reach=[len(v) for v in boards], matched_reach=len(both),
                                 median_power=[median(map(power,v.values())) if v else None for v in boards],
                                 matched_median_power=[median(power(v[i]) for i in both) if both else None for v in boards],
                                 matched_median_power_delta=(median(power(boards[1][i])-power(boards[0][i]) for i in both)
                                                            if both else None),
                                 median_tier=[median(r['tier'] for r in v.values()) if v else None for v in boards],
                                 combats=[Counter(p['outcome'] for p in v.values()) for v in combats],
                                 matched_combats=[Counter(v[i]['outcome'] for i in comp) for v in combats],
                                 matched_damage_received=[mean(damage(v[i]) for i in comp) if comp else None for v in combats])
    return dict(paired_games=len(before), identical_first_donors=len(before), identical_opponent_heroes_t1=same_heroes,
                rounds=rounds,
                games_with_formation_labels=[sum(bool(x['formations']) for x in v.values()) for v in (before,after)])


def training(folder):
    summary = read(folder/'summary.json')
    rows = [read(folder/f'iteration-{i:03}.json') for i in range(1881,summary['iterations']+1)]
    assert rows and summary['config']['branch']['temperature']==2.0
    assert summary['config']['placement_utility']==[1,.5,0,-.1,-.2,-.4,-.7,-1]
    assert summary['config']['bc_kl_scale']==0 and summary['config']['branch']['entropy']==.002

    def block(items):
        counts = defaultdict(Counter)
        stats = [r['sampling'] for r in items]; opt = [r['optimization'] for r in items]
        for record in stats:
            for key, entry in record['economy'].items():
                if key!='sample': counts[key].update(entry)
        return dict(rollout_games=sum(r['terminal_events'] for r in stats), decisions=sum(r['decisions'] for r in stats),
                    optimizer_steps=sum(r['optimizer_steps'] for r in opt), stops=Counter(r['stop'] for r in opt),
                    entropy=mean(r['entropy'] for r in opt), mean_train_score=mean(r['fields']['seven']['utility'] for r in stats),
                    mean_value_mse=mean(r['value'] for r in opt), median_kl=median(r['after']['kl'] for r in opt),
                    max_kl=max(r['after']['kl'] for r in opt), median_clip_fraction=median(r['clip_fraction'] for r in opt),
                    max_initial_log_ratio_rms=max(r['before']['log_ratio_rms'] for r in opt),
                    turn_limit_replacements=sum(len(r['turn_limit_replacements']) for r in stats),
                    decisions_per_sampling_second=sum(r['decisions'] for r in stats)/sum(r['rollout_seconds'] for r in stats),
                    economy=counts)
    window=max(1,min(20,len(rows)//2))
    return dict(start=1880,end=summary['iterations'],elapsed_seconds=summary['elapsed_seconds'],stop_reason=summary['reason'],
                hardware=summary['config']['gpu'],window_rounds=window, first=block(rows[:window]), last=block(rows[-window:]),
                totals=block(rows), actual_temperature=summary['config']['branch']['temperature'],
                next_game_seed=rows[-1]['sampling']['seed_range'][1])


def decision_changes(data):
    groups=defaultdict(list)
    for r in data['same_state_odds']:
        groups[r['label']].append(r)
        if r['label']=='save_armor' and r['armor']>5:
            groups['armor_above_five'].append(r)
    answer={}
    for k,rows in groups.items():
        by_model={}
        for model in ('before','after'):
            by_model[model] = dict(alternative_argmax=sum(r['by_model'][model]['argmax']==r['alternative'] for r in rows),
                                   original_argmax=sum(r['by_model'][model]['argmax']==r['original'] for r in rows),
                                   alt_p16=median(r['by_model'][model]['odds']['1.16'][1] for r in rows),
                                   alt_p2=median(r['by_model'][model]['odds']['2.0'][1] for r in rows))
        answer[k]=dict(cases=len(rows),**by_model)
    return answer


if __name__=='__main__':
    work = Path(sys.argv[1]); v6=work.parent/'37.2-firestone-v6-20261203'
    scores=read(work/'score.json'); diagnostics=read(work/'diagnostics.json')
    expected=(work/'endpoint.sha256').read_text().split()[0]
    assert expected==sha(work/'training/latest.pt')==scores['candidate']['checkpoint_sha256']==diagnostics['candidate_sha256']
    evidence=dict(training=training(work/'training'), score=scores,
                  late=late_game(ledger(v6/'evaluation'),ledger(work/'heldout')),
                  economy_cases=decision_changes(diagnostics), native_greedy=diagnostics['native_greedy'],
                  frozen_exploration=diagnostics['frozen_exploration'])
    publish(work/'report.json',evidence)
