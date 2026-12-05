"""Freeze fresh holdout panels and advance V2.1 only after validated paired scoring."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def write(path, data):
    tmp = path.with_suffix('.pending')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def checked(path, digest):
    assert sha(path) == digest, path
    return path


def check_manifest(folder, name):
    subprocess.run(['sha256sum', '--quiet', '--check', name], cwd=folder, check=True)


def seal_stage(campaign, plan):
    import torch
    import taverngym as tg
    from rollout_retry import spare_seed_range

    runtime = Path(plan['arena']['runtime'])
    assert tg.build_info()['source_hash'] == plan['arena']['engine']
    assert (tg.OBS_FLOATS, tg.OBS_CARDS, tg.N_ACTIONS) == (4131, 130, 335)
    assert not (campaign / 'panels.json').exists()
    work = campaign / 'stage-01'
    release = read(work / 'project/deploy/37.2-headless.json')
    source = plan['source_policy']
    bundle = torch.load(checked(Path(source['path']), source['sha256']), map_location='cpu', weights_only=True)
    assert bundle['iteration'] == plan['iteration']
    policy = campaign / 'V2.1-5513-main-model.pt'
    torch.save(dict(iteration=bundle['iteration'], model=bundle['model'], meta={'source':plan['arena']['engine']},
                    policy={'schema':'main-model-only', 'source_sha256':plan['initial_checkpoint_sha256']}),
               policy.with_suffix('.pending'))
    policy.with_suffix('.pending').replace(policy)
    initial = dict(iteration=bundle['iteration'], checkpoint=plan['initial_checkpoint'],
                   checkpoint_sha256=plan['initial_checkpoint_sha256'], policy=str(policy), policy_sha256=sha(policy))
    write(campaign / 'initial.json', initial)

    manifest = read(checked(runtime / 'pools/manifest.json', plan['arena']['pool_manifest_sha256']))
    occupied = {row['seed'] for split in manifest['splits'].values()
                for turn in split['turns'].values() for row in turn['provenance']}
    old_panel = release['evaluation']
    old_protected = release['training']['protected_seed_manifest']
    occupied.update(row['seed'] for row in read(checked(runtime / old_panel['seed_manifest'],
                                                         old_panel['seed_manifest_sha256'])))
    occupied.update(row['seed'] for row in read(checked(Path(old_protected['path']), old_protected['sha256'])))
    config = read(work / 'resume-entry.json')['configuration']
    start = config['first_seed']
    end = start + config['iterations'] * config['games']
    spare_start, spare_end = spare_seed_range(start, end)
    assert plan['panel_games'] == 252 * 8
    rules = tg.hsrl_config_json()
    panels = []
    for segment in range(1, plan['panel_count'] + 1):
        rows = {}
        seed_base = 37_220_000_000_000_000 + 20_261_205 * 1_000_000 + segment * 100_000
        for seed in range(seed_base, seed_base + 50_000):
            if seed in occupied or start <= seed < end or spare_start <= seed < spare_end:
                continue
            seat = seed % 8
            lobby = json.loads(tg.Game(seed, rules).state_json())['lobby_races']
            assert lobby.bit_count() == 5 and lobby < 1024
            rows.setdefault((seat, lobby), dict(seed=seed, seat=seat, lobby=lobby))
            if len(rows) == plan['panel_games']:
                break
        assert len(rows) == plan['panel_games']
        ordered = [rows[key] for key in sorted(rows)]
        occupied.update(row['seed'] for row in ordered)
        path = campaign / f'panel-{segment:02}.json'
        write(path, ordered)
        panels.append(dict(path=str(path), sha256=sha(path), games=len(rows), lobbies=252, shard_size=252))
    write(campaign / 'panels.json', dict(initial_sha256=sha(campaign / 'initial.json'), panels=panels,
          scheduled_train_seeds=[start, end], reserved_train_spares=[spare_start, spare_end]))
    print(json.dumps(panels), flush=True)


def endpoint(work, *, verify=False):
    record = read(work / 'endpoint.json')
    state, policy = work / 'training/latest.pt', work / 'final-policy.pt'
    if verify:
        checked(state, record['checkpoint_sha256'])
        checked(policy, record['policy_sha256'])
    assert record['execution']['mode'] == 'microbatch-graph'
    assert record['config']['branch']['policy_mode'] == 'main-model-only'
    return dict(iteration=record['iteration'], checkpoint=str(state), checkpoint_sha256=record['checkpoint_sha256'],
                policy=str(policy), policy_sha256=record['policy_sha256'])


def submit(campaign, work, key, args, command, *, dependency=None, array=False):
    receipt = work / f'{key}.job'
    if receipt.exists():
        job = receipt.read_text().strip()
    else:
        suffix = '%A-%a' if array else '%j'
        deps = [f'--dependency={dependency}', '--kill-on-invalid-dep=yes'] if dependency else []
        job = subprocess.check_output(['sbatch', '--parsable', '-J', f'hsrl-v21-{key}-{work.name[-2:]}',
                                       '-o', str(work / f'{key}-{suffix}.log'), *args, *deps, *map(str, command)],
                                      cwd=campaign, text=True).strip().split(';')[0]
        assert job.isdigit(), job
        receipt.write_text(job + '\n')
    assert job.isdigit(), job
    return job


def inputs(stage):
    return [line.split(maxsplit=1)[1] for line in (stage / 'inputs.sha256').read_text().splitlines()]


def prepare(campaign, work, parent):
    source = campaign / 'stage-01'
    check_manifest(source, 'inputs.sha256')
    work.mkdir()
    for filename in inputs(source):
        dst = work / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / filename, dst)
    (work / 'project/artifacts').symlink_to((source / 'project/artifacts').resolve(), target_is_directory=True)
    state = Path(parent['checkpoint'])
    (work / 'training').mkdir()
    os.link(checked(state, parent['checkpoint_sha256']), work / 'training/latest.pt')
    receipt = read(source / 'resume-entry.json')
    receipt.update(iteration=parent['iteration'], checkpoint_sha256=parent['checkpoint_sha256'],
                   parent_sha256=parent['checkpoint_sha256'], selected_parent=parent)
    write(work / 'resume-entry.json', receipt)
    (work / 'inputs.sha256').write_text(''.join(f'{sha(work / name)}  {name}\n' for name in inputs(source)))
    shutil.copyfile(source / 'admission.json', work / 'admission.json')
    (work / 'admission.sha256').write_text(''.join(f'{sha(work / name)}  {name}\n'
                                                for name in ('admission.json', 'inputs.sha256')))


def arm(campaign, segment, parent=None, incumbent=None):
    frozen = read(campaign / 'panels.json')
    initial = read(checked(campaign / 'initial.json', frozen['initial_sha256']))
    parent, incumbent = parent or initial, incumbent or initial
    work = campaign / f'stage-{segment:02}'
    if not work.exists():
        prepare(campaign, work, parent)
    check_manifest(work, 'inputs.sha256')
    assert read(work / 'resume-entry.json')['checkpoint_sha256'] == parent['checkpoint_sha256']
    panel = frozen['panels'][segment - 1]
    checked(Path(panel['path']), panel['sha256'])
    names = {entry['iteration']:entry for entry in (initial, parent, incumbent)}
    route = dict(parent=parent, incumbent=incumbent, initial=initial, references=list(names.values()), panel=panel)
    route_path = work / 'routing.json'
    if route_path.exists():
        assert read(route_path) == route
    else:
        write(route_path, route)
    release = read(work / 'project/deploy/37.2-headless.json')
    release['name'] = 'HSRL V2.1 independent evaluation'
    release['arena']['name'] = 'V2.1 holdout'
    release['evaluation'].update(games=panel['games'], lobbies=panel['lobbies'], shard_size=panel['shard_size'],
                                 seed_manifest=panel['path'], seed_manifest_sha256=panel['sha256'])
    release_path = work / 'project/deploy/37.2-v2.1-eval.json'
    if release_path.exists():
        assert read(release_path) == release
    else:
        write(release_path, release)
    runner = campaign / 'v21_campaign.sh'
    train = submit(campaign, work, 'train', ['-p', 'gpu', '--gres=gpu:h100-96:1', '-c', '8', '--mem=48G',
                   '-t', '03:00:00'], [work / 'headless_segment.sh', 'train', work])
    evaluate = submit(campaign, work, 'evaluate', ['-p','gpu','--gres=gpu:h100-47:1','-c','8','--mem=36G',
                      '-t','00:20:00','--array=0-7%2'], [runner, campaign, 'evaluate', segment],
                      dependency=f'afterok:{train}', array=True)
    advance_job = submit(campaign, work, 'advance', ['-p','normal','-c','2','--mem=12G','-t','00:20:00'],
                         [runner, campaign, 'advance', segment], dependency=f'afterok:{evaluate}')
    receipt = dict(train=int(train), evaluate=int(evaluate), advance=int(advance_job), start_iteration=parent['iteration'],
                   checkpoint_sha256=parent['checkpoint_sha256'], routing_sha256=sha(route_path),
                   evaluation_release_sha256=sha(release_path))
    write(work / 'launch.json', receipt)
    print(json.dumps(receipt), flush=True)


def stage_inputs(campaign, segment):
    work = campaign / f'stage-{segment:02}'
    receipt = read(work / 'launch.json')
    route = read(checked(work / 'routing.json', receipt['routing_sha256']))
    panel = route['panel']
    checked(Path(panel['path']), panel['sha256'])
    release_path = checked(work / 'project/deploy/37.2-v2.1-eval.json', receipt['evaluation_release_sha256'])
    return work, route, release_path


def evaluate(campaign, segment):
    work, route, release = stage_inputs(campaign, segment)
    check_manifest(work, 'inputs.sha256')
    index = os.environ['SLURM_ARRAY_TASK_ID']
    candidate = endpoint(work, verify=True)
    for target in (candidate, *route['references']):
        folder = work / 'evaluation' / str(target['iteration'])
        if (folder / f'shard-{index}.json.gz').exists():
            continue
        subprocess.run([sys.executable, '-Bu', str(work / 'evaluate_v13.py'), str(work / 'project'), str(folder), index,
                        '--release', str(release), '--capture-champions', '--main-model-only',
                        '--policy', target['policy'], '--policy-sha256', target['policy_sha256']], check=True)


def compare(before, after, rewards, protocol):
    groups = defaultdict(list)
    assert before.keys() == after.keys()
    for seed, left in before.items():
        right = after[seed]
        assert (left['lobby'], left['seat']) == (right['lobby'], right['seat'])
        groups[left['lobby']].append(rewards[right['rank'] - 1] - rewards[left['rank'] - 1])
    blocks = [(sum(groups[lobby]), len(groups[lobby])) for lobby in sorted(groups)]
    assert len(blocks) == 252
    rng = random.Random(37202101)
    scores = []
    for _ in range(protocol['bootstrap_samples']):
        draw = rng.choices(blocks, k=len(blocks))
        scores.append(sum(points for points, _ in draw) / (10 * sum(n for _, n in draw)))
    scores.sort()

    def interval(tail):
        return [scores[round((len(scores)-1)*p)] for p in (tail, 1-tail)]

    return dict(delta=sum(points for points, _ in blocks)/(10*len(before)), ci95=interval(0.025),
                promotion_ci=interval((1-protocol['promotion_lower_confidence_pct']/100)/2))


def training_summary(work, candidate, parent):
    end = read(work / 'endpoint.json')
    assert end['from_iteration'] == parent['iteration'] < candidate['iteration']
    numbers = range(end['from_iteration'] + 1, end['iteration'] + 1)
    rows = [read(work / 'training' / f'iteration-{i:03}.json') for i in numbers]
    assert [row['iteration'] for row in rows] == list(numbers)
    sampling, updates = ([row[key] for row in rows] for key in ('sampling', 'optimization'))
    assert all(s['terminal_events'] == end['config']['games'] for s in sampling)
    assert all(s['train_bank_sha256'] == sampling[0]['train_bank_sha256'] for s in sampling)
    rollout, update, save = (sum(s[key] for s in sampling) for key in ('rollout_seconds','update_seconds','checkpoint_seconds'))
    decisions = sum(s['decisions'] for s in sampling)
    used = sum(u['updated_decisions'] for u in updates)
    games = sum(s['terminal_events'] for s in sampling)
    assert all(u['after']['kl'] < end['config']['branch']['rollback_kl'] for u in updates)
    assert all(u['before']['log_ratio_rms'] < 1e-5 for u in updates)
    return dict(games=games, decisions=decisions, updated_decisions=used, update_coverage=used/decisions,
                batches=len(rows), elapsed_seconds=end['elapsed_seconds'], rollout_seconds=rollout,
                update_seconds=update, checkpoint_seconds=save, games_per_second=games/(rollout+update+save),
                decisions_per_second=used/(rollout+update+save), sampling_decisions_per_second=decisions/rollout,
                optimizer_steps=sum(u['optimizer_steps'] for u in updates),
                optimizer_stops=dict(Counter(u['stop'] for u in updates)), latest_seed=end['next_game_seed'],
                kl_median=median(u['after']['kl'] for u in updates), kl_max=max(u['after']['kl'] for u in updates),
                old_logp_rms_max=max(u['before']['log_ratio_rms'] for u in updates),
                entropy_median=median(u['entropy'] for u in updates),
                replacement_games=sum(len(s.get('turn_limit_replacements', [])) for s in sampling))


def summarize_campaign(campaign, current):
    rows = [read(campaign / f'stage-{i:02}/results.json') for i in range(1, current['stage']+1)]
    lines = ['# HSRL V2.1 三段训练成绩', '', f'已完成独立评测 {len(rows)} 段。', '',
             '| 段 | 起点→终点 | 有效训练分钟 | 局数 | 更新决策/秒 | 局/秒 | HSRL Score | 对本段起点 | 均名 | 吃鸡率 | 前二率 | 第八率 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        candidate = row['checkpoint']['iteration']
        parent = row['parent']['iteration']
        run, score = row['training'], row['evaluations'][str(candidate)]
        ranks = score['ranks']
        n = sum(ranks)
        lines.append(f"| {row['segment']} | {parent}→{candidate} | {run['elapsed_seconds']/60:.2f} | "
                     f"{run['games']:,} | {run['decisions_per_second']:,.0f} | {run['games_per_second']:.2f} | "
                     f"{score['hsrl_score']:+.4f} | {row['parent']['delta']:+.4f} | {score['avg_place']:.3f} | "
                     f"{ranks[0]/n:.2%} | {sum(ranks[:2])/n:.2%} | {ranks[7]/n:.2%} |")
    lines += ['', f"已独立验证的最佳断点为第 **{current['incumbent']['iteration']}** 轮。", '']
    if current['status'] == 'needs-regression-recovery':
        lines += ['已触发显著退步判定，等待本次运行的恢复诊断。', '']
    for row in rows:
        segment = row['segment']
        candidate = row['checkpoint']['iteration']
        run = row['training']
        source = f'stage-{segment:02}'
        acc = row['evaluations'][str(candidate)]
        high = sorted(acc['champion_comps'].items(), key=lambda x: (-x[1], x[0]))
        lines += [f'## 第 {segment} 段', '',
                  f"相对第 {row['initial']['iteration']} 轮起点的分差为 {row['initial']['delta']:+.4f}，"
                  f"配对 95% 区间 {row['initial']['ci95']}。分差来自该段自己的面板。",
                  f"旧策略概率复算 RMS 最大 {run['old_logp_rms_max']:.2e}，轮末 KL 中位数 {run['kl_median']:.5f}，"
                  f"最大 {run['kl_max']:.5f}，更新覆盖 {run['update_coverage']:.2%}，替换异常局 {run['replacement_games']}。",
                  '冠军终局流派以 ' + ('、'.join(f'{name} {games} 局' for name, games in high[:6]) or '零冠军') + ' 为主。',
                  f' [整段计分和逐回合诊断]({source}/results.json) · '
                  f'[全部冠军棋盘]({source}/evaluation/{candidate}/champions-all.tsv)', '']
    pending = campaign / 'summary.pending'
    pending.write_text('\n'.join(lines), encoding='utf-8')
    pending.replace(campaign / 'summary.md')


def advance(campaign, plan, segment):
    from compare_percentile_curve import summarize
    from diagnose_v20_progress import digest_board, turns
    from report_curve_champions import export_champions, load_evaluation

    work, route, release_path = stage_inputs(campaign, segment)
    check_manifest(work, 'inputs.sha256')
    candidate = endpoint(work, verify=True)
    training = training_summary(work, candidate, route['parent'])
    assert read(work / 'endpoint.json')['config'] == read(work / 'resume-entry.json')['configuration']
    arena, protocol = plan['arena'], plan['protocol']
    release = read(release_path)
    panel = release['evaluation']
    seeds = read(Path(panel['seed_manifest']))
    cards = read(Path(arena['runtime']) / 'source/crates/taverngym/data/cards-37.2.json')['cards']
    report = dict(segment=segment, training=training, checkpoint=candidate, evaluations={}, comparisons={})
    games = {}
    for ref in (candidate, *route['references']):
        i = ref['iteration']
        identity = dict(engine=arena['engine'], wheel_sha256=arena['wheel_sha256'], iteration=i,
                        seed_manifest=panel['seed_manifest_sha256'], policy=ref['policy_sha256'],
                        bank=arena['holdout_bank_sha256'], ghost_policy=arena['ghost_policy'], main_model_only=True)
        target = work / 'evaluation' / str(i)
        rows, champs, hashes = load_evaluation(target, seeds, identity, panel['shard_size'], sha(release_path))
        export = export_champions(target, champs, cards, {'hammer':'五本及以上硬锤'})
        metrics = summarize(rows, protocol['rewards_tenths'])
        report['evaluations'][i] = metrics | dict(champion_comps=dict(Counter(row[1] for row in export)),
               turns={t:digest_board(list(current.values())) for t, current in turns(rows).items()}, shard_sha256=hashes)
        games[i] = rows
    for label in ('parent', 'initial', 'incumbent'):
        old = route[label]['iteration']
        engine_pair = report['comparisons'].get(old)
        if engine_pair is None:
            engine_pair = compare(games[old], games[candidate['iteration']], protocol['rewards_tenths'], protocol)
            report['comparisons'][old] = engine_pair
        report[label] = {'iteration':old, **engine_pair}
    decision = report['incumbent']
    regress = any(report[ref]['delta'] <= protocol['rollback_max_delta'] and report[ref]['ci95'][1] < 0
                  for ref in ('parent','incumbent'))
    promotion = not regress and decision['delta'] >= protocol['promote_min_delta'] and decision['promotion_ci'][0] > 0
    report['decision'] = dict(promoted=promotion, material_regression=regress, incumbent=candidate if promotion else route['incumbent'])
    write(work / 'results.json', report)
    current = dict(stage=segment, **report['decision'])
    if segment < plan['stages']:
        if regress:
            current['status'] = 'needs-regression-recovery'
        else:
            arm(campaign, segment+1, candidate, current['incumbent'])
            current['status'] = 'next-stage-submitted'
    else:
        current['status'] = 'completed'
    write(campaign / 'status.json', current)
    summarize_campaign(campaign, current)
    print(json.dumps(current, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze','arm','evaluate','advance'))
    parser.add_argument('campaign', type=Path)
    parser.add_argument('segment', nargs='?', type=int)
    args = parser.parse_args()
    plan = read(args.campaign / 'v21.json')
    if args.mode != 'freeze':
        assert 1 <= args.segment <= plan['stages']
    if args.mode == 'freeze':
        seal_stage(args.campaign, plan)
    elif args.mode == 'arm':
        arm(args.campaign, args.segment)
    elif args.mode == 'evaluate':
        evaluate(args.campaign, args.segment)
    else:
        advance(args.campaign, plan, args.segment)


if __name__ == '__main__':
    main()
