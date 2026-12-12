"""Measure playback lag and observed recruit submissions in a Hearthstone Power.log."""
import argparse
import json
from pathlib import Path
import re
from statistics import median


STAMP = re.compile(rb'^[DIWE] (\d\d):(\d\d):(\d\d\.\d+) ')
PHASE = re.compile(rb'(GameState|PowerTaskList)\.DebugPrintPower\(\) -\s+TAG_CHANGE Entity=GameEntity tag=BACON_IN_COMBAT_PHASE value=([01])\b')
GAME = re.compile(rb'GameState\.DebugPrintPower\(\) - (?:CREATE_GAME|RESET_GAME)\s*$')
END = b'TAG_CHANGE Entity=GameEntity tag=STATE value=COMPLETE'
SEND = b'GameState.SendOption() - selectedOption='
CHOICE = re.compile(rb'GameState\.SendChoices\(\) -\s+m_chosenEntities\[0\]=')


def combat_windows(lines):
    windows = []
    epoch = 0
    previous = None
    day = 0
    active = False
    row = None
    for line in lines:
        if not line.endswith(b'\n'):
            continue
        if GAME.search(line):
            row = None
            active = True
            # A reconnect can emit CREATE_GAME again in the same live match.
            epoch += 1
            fight = 0
            continue
        if not active:
            continue
        if END in line and b'GameState.DebugPrintPower()' in line:
            active = False
            continue
        choice = b'GameState.SendChoices()' in line and CHOICE.search(line) is not None
        submit = SEND in line or choice
        if not submit and b'tag=BACON_IN_COMBAT_PHASE' not in line:
            continue
        phase = None if submit else PHASE.search(line)
        stamp = STAMP.match(line)
        if not stamp or not (submit or phase):
            continue
        h, m, s = stamp.groups()
        seconds = int(h) * 3600 + int(m) * 60 + float(s)
        if previous is not None and previous - seconds > 43200:
            day += 86400
        previous = seconds
        now = day + seconds
        if submit:
            if row and 'playback_end' in row:
                row.setdefault('first_submission', now)
                row['last_submission'] = now
                row['submissions'] += 1
                if choice:
                    row['choice_submissions'] += 1
            continue
        side, value = phase.groups()
        if (side, value) == (b'GameState', b'1'):
            if row and 'server_end' not in row:
                continue
            if row:
                row['next_combat'] = now
            fight += 1
            row = dict(epoch=epoch, combat=fight, submissions=0, choice_submissions=0)
            windows.append(row)
        elif row is not None:
            if (side, value) == (b'GameState', b'0'):
                row.setdefault('server_end', now)
            elif (side, value) == (b'PowerTaskList', b'1'):
                row.setdefault('playback_start', now)
            elif ((side, value) == (b'PowerTaskList', b'0')
                  and 'playback_start' in row and 'server_end' in row):
                row.setdefault('playback_end', now)

    intervals = dict(playback_lag_s=('server_end', 'playback_end'),
                     first_submission_delay_s=('playback_end', 'first_submission'),
                     last_submission_to_combat_s=('last_submission', 'next_combat'))
    results = []
    for row in windows:
        item = {key: row[key] for key in ('epoch', 'combat', 'submissions', 'choice_submissions')}
        for name, (start, end) in intervals.items():
            item[name] = (round(row[end] - row[start], 3)
                          if start in row and end in row and row[end] >= row[start] else None)
        results.append(item)
    summary = {}
    for name in intervals:
        values = [item[name] for item in results if item[name] is not None]
        summary[name] = dict(count=len(values), median=median(values), min=min(values),
                             max=max(values)) if values else dict(count=0)
    return dict(state_epochs=epoch, summary=summary, windows=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    with parser.parse_args().log.open('rb') as stream:
        print(json.dumps(combat_windows(stream), indent=2))
