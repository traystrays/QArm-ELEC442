"""
Analyse the pick trials (plan Step 8) and pick the better perception and controller.

pick_manager appends one row per pick to data/trials.csv. After each pick, fill in by hand:
    success         1 = picked, lifted and placed in the correct bin; 0 = anything else
    grasp_error_mm  gripper centre to object centre just before the gripper closed (ruler)
    notes           optional, e.g. 'stress' for runs with a deliberately wrong hand-eye matrix

    python scripts/analyze_trials.py data/trials.csv
    python scripts/analyze_trials.py data/trials.csv --exclude-notes stress

Metrics (primary first): success rate with a 95 % Wilson interval, median grasp error,
median cycle time, failure reasons. Perception is compared with both controllers pooled,
and control with both perceptions pooled.

Decision rule: the higher success rate wins; if the two rates are within 10 percentage
points (or their intervals overlap heavily), the smaller median grasp error decides,
then the shorter median cycle time.
"""
import argparse
import csv
import math
from collections import Counter, defaultdict

import numpy as np


def wilson(k, n, z=1.96):
    """95 % Wilson score interval for k successes out of n."""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float('nan')


def load(path, exclude_notes=None, only_notes=None):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            notes = (r.get('notes') or '').lower()
            if exclude_notes and exclude_notes.lower() in notes:
                continue
            if only_notes and only_notes.lower() not in notes:
                continue
            s = (r.get('success') or '').strip()
            if s not in ('0', '1'):
                continue                       # not scored yet
            rows.append({'control': r['control'].lower(), 'perception': r['perception'].upper(),
                         'success': int(s), 'error': _f(r.get('grasp_error_mm')),
                         'time': _f(r.get('duration_s')), 'result': r.get('result', '')})
    return rows


def summarise(rows):
    n = len(rows)
    k = sum(r['success'] for r in rows)
    lo, hi = wilson(k, n)
    errs = [r['error'] for r in rows if np.isfinite(r['error'])]
    times = [r['time'] for r in rows if np.isfinite(r['time'])]
    fails = Counter(r['result'] for r in rows if not r['success'])
    return {'n': n, 'k': k, 'rate': k / n if n else float('nan'), 'lo': lo, 'hi': hi,
            'err_med': float(np.median(errs)) if errs else float('nan'),
            'time_med': float(np.median(times)) if times else float('nan'), 'fails': fails}


def line(name, s):
    return (f'{name:<14} {s["k"]:>3}/{s["n"]:<3} {100 * s["rate"]:6.1f}%  [{100 * s["lo"]:5.1f}, {100 * s["hi"]:5.1f}]'
            f'  {s["err_med"]:8.1f}  {s["time_med"]:8.1f}')


def decide(a_name, a, b_name, b):
    if a['n'] == 0 or b['n'] == 0:
        return 'not enough data'
    diff = a['rate'] - b['rate']
    if abs(diff) > 0.10:
        win = a_name if diff > 0 else b_name
        overlap = not (a['lo'] > b['hi'] or b['lo'] > a['hi'])
        note = ' (intervals overlap: not statistically significant)' if overlap else ''
        return f'{win} by success rate ({100 * abs(diff):.0f} points){note}'
    if np.isfinite(a['err_med']) and np.isfinite(b['err_med']) and a['err_med'] != b['err_med']:
        win = a_name if a['err_med'] < b['err_med'] else b_name
        return f'{win} by grasp error (success rates within 10 points)'
    if np.isfinite(a['time_med']) and np.isfinite(b['time_med']):
        win = a_name if a['time_med'] < b['time_med'] else b_name
        return f'{win} by cycle time (success and grasp error tied)'
    return 'tie'


def analyse(rows):
    out = []
    head = f'{"":<14} {"picks":>7} {"rate":>7}  {"95% CI":>14}  {"err mm":>8}  {"time s":>8}'
    groups = defaultdict(list)
    for r in rows:
        groups[(r['perception'], r['control'])].append(r)
    out.append('Per combination')
    out.append(head)
    for key in sorted(groups):
        out.append(line(f'{key[0]}-{key[1].upper()}', summarise(groups[key])))
    per = {p: summarise([r for r in rows if r['perception'] == p]) for p in ('A', 'B')}
    ctl = {c: summarise([r for r in rows if r['control'] == c]) for c in ('pbvs', 'ibvs')}
    out.append('\nPerception (both controllers pooled)')
    out.append(head)
    out += [line(p, per[p]) for p in ('A', 'B')]
    out.append('Better perception: ' + decide('A', per['A'], 'B', per['B']))
    out.append('\nControl (both perceptions pooled)')
    out.append(head)
    out += [line(c.upper(), ctl[c]) for c in ('pbvs', 'ibvs')]
    out.append('Better controller: ' + decide('PBVS', ctl['pbvs'], 'IBVS', ctl['ibvs']))
    fails = Counter()
    for r in rows:
        if not r['success']:
            fails[r['result'] or 'failed (no reason logged)'] += 1
    if fails:
        out.append('\nFailures')
        out += [f'  {n:3d}  {reason}' for reason, n in fails.most_common()]
    return '\n'.join(out), per, ctl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default='data/trials.csv')
    ap.add_argument('--exclude-notes', help='skip rows whose notes contain this word (e.g. stress)')
    ap.add_argument('--only-notes', help='use only rows whose notes contain this word')
    a = ap.parse_args()
    rows = load(a.csv, a.exclude_notes, a.only_notes)
    if not rows:
        raise SystemExit('No scored rows: fill in the success column (1/0) in the CSV first.')
    text, _, _ = analyse(rows)
    print(text)


if __name__ == '__main__':
    main()
