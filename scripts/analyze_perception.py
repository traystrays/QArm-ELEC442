"""
Compare perception A and B on the same frames (plan Step 5), from data/perception_log.csv
written by target_logger during perception_test.launch.py.

    python scripts/analyze_perception.py data/perception_log.csv

Per method, over every recording (tag) that has ground truth:
    detection rate   frames with a valid 3D point / frames with a detection
    mean error       bias in x, y, z (mm), e.g. A measuring the near surface, not the centre
    spread           standard deviation over frames (mm): noise / precision
    |xy| and |z|     median and worst absolute error (mm)
"""
import argparse
import csv
from collections import defaultdict

import numpy as np


def load(path):
    rows = []
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            def g(k):
                try:
                    return float(r[k])
                except (TypeError, ValueError, KeyError):
                    return float('nan')
            rows.append({'tag': r['tag'], 'method': r['method'], 'valid': int(r['valid']),
                         'est': np.array([g('est_x'), g('est_y'), g('est_z')]),
                         'gt': np.array([g('gt_x'), g('gt_y'), g('gt_z')])})
    return rows


def analyse(rows):
    out = []
    by = defaultdict(list)
    for r in rows:
        by[r['method']].append(r)
    out.append(f'{"method":<7}{"valid":>12}  {"mean err x,y,z (mm)":>24}  {"std x,y,z (mm)":>20}'
               f'  {"|xy| med/max":>13}  {"|z| med/max":>12}')
    stats = {}
    for m in sorted(by):
        rs = by[m]
        n, nv = len(rs), sum(r['valid'] for r in rs)
        E, per_tag_std = [], []
        tags = defaultdict(list)
        for r in rs:
            if r['valid'] and np.all(np.isfinite(r['gt'])) and np.all(np.isfinite(r['est'])):
                e = 1000.0 * (r['est'] - r['gt'])
                E.append(e)
                tags[r['tag']].append(r['est'])
        for v in tags.values():
            if len(v) > 1:
                per_tag_std.append(1000.0 * np.std(np.array(v), axis=0))
        if not E:
            out.append(f'{m:<7}{nv:>5}/{n:<6}  no rows with ground truth (set gt:=[x,y,z])')
            continue
        E = np.array(E)
        mean = E.mean(axis=0)
        std = np.mean(per_tag_std, axis=0) if per_tag_std else np.full(3, np.nan)
        exy, ez = np.hypot(E[:, 0], E[:, 1]), np.abs(E[:, 2])
        stats[m] = {'mean': mean, 'std': std, 'xy_med': np.median(exy), 'z_med': np.median(ez),
                    'rate': nv / n}
        out.append(f'{m:<7}{nv:>5}/{n:<6}  {np.array2string(mean, precision=1):>24}  '
                   f'{np.array2string(std, precision=1):>20}  {np.median(exy):6.1f}/{exy.max():<6.1f}'
                   f'  {np.median(ez):5.1f}/{ez.max():<6.1f}')
    if 'A' in stats and 'B' in stats:
        a, b = stats['A'], stats['B']
        ta = np.hypot(a['xy_med'], a['z_med'])
        tb = np.hypot(b['xy_med'], b['z_med'])
        better = 'B' if tb < ta else 'A'
        out.append(f'\nMore accurate (median 3D error): {better} ({min(ta, tb):.1f} mm vs {max(ta, tb):.1f} mm)')
    return '\n'.join(out), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', nargs='?', default='data/perception_log.csv')
    a = ap.parse_args()
    text, _ = analyse(load(a.csv))
    print(text)


if __name__ == '__main__':
    main()
