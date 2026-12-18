"""Does discarding the 3,234 untimestamped recordings bias the traffic content?

The exclusion is forced by filenames, not by traffic, so it should be independent of what
the recordings contain. This script tests that directly: it reads the per-frame label array
of all 17,470 recordings -- which exists for every file regardless of filename format -- and
compares the traffic content of the retained and discarded groups.

Run with backend/.venv (numpy, pandas, scipy).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Same patterns the pipeline uses to decide which files can be placed on a time axis.
FMT_B = re.compile(r'^(?P<date>\d{4}-\d{2}-\d{2}) (?P<time>\d{2}-\d{2}-\d{2}) '
                   r'(?P<site>.+?)_line_x\d+-\d+_y\d+-\d+\.npy$')
FMT_A = re.compile(r'^(?P<seq>\d+)-(?P<sub>\d+)_line_x\d+-\d+_y\d+-\d+\.npy$')

CLASSES = ['Vehicles', 'Trucks', 'Pedestrians', 'Bicycles', 'Motorcycles', 'Scooters']
WEIGHT = {'Vehicles': 1.0, 'Trucks': 2.0, 'Motorcycles': 0.5, 'Scooters': 0.4}

rows = []
for path in sorted(Path('Labels').glob('*_labels.npy')):
    name = path.name.replace('_labels.npy', '.npy')
    group = 'retained' if FMT_B.match(name) else ('format A' if FMT_A.match(name) else 'device id')
    arr = np.load(path).astype(np.int64)
    assert arr.shape[1] == 6, (path, arr.shape)
    row = {'group': group, 'frames': arr.shape[0]}
    # sum = what 5-minute aggregation accumulates; mean = intensity, free of recording length.
    row.update({f'{c}_sum': v for c, v in zip(CLASSES, arr.sum(axis=0))})
    row.update({f'{c}_mean': v for c, v in zip(CLASSES, arr.mean(axis=0))})
    rows.append(row)

df = pd.DataFrame(rows)
for kind in ('sum', 'mean'):
    df[f'total_{kind}'] = df[[f'{c}_{kind}' for c in CLASSES]].sum(axis=1)
    df[f'density_{kind}'] = sum(df[f'{c}_{kind}'] * w for c, w in WEIGHT.items())
df['retained'] = df.group == 'retained'

print(f'recordings read      : {len(df):,}')
print(df.group.value_counts().to_string())
print(f'\nretained {df.retained.sum():,}  discarded {(~df.retained).sum():,} '
      f'({(~df.retained).mean() * 100:.1f}%)\n')

keep, drop = df[df.retained], df[~df.retained]
print(f'{"metric":22}{"retained":>12}{"discarded":>12}{"ratio":>9}{"Mann-Whitney p":>16}')
for col in ['frames', 'density_sum', 'total_sum', 'density_mean', 'total_mean'] + \
        [f'{c}_sum' for c in CLASSES]:
    a, b = keep[col].to_numpy(), drop[col].to_numpy()
    p = stats.mannwhitneyu(a, b, alternative='two-sided').pvalue
    ratio = b.mean() / a.mean() if a.mean() else float('nan')
    print(f'{col:22}{a.mean():12.3f}{b.mean():12.3f}{ratio:9.2f}{p:16.3g}')

print('\nshare of recordings containing each class (%)')
for col in CLASSES:
    print(f'  {col:14}{(keep[f"{col}_sum"] > 0).mean() * 100:8.1f}'
          f'{(drop[f"{col}_sum"] > 0).mean() * 100:9.1f}')

# The density tertiles are what the label definition depends on, so the practical question
# is whether the discarded group would have landed in different classes.
for kind in ('sum', 'mean'):
    cuts = keep[f'density_{kind}'].quantile([1 / 3, 2 / 3]).to_numpy()
    table = []
    for name, part in (('retained', keep), ('discarded', drop)):
        band = np.digitize(part[f'density_{kind}'], cuts)
        table.append([(band == i).sum() for i in range(3)])
        share = [f'{(band == i).mean() * 100:.1f}%' for i in range(3)]
        print(f'  [{kind}] {name:10} low {share[0]:>7}  medium {share[1]:>7}  high {share[2]:>7}')
    chi = stats.chi2_contingency(np.array(table))
    print(f'  [{kind}] chi-square p = {chi.pvalue:.3g}, '
          f'Cramer V = {np.sqrt(chi.statistic / len(df)):.3f}  cuts={cuts.round(2).tolist()}')

df.drop(columns='retained').to_csv('artifacts/exclusion_bias.csv', index=False)
print('\nditulis artifacts/exclusion_bias.csv')
