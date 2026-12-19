"""Set aside the results of the settings whose warm start changes (review round 2).

For every results file with rows of an affected (dataset, noiseView) setting, the original is
moved to results_rev1/superseded_magnitude_warmstart/ (labels in labels/, traces in trace/) and a
copy without those rows is written back, so the reruns can take their place.
Usage: python3 archive_superseded.py <results_rev1> [--apply]   (dry run without --apply)"""
import re, shutil, sys
from pathlib import Path

AFFECTED = {'0': {'NGs', 'ORL'}, '1': {'3sources', 'COIL20', 'NGs', 'NUS', 'ORL', 'Yale'}}
SKIP = ('aloi100', 'sens_lambda_dense_partial', 'timing_dense_partial')
R = Path(sys.argv[1]); APPLY = '--apply' in sys.argv
ARCH = R / 'superseded_magnitude_warmstart'
HEADER = 'dataset,method,rule,lambda,seed,noiseView,'

def affected(fields):
    return fields[0] in AFFECTED.get(fields[5], set())

def wanted(name):
    stem = name.split('_', 1)[1]            # after runs_ / labels_
    if stem.startswith(SKIP):
        return False
    if stem.startswith('base_') and not stem.startswith('base_AWP'):
        return False                          # baselines other than AWP do not use the warm start
    return True

total = 0
for kind in ('runs', 'labels'):
    for f in sorted(R.glob(f'{kind}_*.csv')):
        if not wanted(f.name):
            continue
        lines = f.read_text().splitlines()
        head = lines[0] if lines and lines[0].startswith('dataset,') else None
        if kind == 'runs':
            assert head is not None and head.startswith(HEADER), f'unexpected header in {f.name}'
        body = lines[1:] if head else lines
        drop = [l for l in body if l and affected(l.split(','))]
        if not drop:
            continue
        keep = [l for l in body if l and not affected(l.split(','))]
        total += len(drop)
        print(f'{f.name:48s} rows {len(body):5d}  set aside {len(drop):5d}  kept {len(keep):5d}')
        if APPLY:
            dest = ARCH if kind == 'runs' else ARCH / 'labels'
            dest.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), str(dest / f.name))
            if keep:
                f.write_text('\n'.join(([head] if head else []) + keep) + '\n')

pat = re.compile(r'_(3sources|BRCA|CESC|COIL20|NGs|NUS|ORL|Scene|Yale)_[A-Za-z0-9]+_lam[^_]+_noise([01])\.mat$')
tr = [t for t in sorted((R / 'trace').glob('*.mat')) if (m := pat.search(t.name)) and m.group(1) in AFFECTED[m.group(2)]]
print(f'traces of affected settings: {len(tr)}')
if APPLY and tr:
    (ARCH / 'trace').mkdir(parents=True, exist_ok=True)
    for t in tr:
        shutil.move(str(t), str(ARCH / 'trace' / t.name))
print(f'rows set aside: {total}', '(applied)' if APPLY else '(dry run)')
