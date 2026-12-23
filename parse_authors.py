"""Parse logs of the authors' scripts (authors' scripts, unchanged) into per-pair mean/std.
Usage: python parse_authors.py <out_json> <log> [<log> ...]  (later logs override same pair+seed)"""
import sys, re, json
import numpy as np
ab = {'caltech': 'C', 'dslr': 'D', 'webcam': 'W', 'amazon': 'A'}
da, rt = {}, {}
mode = key = None; proj = None
import itertools
seed = None
for line in itertools.chain(*[open(f) for f in sys.argv[2:]]):
    m = re.match(r'== (DA|RT) (\w+) (\w+) (\d+)', line)
    if m:
        mode, key, seed = m.group(1), f'{ab[m.group(2)]}->{ab[m.group(3)]}', int(m.group(4)); continue
    if mode == 'DA':
        if 'Barycentric' in line: proj = 'F-InfoOT'
        elif 'Conditional' in line: proj = 'F-InfoOT*'
        elif 'Accuracy' in line:
            da.setdefault(key, {}).setdefault(proj, {})[seed] = 100 * float(line.split(':')[1])
    elif mode == 'RT' and line.startswith('P@'):
        k, v = line.split(':'); v = float(v); v = v * 100 if v <= 1 else v
        rt.setdefault(key, {}).setdefault(k, {})[seed] = v
da = {k: {p: list(v.values()) for p, v in d.items()} for k, d in da.items()}
rt = {k: {p: list(v.values()) for p, v in d.items()} for k, d in rt.items()}
out = {'DA': {k: {p: [float(np.mean(v)), float(np.std(v)), len(v)] for p, v in d.items()} for k, d in da.items()},
       'RT': {k: {p: [float(np.mean(v)), len(v)] for p, v in d.items()} for k, d in rt.items()}}
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for k, d in out['DA'].items():
    print(k, {p: f'{m:.1f}±{s:.1f} (n={n})' for p, (m, s, n) in d.items()}, {p: round(v[0], 1) for p, v in out['RT'].get(k, {}).items()})
