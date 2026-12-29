"""Convert auto3580.26n into the exact fixed-column format readRinexNavAll()
in gpssim.c expects (verified against gpssim.c lines 850-1090)."""
import re
import math

float_re = re.compile(r'[+-]?(?:\d+\.\d*|\.\d+)e[+-]\d+', re.I)
epoch_re = re.compile(r'\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)')


def fort(v):
    """19-char field: Fortran D exponent, matching old brdc files."""
    if v == 0:
        return " 0.000000000000D+00"
    exp = math.floor(math.log10(abs(v))) + 1
    s = f"{v / (10 ** exp):.12f}"
    if not s.startswith('-'):
        s = ' ' + s
    return f"{s}D{exp:+03d}"


lines = open('auto3580.26n').read().splitlines()
he = next(i for i, l in enumerate(lines) if 'END OF HEADER' in l)
header = lines[:he + 1]

records, cur = [], None
for l in lines[he + 1:]:
    if not l.strip():
        continue
    if l[0] != ' ':
        if cur:
            records.append(cur)
        m = epoch_re.match(l)
        g = m.groups()
        cur = {'prn': int(g[0]), 'yy': int(g[1]) % 100, 'mo': int(g[2]), 'dy': int(g[3]),
               'hr': int(g[4]), 'mi': int(g[5]), 'sec': float(g[6]),
               'vals': [float(x) for x in float_re.findall(l[m.end():])], 'cont': []}
    else:
        cur['cont'].append([float(x) for x in float_re.findall(l)])
if cur:
    records.append(cur)

# Standard brdc files are ordered by epoch time, then PRN.
# The parser depends on this ordering (grouped-by-PRN files overflow its array).
records.sort(key=lambda r: (r['yy'], r['mo'], r['dy'], r['hr'], r['mi'], r['sec'], r['prn']))

# The parser's ephemeris array holds only 15 time-sets (EPHEM_ARRAY_SIZE).
# Keep only the first 4 epochs (plenty for generating short signal segments).
epoch_keys = []
for r in records:
    k = (r['yy'], r['mo'], r['dy'], r['hr'], r['mi'], r['sec'])
    if k not in epoch_keys:
        epoch_keys.append(k)
keep = set(epoch_keys[:4])
records = [r for r in records if (r['yy'], r['mo'], r['dy'], r['hr'], r['mi'], r['sec']) in keep]
print(f"Epochs in file: {len(epoch_keys)} -> keeping first {len(keep)}")

out = list(header)
for r in records:
    vals = r['vals'] + [v for c in r['cont'] for v in c]
    assert len(vals) == 31, f"PRN {r['prn']}: {len(vals)} values"
    # Line 1: PRN@0, year@3, mon@6, day@9, hr@12, min@15, sec@18, values@22/41/60
    line1 = (f"{r['prn']:2d} {r['yy']:2d} {r['mo']:2d} {r['dy']:2d} "
             f"{r['hr']:2d} {r['mi']:2d} {r['sec']:4.1f}")
    out.append(line1 + ''.join(fort(v) for v in vals[:3]))
    idx = 3
    for c in r['cont']:
        # Continuation lines: 3-space indent so first 19-char field lands at col 3
        out.append('   ' + ''.join(fort(v) for v in vals[idx:idx + 4]))
        idx += 4

with open('auto3580_conv.26n', 'w') as f:
    f.write('\n'.join(out) + '\n')

print(f"Converted {len(records)} records -> auto3580_conv.26n")
