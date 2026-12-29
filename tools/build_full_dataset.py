"""Build the full Aegis dataset:
- clean signals at 10 locations (10 s each, int16)
- spoofing: 10 true/fake location pairs x 4 power offsets (float32)
- jamming: 6 JSR levels x 6 noise repeats (float32)
Idempotent: overwrites existing files with same names.
Run from the Aegis root folder:  python tools/build_full_dataset.py
"""
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from blend_spoof import read_iq_int16
from jamming import add_jamming

GPS = '/Users/apple/gps-sdr-sim/gps-sdr-sim'
EPH = '/Users/apple/gps-sdr-sim/auto3580_conv.26n'
DUR = '10'

TRUE_LOCS = [
    '13.0827,80.2707,10', '19.0760,72.8777,10', '28.6139,77.2090,10',
    '12.9716,77.5946,10', '22.5726,88.3639,10', '17.3850,78.4867,10',
    '18.5204,73.8567,10', '23.0225,72.5714,10', '26.9124,75.7873,10',
    '26.8467,80.9462,10',
]
FAKE_LOCS = [
    '51.5074,-0.1278,10', '40.7128,-74.0060,10', '35.6762,139.6503,10',
    '48.8566,2.3522,10', '-33.8688,151.2093,10', '25.2048,55.2708,10',
    '1.3521,103.8198,10', '30.0444,31.2357,10', '55.7558,37.6173,10',
    '39.9042,116.4074,10',
]
OFFSETS = [-20, -10, 0, 10]
JSRS = [-10, 0, 10, 20, 30, 40]
REPS = 6


def gen(loc, out):
    subprocess.run([GPS, '-e', EPH, '-l', loc, '-d', DUR, '-o', out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


os.makedirs('dataset/clean', exist_ok=True)
os.makedirs('dataset/spoofing', exist_ok=True)
os.makedirs('dataset/jamming', exist_ok=True)
os.makedirs('signals', exist_ok=True)

print('=== Clean signals ===')
for i, loc in enumerate(TRUE_LOCS):
    out = f'dataset/clean/clean_loc{i:02d}.bin'
    gen(loc, out)
    print(f'  clean_loc{i:02d}.bin <- {loc}')

print('=== Spoofing pairs ===')
for i, (t, f) in enumerate(zip(TRUE_LOCS, FAKE_LOCS)):
    clean = read_iq_int16(f'dataset/clean/clean_loc{i:02d}.bin')
    tmp = f'signals/tmp_fake_{i:02d}.bin'
    gen(f, tmp)
    spoof = read_iq_int16(tmp)
    os.remove(tmp)
    for off in OFFSETS:
        alpha = 10 ** (off / 20.0)
        blended = clean + alpha * spoof
        out = np.column_stack([blended.real, blended.imag]).astype(np.float32)
        out.tofile(f'dataset/spoofing/pair{i:02d}_off{off}.bin')
    print(f'  pair{i:02d}: true={t} fake={f} offsets={OFFSETS}')

print('=== Jamming repeats ===')
base = 'dataset/clean/clean_loc00.bin'
for jsr in JSRS:
    for rep in range(1, REPS + 1):
        add_jamming(base, f'dataset/jamming/jammed_jsr{jsr}_r{rep}.bin', jsr, 'noise')

print('=== Full dataset build complete ===')
