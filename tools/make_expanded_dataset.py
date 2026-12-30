"""Generate expanded AEGIS dataset (10 s signals, 2026 ephemeris):
- base clean + spoof signals
- place spoofing blends (4 power offsets)
- TIME spoofing / meaconing (delayed clean signal at several delays)
- jamming: noise (6 JSR), chirp (2 JSR), cw/tone (2 JSR)
Run from Aegis root:  python tools/make_expanded_dataset.py
"""
import os
import subprocess
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from jamming import add_jamming

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPS = '/Users/apple/gps-sdr-sim/gps-sdr-sim'
EPH = '/Users/apple/gps-sdr-sim/auto3580_conv.26n'
FS = 2_600_000
DUR = '10'
TRUE_LOC = '13.0827,80.2707,10'
FAKE_LOC = '19.0760,72.8777,10'
OFFSETS = [-20, -10, 0, 10]
DELAYS_US = [1, 10, 100, 1000, 10000]   # 1 µs .. 10 ms
NOISE_JSRS = [-10, 0, 10, 20, 30, 40]
CHIRP_CW_JSRS = [0, 20]


def gen(loc, out):
    subprocess.run([GPS, '-e', EPH, '-l', loc, '-d', DUR, '-o', out],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def read_iq(path, dtype):
    d = np.fromfile(path, dtype=dtype).reshape(-1, 2).astype(np.float64)
    return d[:, 0] + 1j * d[:, 1]


def save_iq(x, path):
    out = np.column_stack([x.real, x.imag]).astype(np.float32)
    out.tofile(path)


def main():
    sig = os.path.join(ROOT, 'signals')
    os.makedirs(sig, exist_ok=True)
    for sub in ['clean', 'spoofing', 'jamming']:
        os.makedirs(os.path.join(ROOT, 'dataset', sub), exist_ok=True)

    clean_path = os.path.join(sig, 'clean.bin')
    spoof_path = os.path.join(sig, 'spoof.bin')
    gen(TRUE_LOC, clean_path)
    gen(FAKE_LOC, spoof_path)
    print('Base signals generated')

    clean = read_iq(clean_path, np.int16).astype(np.complex64)
    spoof = read_iq(spoof_path, np.int16).astype(np.complex64)

    # Place spoofing blends
    for off in OFFSETS:
        alpha = 10 ** (off / 20.0)
        save_iq(clean + alpha * spoof,
                os.path.join(ROOT, 'dataset', 'spoofing', f'place_off{off}.bin'))
    print('Place spoofing blends done')

    # Time spoofing / meaconing: delayed clean signal
    for dus in DELAYS_US:
        d = int(dus * 1e-6 * FS)
        if d <= 0:
            delayed = clean.copy()
        else:
            delayed = np.concatenate([np.zeros(d, dtype=clean.dtype), clean[:-d]])
        save_iq(delayed, os.path.join(ROOT, 'dataset', 'spoofing', f'timespoof_d{dus}us.bin'))
        print(f'Time spoofing delay {dus} us ({d} samples, ~{dus*300} m pseudorange error)')

    # Jamming: noise + chirp + cw
    for jsr in NOISE_JSRS:
        add_jamming(clean_path, os.path.join(ROOT, 'dataset', 'jamming', f'jammed_noise_jsr{jsr}.bin'), jsr, 'noise')
    for jsr in CHIRP_CW_JSRS:
        add_jamming(clean_path, os.path.join(ROOT, 'dataset', 'jamming', f'jammed_chirp_jsr{jsr}.bin'), jsr, 'chirp')
        add_jamming(clean_path, os.path.join(ROOT, 'dataset', 'jamming', f'jammed_cw_jsr{jsr}.bin'), jsr, 'cw')
    print('Jamming done')
    print('Expanded dataset complete')


if __name__ == '__main__':
    main()
