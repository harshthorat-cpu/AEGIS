"""Blend clean + spoofed GPS signals at controlled power offsets.

Model: received = clean + alpha * spoof
alpha = 10^(offset_dB/20)  -> power ratio = 10^(offset_dB/10)

Usage:
  python blend_spoof.py <clean.bin> <spoof.bin> <out_dir> <offset_dB...>
Example:
  python blend_spoof.py signals/clean.bin signals/spoof.bin dataset/spoofing -20 -10 0 10
"""
import numpy as np
import sys
import os


def read_iq_int16(path):
    d = np.fromfile(path, dtype=np.int16).reshape(-1, 2).astype(np.float64)
    return d[:, 0] + 1j * d[:, 1]


def main(clean_path, spoof_path, out_dir, offsets):
    clean = read_iq_int16(clean_path)
    spoof = read_iq_int16(spoof_path)
    print(f"Loaded clean ({len(clean)} samples) and spoof ({len(spoof)} samples)")
    for off in offsets:
        alpha = 10 ** (off / 20.0)
        blended = clean + alpha * spoof
        out = np.column_stack([blended.real, blended.imag]).astype(np.float32)
        name = f"spoof_off{off}.bin"
        out.tofile(os.path.join(out_dir, name))
        print(f"Done: {name} | power offset = {off} dB | alpha = {alpha:.3f}")


if __name__ == '__main__':
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]])
