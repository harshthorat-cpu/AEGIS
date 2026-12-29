"""Prepare training samples: chunk signals -> spectrograms (.npy) + labels.csv.

Usage: python prepare_dataset.py [clean|spoofing|jamming ...]
If no label given, processes all three.
Splits files into train/val/test (80/10/10) BY FILE to avoid leakage.
"""
import numpy as np
import os, csv, random, sys
from numpy.lib.stride_tricks import sliding_window_view

FS = 2_600_000
CHUNK_N = int(FS * 0.5)          # 0.5-second chunks
NPERSEG, NOVERLAP = 1024, 512
OUT_SIZE = (128, 128)


def read_iq(path, dtype):
    d = np.fromfile(path, dtype=dtype).reshape(-1, 2).astype(np.float64)
    return d[:, 0] + 1j * d[:, 1]


def spectrogram(chunk):
    step = NPERSEG - NOVERLAP
    wins = sliding_window_view(chunk, NPERSEG)[::step]
    S = np.fft.fft(wins * np.hanning(NPERSEG), axis=1)[:, :NPERSEG // 2]
    return 20 * np.log10(np.abs(S.T) + 1e-12)


def downsample(A, size):
    of, ot = size
    A = A[::max(1, A.shape[0] // of), ::max(1, A.shape[1] // ot)]
    out = np.zeros(size)
    h, w = min(of, A.shape[0]), min(ot, A.shape[1])
    out[:h, :w] = A[:h, :w]
    return out


def process_file(path, label, dtype, out_root, rng):
    x = read_iq(path, dtype)
    n = len(x) // CHUNK_N
    r = rng.random()
    split = 'train' if r < 0.8 else ('val' if r < 0.9 else 'test')
    base = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(os.path.join(out_root, split, label), exist_ok=True)
    rows = []
    for k in range(n):
        S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
        name = f"{base}__c{k:03d}.npy"
        rel = f"{split}/{label}/{name}"
        np.save(os.path.join(out_root, rel), S)
        rows.append((rel, label, split))
    return rows


if __name__ == '__main__':
    out_root = 'processed'
    rng = random.Random(42)
    todo = sys.argv[1:] or ['clean', 'spoofing', 'jamming']
    rows = []
    for label in todo:
        dtype = np.int16 if label == 'clean' else np.float32
        folder = os.path.join('dataset', label)
        for f in sorted(os.listdir(folder)):
            if f.endswith('.bin'):
                rows += process_file(os.path.join(folder, f), label, dtype, out_root, rng)
                print(f"Processed {label}/{f}", flush=True)
    # merge with existing labels.csv (avoid duplicates)
    existing = []
    if os.path.exists('labels.csv'):
        with open('labels.csv') as fh:
            existing = list(csv.reader(fh))[1:]
    seen = {r[0] for r in existing}
    all_rows = existing + [r for r in rows if r[0] not in seen]
    with open('labels.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(('path', 'label', 'split'))
        w.writerows(all_rows)
    print(f"Done: {len(rows)} new samples, {len(all_rows)} total -> processed/ + labels.csv")
