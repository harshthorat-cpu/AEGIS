"""Prepare training samples: chunk signals -> spectrograms (.npy) + labels.csv.

Usage: python prepare_dataset.py [clean|spoofing|jamming ...]
If no label given, processes all three.
Splits files into train/val/test (80/10/10) BY FILE (and by pair for spoofing) to avoid leakage.
"""
import numpy as np
import os, csv, random, sys
from concurrent.futures import ProcessPoolExecutor
from numpy.lib.stride_tricks import sliding_window_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(ROOT, 'Gnss-Monitoring', 'dataset')
FS = 2_600_000
CHUNK_N = int(FS * 0.5)          # 0.5-second chunks
NPERSEG, NOVERLAP = 1024, 512
OUT_SIZE = (128, 128)


def read_iq(path, dtype):
    d = np.fromfile(path, dtype=dtype).reshape(-1, 2).astype(np.float64)
    return d[:, 0] + 1j * d[:, 1]


def resample_iq(x, src_fs, dst_fs=FS, block_sec=0.05):
    """Band-limited FFT resampler for complex I/Q (e.g. TEXBAT 25 MSPS -> 2.6 MSPS).

    Crops (downsample) or zero-pads (upsample) the centered spectrum in short blocks,
    acting as an anti-aliasing brick-wall filter at +/- dst_fs/2 while preserving
    in-band signal amplitude and PSD.
    """
    src_fs = int(round(src_fs))
    dst_fs = int(round(dst_fs))
    if src_fs == dst_fs:
        return x
    n_in = max(1, int(round(src_fs * block_sec)))
    n_out = max(1, int(round(dst_fs * block_sec)))
    n_blocks = len(x) // n_in
    if n_blocks == 0:
        n_in = len(x)
        n_out = max(1, int(round(len(x) * dst_fs / src_fs)))
        n_blocks = 1

    scale = n_out / n_in
    chunks = []
    for b in range(n_blocks):
        seg = x[b * n_in:(b + 1) * n_in]
        X = np.fft.fftshift(np.fft.fft(seg))
        if n_out < n_in:
            start = (n_in - n_out) // 2
            Y = X[start:start + n_out]
        else:
            Y = np.zeros(n_out, dtype=np.complex128)
            start = (n_out - n_in) // 2
            Y[start:start + n_in] = X
        y = np.fft.ifft(np.fft.ifftshift(Y)) * scale
        chunks.append(y.astype(np.complex64))
    return np.concatenate(chunks)


def spectrogram(chunk):
    step = NPERSEG - NOVERLAP
    wins = sliding_window_view(chunk, NPERSEG)[::step]
    S = np.fft.fftshift(np.fft.fft(wins * np.hanning(NPERSEG), axis=1), axes=1)
    return 20 * np.log10(np.abs(S.T) + 1e-12)


def downsample(A, size):
    of, ot = size
    # Block-average frequency bins, then evenly average time frames into `ot` bins
    f_idx = np.linspace(0, A.shape[0], of + 1, dtype=int)
    A_f = np.stack([A[f_idx[i]:f_idx[i + 1]].mean(axis=0) for i in range(of)], axis=0)
    t_idx = np.linspace(0, A_f.shape[1], ot + 1, dtype=int)
    out = np.stack([A_f[:, t_idx[j]:t_idx[j + 1]].mean(axis=1) for j in range(ot)], axis=1)
    return out


def assign_splits(files, label, rng):
    """Stratified 80/10/10 split by file (grouped by pair prefix for spoofing)."""
    groups = {}
    for f in files:
        key = f.split('_')[0] if label == 'spoofing' else f
        groups.setdefault(key, []).append(f)
    keys = sorted(groups.keys())
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, round(n * 0.1)) if n >= 3 else 0
    n_val = max(1, round(n * 0.1)) if n >= 2 else 0
    test_keys = set(keys[:n_test])
    val_keys = set(keys[n_test:n_test + n_val])
    mapping = {}
    for k, grp_files in groups.items():
        split = 'test' if k in test_keys else ('val' if k in val_keys else 'train')
        for f in grp_files:
            mapping[f] = split
    return mapping


def process_file(args):
    path, label, dtype, split, out_root = args
    x = read_iq(path, dtype)
    n = len(x) // CHUNK_N
    base = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(os.path.join(out_root, split, label), exist_ok=True)
    rows = []
    for k in range(n):
        S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
        name = f"{base}__c{k:03d}.npy"
        rel = f"processed/{split}/{label}/{name}"
        np.save(os.path.join(out_root, split, label, name), S)
        rows.append((rel, label, split))
    return label, os.path.basename(path), split, rows


if __name__ == '__main__':
    out_root = os.path.join(ROOT, 'processed')
    labels_file = os.path.join(ROOT, 'labels.csv')
    rng = random.Random(42)
    todo = sys.argv[1:] or ['clean', 'spoofing', 'jamming']
    tasks = []
    for label in todo:
        dtype = np.int16 if label == 'clean' else np.float32
        folder = os.path.join(DATASET_DIR, label)
        bin_files = sorted(f for f in os.listdir(folder) if f.endswith('.bin'))
        splits = assign_splits(bin_files, label, rng)
        for f in bin_files:
            tasks.append((os.path.join(folder, f), label, dtype, splits[f], out_root))

    rows = []
    workers = min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for label, fname, split, file_rows in ex.map(process_file, tasks):
            rows += file_rows
            print(f"Processed [{split:5s}] {label}/{fname} ({len(file_rows)} chunks)", flush=True)

    # merge with existing labels.csv (avoid duplicates)
    existing = []
    if os.path.exists(labels_file):
        with open(labels_file) as fh:
            existing = list(csv.reader(fh))[1:]
    seen = {r[0] for r in existing}
    all_rows = existing + [r for r in rows if r[0] not in seen]
    with open(labels_file, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(('path', 'label', 'split'))
        w.writerows(all_rows)
    print(f"Done: {len(rows)} new samples, {len(all_rows)} total -> processed/ + labels.csv")
