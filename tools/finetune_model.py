"""Fine-tune the trained AEGIS model on the expanded dataset (place + time spoofing,
noise + chirp + cw jamming) and evaluate before/after.

Run from Aegis root:  python tools/finetune_model.py
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import DATASET_DIR, read_iq, spectrogram, downsample, CHUNK_N, OUT_SIZE
from train_cnn import SmallCNN, LABELS, NAMES, compute_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_one(args):
    label_name, dtype, path = args
    d = np.fromfile(path, dtype=dtype).reshape(-1, 2).astype(np.float32)
    x = d[:, 0] + 1j * d[:, 1]
    del d
    base = os.path.splitext(os.path.basename(path))[0]
    n = len(x) // CHUNK_N
    out = []
    for k in range(n):
        S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
        out.append((S, LABELS[label_name], base, k))
    return label_name, os.path.basename(path), out


def load_samples():
    """Build spectrogram samples from all files in DATASET_DIR (fallback: dataset/)."""
    data_root = DATASET_DIR if os.path.isdir(DATASET_DIR) else os.path.join(ROOT, 'dataset')
    tasks = []
    jobs = [('clean', np.int16), ('spoofing', np.float32), ('jamming', np.float32)]
    for label_name, dtype in jobs:
        folder = os.path.join(data_root, label_name)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.endswith('.bin'):
                tasks.append((label_name, dtype, os.path.join(folder, f)))

    specs = []
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for label_name, fname, file_specs in ex.map(_load_one, tasks):
            specs.extend(file_specs)
            print(f'Loaded {label_name}/{fname} -> {len(file_specs)} chunks', flush=True)
    return specs


def make_input(S, g_mean, g_std):
    ch_power = (S - g_mean) / (g_std + 1e-6)
    ch_shape = (S - S.mean()) / (S.std() + 1e-6)
    return np.stack([ch_power, ch_shape], axis=0).astype(np.float32)


def evaluate(model, X, Y, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            xb = torch.from_numpy(X[i:i + 32]).to(device)
            preds += model(xb).argmax(1).cpu().numpy().tolist()
    preds = np.array(preds)
    acc = (preds == Y).mean()
    return acc, preds


def main():
    specs = load_samples()

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(os.path.join(ROOT, 'models', 'cnn_gnss.pt'), map_location=device, weights_only=False)
    g_mean, g_std = ckpt['global_mean'], ckpt['global_std']
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'Device: {device} | loaded trained model', flush=True)
    # chunk-level split: first 80% train, last 20% test (per file)
    train_X, train_Y, test_X, test_Y, test_bases = [], [], [], [], []
    per_file = {}
    for S, label, base, k in specs:
        per_file.setdefault((label, base), []).append((S, k))
    for (label, base), items in per_file.items():
        items.sort(key=lambda t: t[1])
        n = len(items)
        cut = max(1, int(n * 0.8))
        for S, k in items[:cut]:
            train_X.append(make_input(S, g_mean, g_std)); train_Y.append(label)
        for S, k in items[cut:]:
            test_X.append(make_input(S, g_mean, g_std)); test_Y.append(label); test_bases.append(base)
    Xtr = np.stack(train_X); Ytr = np.array(train_Y)
    Xte = np.stack(test_X); Yte = np.array(test_Y)
    print(f'Train: {len(Xtr)} | Test: {len(Xte)}', flush=True)

    torch.manual_seed(42)
    np.random.seed(42)

    acc_before, preds_before = evaluate(model, Xte, Yte, device)
    _, f1_before, _, _ = compute_metrics(preds_before.tolist(), Yte.tolist())
    print(f'\n BEFORE fine-tune — test accuracy: {acc_before*100:.1f}% | macro-F1: {f1_before:.3f}')

    # class weights
    counts = np.bincount(Ytr, minlength=3).astype(np.float32)
    weights = counts.sum() / (3 * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ytr))
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    for epoch in range(1, 6):
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * yb.size(0)
        print(f'Fine-tune epoch {epoch}/5  loss={total/len(Xtr):.4f}', flush=True)

    acc_after, preds_after = evaluate(model, Xte, Yte, device)
    _, f1_after, cm, per_class = compute_metrics(preds_after.tolist(), Yte.tolist())
    print(f'\n AFTER fine-tune — test accuracy: {acc_after*100:.1f}% | macro-F1: {f1_after:.3f}')
    print('Confusion matrix [clean, spoofing, jamming]:\n', cm)
    for name, prec, rec, f1, sup in per_class:
        print(f'  {name:9s}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  support={sup}')

    print('\nPer-file test accuracy (before -> after):')
    bases = sorted(set(test_bases))
    for b in bases:
        idx = [i for i, bb in enumerate(test_bases) if bb == b]
        y = Yte[idx]
        before = (preds_before[idx] == y).mean()
        after = (preds_after[idx] == y).mean()
        print(f'  {b:28s}: {before*100:5.1f}% -> {after*100:5.1f}%')

    out = os.path.join(ROOT, 'models', 'cnn_gnss_finetuned.pt')
    torch.save({'model_state_dict': model.state_dict(), 'global_mean': g_mean,
                'global_std': g_std, 'labels': LABELS}, out)
    print('\nFine-tuned model saved to', out)


if __name__ == '__main__':
    main()
