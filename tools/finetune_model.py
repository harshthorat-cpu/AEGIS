"""Fine-tune the trained AEGIS model on the expanded dataset (place + time spoofing,
noise + chirp + cw jamming) and evaluate before/after.

Run from Aegis root:  python tools/finetune_model.py
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import read_iq, spectrogram, downsample, CHUNK_N, OUT_SIZE
from train_cnn import SmallCNN, LABELS, NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_samples():
    """Build spectrogram samples from all files in dataset/. Returns lists."""
    specs = []   # (S, label, file_base)
    jobs = [('clean', np.int16), ('spoofing', np.float32), ('jamming', np.float32)]
    for label_name, dtype in jobs:
        folder = os.path.join(ROOT, 'dataset', label_name)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if not f.endswith('.bin'):
                continue
            path = os.path.join(folder, f)
            x = read_iq(path, dtype).astype(np.complex64)
            base = os.path.splitext(f)[0]
            n = len(x) // CHUNK_N
            for k in range(n):
                S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
                specs.append((S, LABELS[label_name], base, k))
            print(f'Loaded {label_name}/{f} -> {n} chunks', flush=True)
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
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(os.path.join(ROOT, 'models', 'cnn_gnss.pt'), map_location=device, weights_only=False)
    g_mean, g_std = ckpt['global_mean'], ckpt['global_std']
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'Device: {device} | loaded trained model', flush=True)

    specs = load_samples()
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

    acc_before, preds_before = evaluate(model, Xte, Yte, device)
    print(f'\n BEFORE fine-tune — test accuracy: {acc_before*100:.1f}%')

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
    print(f'\n AFTER fine-tune — test accuracy: {acc_after*100:.1f}%')

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(Yte, preds_after):
        cm[t, p] += 1
    print('Confusion matrix [clean, spoofing, jamming]:\n', cm)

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
