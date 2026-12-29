"""Train a small CNN to classify GNSS signals: clean / spoofing / jamming.

Works on Mac (CPU/MPS) and NVIDIA GPU PCs (CUDA).
Run from anywhere:  python tools/train_cnn.py
Requires: processed/ samples + labels.csv (run tools/prepare_dataset.py first).
"""
import os
import csv
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Aegis
LABELS = {'clean': 0, 'spoofing': 1, 'jamming': 2}
NAMES = ['clean', 'spoofing', 'jamming']
BATCH_SIZE = 32
EPOCHS = 25


def resolve_path(path):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        full = os.path.join(ROOT, 'processed', path)
    return full


def compute_global_stats(rows):
    """Compute global mean/std over training spectrograms to preserve absolute dB power."""
    means, sq_means = [], []
    for path, _, _ in rows:
        x = np.load(resolve_path(path)).astype(np.float64)
        means.append(x.mean())
        sq_means.append((x * x).mean())
    g_mean = float(np.mean(means))
    g_var = max(float(np.mean(sq_means)) - g_mean * g_mean, 1e-6)
    return g_mean, float(np.sqrt(g_var))


class GNSSDataset(Dataset):
    def __init__(self, rows, global_mean, global_std):
        self.rows = rows
        self.global_mean = global_mean
        self.global_std = global_std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label, _ = self.rows[idx]
        x = np.load(resolve_path(path)).astype(np.float32)
        # Channel 0: global-normalized dB (preserves absolute power / JSR / spoof offset cues)
        ch_power = (x - self.global_mean) / (self.global_std + 1e-6)
        # Channel 1: per-sample z-scored spectrogram (preserves relative spectral shape)
        ch_shape = (x - x.mean()) / (x.std() + 1e-6)
        x = torch.from_numpy(np.stack([ch_power, ch_shape], axis=0))  # (2, 128, 128)
        y = torch.tensor(LABELS[label], dtype=torch.long)
        return x, y


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def compute_metrics(preds, truths):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(truths, preds):
        cm[t, p] += 1
    acc = np.trace(cm) / max(cm.sum(), 1)
    f1s = []
    per_class = []
    for i, name in enumerate(NAMES):
        tp = cm[i, i]
        prec = tp / max(cm[:, i].sum(), 1)
        rec = tp / max(cm[i, :].sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(f1)
        per_class.append((name, prec, rec, f1, int(cm[i, :].sum())))
    return float(acc), float(np.mean(f1s)), cm, per_class


def evaluate(model, loader, device):
    model.eval()
    preds, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            p = model(x).argmax(1)
            preds += p.cpu().numpy().tolist()
            truths += y.cpu().numpy().tolist()
    acc, macro_f1, cm, per_class = compute_metrics(preds, truths)
    return acc, macro_f1, cm, per_class, preds, truths


def main():
    labels_file = os.path.join(ROOT, 'labels.csv')
    if not os.path.exists(labels_file):
        print('labels.csv not found. Run: python tools/prepare_dataset.py first')
        return
    with open(labels_file) as fh:
        rows = [r for r in csv.reader(fh)][1:]
    if not rows:
        print('labels.csv is empty. Run: python tools/prepare_dataset.py first')
        return

    train_rows = [r for r in rows if r[2] == 'train']
    val_rows = [r for r in rows if r[2] == 'val']
    test_rows = [r for r in rows if r[2] == 'test']
    print(f'Data: {len(train_rows)} train / {len(val_rows)} val / {len(test_rows)} test')

    device = ('mps' if torch.backends.mps.is_available()
              else 'cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    torch.manual_seed(42)
    np.random.seed(42)

    g_mean, g_std = compute_global_stats(train_rows)
    print(f'Train global dB stats: mean={g_mean:.2f}, std={g_std:.2f}')

    train_loader = DataLoader(GNSSDataset(train_rows, g_mean, g_std), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(GNSSDataset(val_rows, g_mean, g_std), batch_size=BATCH_SIZE)
    test_loader = DataLoader(GNSSDataset(test_rows, g_mean, g_std), batch_size=BATCH_SIZE)

    # Inverse-frequency class weights to handle class imbalance
    counts = np.bincount([LABELS[r[1]] for r in train_rows], minlength=len(LABELS)).astype(np.float32)
    weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1.0))
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)

    model = SmallCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    best_f1 = -1.0
    best_epoch = 0
    ckpt_path = os.path.join(ROOT, 'models', 'cnn_gnss.pt')
    os.makedirs(os.path.join(ROOT, 'models'), exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.size(0)
        sched.step()
        train_loss = total_loss / max(len(train_rows), 1)
        val_acc, val_f1, _, _, _, _ = evaluate(model, val_loader, device)
        print(f'Epoch {epoch:02d}/{EPOCHS}  loss={train_loss:.4f}  val_acc={val_acc:.3f}  val_macro_f1={val_f1:.3f}')
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save({
                'model_state_dict': model.state_dict(),
                'global_mean': g_mean,
                'global_std': g_std,
                'labels': LABELS,
            }, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    test_acc, test_f1, cm, per_class, preds, truths = evaluate(model, test_loader, device)
    print(f'\nBest val macro-F1: {best_f1:.3f} (epoch {best_epoch})')
    print(f'Test accuracy: {test_acc:.3f}  |  Test macro-F1: {test_f1:.3f}')
    print('Confusion matrix [clean, spoofing, jamming]:\n', cm)
    for name, prec, rec, f1, sup in per_class:
        print(f'  {name:9s}  prec={prec:.3f}  rec={rec:.3f}  f1={f1:.3f}  support={sup}')

    # Per-condition breakdown on test set
    groups = defaultdict(list)
    for (path, label, _), p, t in zip(test_rows, preds, truths):
        base = os.path.basename(path).split('__')[0]
        groups[(label, base)].append(int(p == t))
    print('\nTest accuracy by file:')
    for (label, base), hits in sorted(groups.items()):
        print(f'  [{label:8s}] {base:20s}: {sum(hits):2d}/{len(hits):2d} ({100*np.mean(hits):5.1f}%)')
    print(f'\nBest model saved to {ckpt_path}')


if __name__ == '__main__':
    main()
