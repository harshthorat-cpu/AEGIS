"""Train a small CNN to classify GNSS signals: clean / spoofing / jamming.

Works on Mac (CPU/MPS) and NVIDIA GPU PCs (CUDA).
Run from anywhere:  python tools/train_cnn.py
Requires: processed/ samples + labels.csv (run tools/prepare_dataset.py first).
"""
import os
import csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Aegis
LABELS = {'clean': 0, 'spoofing': 1, 'jamming': 2}
BATCH_SIZE = 32
EPOCHS = 15


class GNSSDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label, _ = self.rows[idx]
        x = np.load(os.path.join(ROOT, path)).astype(np.float32)
        x = (x - x.mean()) / (x.std() + 1e-6)      # normalize
        x = torch.from_numpy(x).unsqueeze(0)        # (1, 128, 128)
        y = torch.tensor(LABELS[label], dtype=torch.long)
        return x, y


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 32 * 32, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 3),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    preds, truths = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            p = model(x).argmax(1)
            correct += (p == y).sum().item()
            total += y.size(0)
            preds += p.cpu().numpy().tolist()
            truths += y.cpu().numpy().tolist()
    return correct / max(total, 1), preds, truths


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

    train_loader = DataLoader(GNSSDataset(train_rows), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(GNSSDataset(val_rows), batch_size=BATCH_SIZE)
    test_loader = DataLoader(GNSSDataset(test_rows), batch_size=BATCH_SIZE)

    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_val = 0.0
    os.makedirs(os.path.join(ROOT, 'models'), exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
        val_acc, _, _ = evaluate(model, val_loader, device)
        print(f'Epoch {epoch:02d}/{EPOCHS}  val_acc={val_acc:.3f}')
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), os.path.join(ROOT, 'models', 'cnn_gnss.pt'))

    test_acc, preds, truths = evaluate(model, test_loader, device)
    print(f'\nTest accuracy: {test_acc:.3f}')
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(truths, preds):
        cm[t, p] += 1
    print('Confusion matrix [clean, spoofing, jamming]:\n', cm)
    print('Best model saved to models/cnn_gnss.pt')


if __name__ == '__main__':
    main()
