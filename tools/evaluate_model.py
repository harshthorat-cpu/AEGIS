"""Evaluate the trained AEGIS CNN on local GNSS signals.

Uses the exact preprocessing from tools/prepare_dataset.py and the model from
tools/train_cnn.py, with normalization stats stored in models/cnn_gnss.pt.

Evaluates: clean, spoofing (blended at 4 power offsets), jamming (3 types).
Run from Aegis root:  python tools/evaluate_model.py
"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import read_iq, spectrogram, downsample, FS, CHUNK_N, OUT_SIZE
from train_cnn import SmallCNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG = '/Users/apple/gps-sdr-sim'
NAMES = ['clean', 'spoofing', 'jamming']


def samples_from_signal(x):
    """Yield (2,128,128) model inputs for each 0.5 s chunk of complex signal x."""
    n = len(x) // CHUNK_N
    for k in range(n):
        S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
        yield S


def main():
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(os.path.join(ROOT, 'models', 'cnn_gnss.pt'), map_location=device, weights_only=False)
    g_mean, g_std = ckpt['global_mean'], ckpt['global_std']
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    print(f'Device: {device} | global_mean={g_mean:.2f} | global_std={g_std:.2f}')

    clean = read_iq(os.path.join(SIG, 'clean.bin'), np.int16).astype(np.complex64)
    spoof = read_iq(os.path.join(SIG, 'spoof.bin'), np.int16).astype(np.complex64)

    cases = [('clean', 'clean.bin', clean)]
    for off in [-20, -10, 0, 10]:
        alpha = 10 ** (off / 20.0)
        cases.append(('spoofing', f'spoof_off{off}.bin', (clean + alpha * spoof).astype(np.complex64)))
    cases.append(('jamming', 'jammed.bin (noise)', read_iq(os.path.join(SIG, 'jammed.bin'), np.float32).astype(np.complex64)))
    cases.append(('jamming', 'jammed_chirp.bin (chirp)', read_iq(os.path.join(SIG, 'jammed_chirp.bin'), np.float32).astype(np.complex64)))
    cases.append(('jamming', 'jammed_cw.bin (tone)', read_iq(os.path.join(SIG, 'jammed_cw.bin'), np.float32).astype(np.complex64)))

    all_true, all_pred = [], []
    print('\n=== Per-signal evaluation ===')
    for expected, name, x in cases:
        inputs = []
        for S in samples_from_signal(x):
            ch_power = (S - g_mean) / (g_std + 1e-6)
            ch_shape = (S - S.mean()) / (S.std() + 1e-6)
            inputs.append(torch.from_numpy(np.stack([ch_power, ch_shape], axis=0)))
        xb = torch.stack(inputs).to(device)
        with torch.no_grad():
            logits = model(xb)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
        pred = pred.cpu().numpy()
        conf = conf.cpu().numpy()
        exp_idx = NAMES.index(expected)
        acc = (pred == exp_idx).mean()
        print(f'[{expected:8s}] {name:28s}: {acc*100:5.1f}% correct ({len(pred)} chunks), avg confidence {conf.mean():.2f}')
        all_true += [exp_idx] * len(pred)
        all_pred += pred.tolist()

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(all_true, all_pred):
        cm[t, p] += 1
    acc = np.trace(cm) / cm.sum()
    print(f'\n=== Overall accuracy: {acc*100:.1f}% ({cm.sum()} samples) ===')
    print('Confusion matrix [clean, spoofing, jamming]:\n', cm)


if __name__ == '__main__':
    main()
