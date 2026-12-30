"""Create an MP4 video visualizing the trained AEGIS model:
each panel shows a signal's spectrogram chunk + the model's prediction & confidence.
Run from Aegis root:  python tools/visualize_model.py
"""
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import read_iq, spectrogram, downsample, CHUNK_N, OUT_SIZE
from train_cnn import SmallCNN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIG = '/Users/apple/gps-sdr-sim'
NAMES = ['clean', 'spoofing', 'jamming']


def analyze(model, x, g_mean, g_std, device):
    S_list, inputs = [], []
    n = len(x) // CHUNK_N
    for k in range(n):
        S = downsample(spectrogram(x[k * CHUNK_N:(k + 1) * CHUNK_N]), OUT_SIZE).astype(np.float32)
        S_list.append(S)
        ch_power = (S - g_mean) / (g_std + 1e-6)
        ch_shape = (S - S.mean()) / (S.std() + 1e-6)
        inputs.append(np.stack([ch_power, ch_shape], axis=0))
    xb = torch.from_numpy(np.stack(inputs)).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(xb), dim=1)
        conf, pred = probs.max(dim=1)
    return S_list, pred.cpu().numpy(), conf.cpu().numpy()


def main():
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(os.path.join(ROOT, 'models', 'cnn_gnss.pt'), map_location=device, weights_only=False)
    g_mean, g_std = ckpt['global_mean'], ckpt['global_std']
    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    clean = read_iq(os.path.join(SIG, 'clean.bin'), np.int16).astype(np.complex64)
    spoof = read_iq(os.path.join(SIG, 'spoof.bin'), np.int16).astype(np.complex64)

    cases = [
        ('clean', clean),
        ('spoof -20dB', (clean + 10 ** (-20 / 20) * spoof).astype(np.complex64)),
        ('spoof 0dB', (clean + spoof).astype(np.complex64)),
        ('spoof +10dB', (clean + 10 ** (10 / 20) * spoof).astype(np.complex64)),
        ('jam noise', read_iq(os.path.join(SIG, 'jammed.bin'), np.float32).astype(np.complex64)),
        ('jam chirp', read_iq(os.path.join(SIG, 'jammed_chirp.bin'), np.float32).astype(np.complex64)),
    ]

    data = []
    for name, x in cases:
        S_list, preds, confs = analyze(model, x, g_mean, g_std, device)
        data.append((name, S_list, preds, confs))
        print(f'{name}: {len(S_list)} chunks analyzed', flush=True)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('AEGIS trained model — spectrogram + prediction over time', fontsize=14)
    panels = []
    for ax, (name, S_list, preds, confs) in zip(axes.flat, data):
        im = ax.imshow(S_list[0], origin='lower', cmap='viridis', vmin=40, vmax=90)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        txt = ax.text(0.03, 0.97, '', transform=ax.transAxes, color='white', fontsize=9,
                      va='top', bbox=dict(facecolor='black', alpha=0.5, pad=2))
        panels.append((im, txt))

    nframes = min(len(d[1]) for d in data)

    def update(k):
        for (im, txt), (name, S_list, preds, confs) in zip(panels, data):
            im.set_data(S_list[k])
            im.axes.set_title(f"{name} | {NAMES[preds[k]]} | conf {confs[k]:.2f}", fontsize=9)
        return [p[0] for p in panels]

    anim = FuncAnimation(fig, update, frames=nframes, interval=200, blit=False)
    out = os.path.join(ROOT, 'model_visualization.mp4')
    anim.save(out, writer=FFMpegWriter(fps=5, bitrate=1800))
    plt.close(fig)
    print('Saved', out)


if __name__ == '__main__':
    main()
