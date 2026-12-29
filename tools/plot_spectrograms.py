"""Plot spectrograms of clean, jammed, and spoofed GNSS signals -> spectrograms.png"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

FS = 2_600_000
NPERSEG, NOVERLAP = 1024, 512
SEC = 0.5
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_iq(path, dtype):
    d = np.fromfile(path, dtype=dtype).reshape(-1, 2).astype(np.float64)
    return d[:, 0] + 1j * d[:, 1]


def spec(x):
    x = x[:int(FS * SEC)]
    step = NPERSEG - NOVERLAP
    wins = sliding_window_view(x, NPERSEG)[::step]
    S = np.fft.fftshift(np.fft.fft(wins * np.hanning(NPERSEG), axis=1), axes=1)
    S = 20 * np.log10(np.abs(S.T) + 1e-12)   # (freq, time)
    return S[::4, ::4]                        # downsample for display


files = [
    ('Clean signal', '/Users/apple/gps-sdr-sim/clean.bin', np.int16),
    ('Jammed signal (JSR +20 dB)', '/Users/apple/gps-sdr-sim/jammed.bin', np.float32),
    ('Spoofed signal', '/Users/apple/gps-sdr-sim/spoof.bin', np.int16),
]

freqs = np.fft.fftshift(np.fft.fftfreq(NPERSEG, d=1 / FS))[::4] / 1e3  # kHz
fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
im = None
for ax, (title, path, dtype) in zip(axes, files):
    x = read_iq(path, dtype)
    S = spec(x)
    im = ax.imshow(S, aspect='auto', origin='lower', cmap='viridis',
                   extent=[0, SEC, freqs[0], freqs[-1]])
    ax.set_ylabel('Frequency (kHz)')
    ax.set_title(title)
axes[-1].set_xlabel('Time (s)')
fig.colorbar(im, ax=axes, label='Power (dB)')
fig.suptitle('GNSS Signal Spectrograms')
fig.tight_layout()
out = os.path.join(ROOT, 'spectrograms.png')
fig.savefig(out, dpi=150)
print('Saved', out)
