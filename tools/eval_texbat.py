"""Stream, resample (e.g. TEXBAT 25 MSPS -> 2.6 MSPS), and evaluate AEGIS CNN on any I/Q file.

Examples:
  # Test a TEXBAT scenario (25 MSPS int16) with spoofing starting at t=100s:
  python3 tools/eval_texbat.py path/to/ds2.bin --fs 25000000 --spoof-start 100

  # Test just a 60-second slice starting at t=80s (uses <200 MB RAM even on 42 GB files):
  python3 tools/eval_texbat.py path/to/ds3.bin --fs 25000000 --start 80 --duration 60 --spoof-start 100

  # Test an RTL-SDR recording at 2.048 MSPS:
  python3 tools/eval_texbat.py capture.bin --fs 2048000 --dtype int16
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import FS, CHUNK_N, OUT_SIZE, resample_iq, spectrogram, downsample
from train_cnn import SmallCNN, NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_CLEAN_DB = 67.12  # Nominal clean spectrogram mean (dB) from gps-sdr-sim training set


def iter_iq_chunks(path, src_fs, dtype, chunk_sec=0.5, start_sec=0.0, duration_sec=None):
    """Stream complex I/Q chunks directly from disk without loading the whole file."""
    item_bytes = np.dtype(dtype).itemsize
    pair_bytes = 2 * item_bytes  # interleaved I, Q
    total_samples = os.path.getsize(path) // pair_bytes

    start_idx = int(round(start_sec * src_fs))
    end_idx = total_samples if duration_sec is None else min(total_samples, start_idx + int(round(duration_sec * src_fs)))
    chunk_samples = int(round(chunk_sec * src_fs))

    with open(path, 'rb') as fh:
        fh.seek(start_idx * pair_bytes)
        pos = start_idx
        while pos + chunk_samples <= end_idx:
            raw = np.fromfile(fh, dtype=dtype, count=chunk_samples * 2)
            if len(raw) < chunk_samples * 2:
                break
            iq = raw.reshape(-1, 2).astype(np.float32)
            x = iq[:, 0] + 1j * iq[:, 1]
            t_sec = pos / src_fs
            yield t_sec, x
            pos += chunk_samples


def extract_spectrograms(path, src_fs, dtype, start_sec=0.0, duration_sec=None):
    """Read, resample to 2.6 MSPS, and compute (128, 128) spectrograms."""
    times, specs = [], []
    for t_sec, x in iter_iq_chunks(path, src_fs, dtype, chunk_sec=0.5, start_sec=start_sec, duration_sec=duration_sec):
        x_26 = resample_iq(x, src_fs=src_fs, dst_fs=FS)
        if len(x_26) < CHUNK_N:
            continue
        S = downsample(spectrogram(x_26[:CHUNK_N]), OUT_SIZE).astype(np.float32)
        times.append(t_sec)
        specs.append(S)
    return times, specs


def main():
    p = argparse.ArgumentParser(description='Evaluate AEGIS CNN on TEXBAT or arbitrary sample-rate I/Q files.')
    p.add_argument('file', help='Path to interleaved I/Q .bin file (e.g. TEXBAT ds2.bin)')
    p.add_argument('--fs', type=float, default=25_000_000, help='Input sample rate in Hz (default: 25000000 for TEXBAT)')
    p.add_argument('--dtype', choices=['int16', 'float32'], default='int16', help='Sample dtype (default: int16)')
    p.add_argument('--model', default=os.path.join(ROOT, 'models', 'cnn_gnss_finetuned.pt'), help='Model checkpoint path')
    p.add_argument('--start', type=float, default=0.0, help='Start time in seconds (default: 0)')
    p.add_argument('--duration', type=float, default=None, help='Duration in seconds to evaluate (default: full file)')
    p.add_argument('--calib-sec', type=float, default=10.0, help='Opening clean seconds used to align dB floor (0 = disable)')
    p.add_argument('--clean-ref', default=None, help='Optional separate clean file (e.g. cleanStatic.bin) for dB calibration')
    p.add_argument('--spoof-start', type=float, default=None, help='Optional attack onset time (s) for pre/during accuracy')
    args = p.parse_args()

    dtype = np.int16 if args.dtype == 'int16' else np.float32
    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.model, map_location=device, weights_only=False)
    g_mean, g_std = ckpt['global_mean'], ckpt['global_std']

    model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    print(f'File: {args.file}')
    print(f'Input FS: {args.fs/1e6:.3f} MSPS -> Resampling to {FS/1e6:.3f} MSPS | dtype={args.dtype} | device={device}')
    print(f'Model: {args.model} (global_mean={g_mean:.2f}, global_std={g_std:.2f})')

    times, specs = extract_spectrograms(args.file, args.fs, dtype, start_sec=args.start, duration_sec=args.duration)
    if not specs:
        print('No complete 0.5 s chunks found in the specified range.')
        return

    # Optional baseline gain calibration (aligns real hardware front-end gain to training dB floor)
    db_offset = 0.0
    if args.clean_ref:
        _, ref_specs = extract_spectrograms(args.clean_ref, args.fs, dtype, start_sec=0.0, duration_sec=max(args.calib_sec, 5.0))
        if ref_specs:
            ref_mean = float(np.mean([s.mean() for s in ref_specs]))
            db_offset = REF_CLEAN_DB - ref_mean
            print(f'Baseline calibration from {args.clean_ref}: raw={ref_mean:.2f} dB -> shift {db_offset:+.2f} dB')
    elif args.calib_sec > 0:
        n_cal = max(1, int(args.calib_sec / 0.5))
        cal_mean = float(np.mean([s.mean() for s in specs[:n_cal]]))
        db_offset = REF_CLEAN_DB - cal_mean
        print(f'Baseline calibration from first {min(len(specs), n_cal)*0.5:.1f}s: raw={cal_mean:.2f} dB -> shift {db_offset:+.2f} dB')

    inputs = []
    for S in specs:
        S_cal = S + db_offset
        ch_power = (S_cal - g_mean) / (g_std + 1e-6)
        ch_shape = (S_cal - S_cal.mean()) / (S_cal.std() + 1e-6)
        inputs.append(np.stack([ch_power, ch_shape], axis=0))

    X = torch.from_numpy(np.stack(inputs).astype(np.float32))
    preds, confs = [], []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            probs = torch.softmax(model(X[i:i + 32].to(device)), dim=1)
            c, pr = probs.max(dim=1)
            preds.extend(pr.cpu().numpy().tolist())
            confs.extend(c.cpu().numpy().tolist())

    print(f'\nEvaluated {len(preds)} chunks ({times[0]:.1f}s .. {times[-1]+0.5:.1f}s):')
    for idx, name in enumerate(NAMES):
        cnt = sum(1 for pr in preds if pr == idx)
        print(f'  {name:9s}: {cnt:4d}/{len(preds)} ({100.0 * cnt / len(preds):5.1f}%)')

    if args.spoof_start is not None:
        pre = [pr for t, pr in zip(times, preds) if t < args.spoof_start]
        dur = [pr for t, pr in zip(times, preds) if t >= args.spoof_start]
        if pre:
            clean_ok = sum(1 for pr in pre if pr == 0)
            print(f'\nPre-attack  (t < {args.spoof_start:.1f}s, n={len(pre)}): clean={100*clean_ok/len(pre):.1f}%')
        if dur:
            spoof_ok = sum(1 for pr in dur if pr == 1)
            any_atk = sum(1 for pr in dur if pr != 0)
            print(f'During-atk  (t >= {args.spoof_start:.1f}s, n={len(dur)}): spoof={100*spoof_ok/len(dur):.1f}% | any-attack={100*any_atk/len(dur):.1f}%')


if __name__ == '__main__':
    main()
