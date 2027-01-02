"""Download a TEXBAT scenario in 5 sequential time-window sets via HTTP byte-range
requests, resample 25 MSPS -> 2.6 MSPS, evaluate AEGIS models on each set, and
immediately delete each temporary raw slice so disk usage stays tiny (<200 MB).

Run from Aegis root:
  python3 tools/test_texbat_5sets.py --scenario ds2 --sec-per-set 1.5
"""
import argparse
import os
import ssl
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from prepare_dataset import FS, CHUNK_N, OUT_SIZE, resample_iq, spectrogram, downsample
from train_cnn import SmallCNN, NAMES
from train_v5_sim2real import SEGNSSNet, build_features_v5

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXBAT_BASE = 'https://rnl-data.ae.utexas.edu/datastore/texbat'
TEXBAT_FS = 25_000_000
PAIR_BYTES = 4  # int16 I + int16 Q
REF_CLEAN_DB = 67.12

# Approximate spoofing onset (seconds) in TEXBAT scenarios (UT Austin documentation)
SPOOF_ONSET = {
    'cleanStatic': None,
    'cleanDynamic': None,
    'ds1': 100.0,
    'ds2': 100.0,
    'ds3': 100.0,
    'ds4': 100.0,
    'ds5': 100.0,
    'ds6': 100.0,
    'ds7': 110.0,
    'ds8': 110.0,
}


def make_ssl_ctx():
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def get_remote_size(url):
    req = urllib.request.Request(url, method='HEAD')
    with urllib.request.urlopen(req, context=make_ssl_ctx(), timeout=20) as resp:
        return int(resp.headers['Content-Length'])


def download_range(url, start_byte, end_byte, out_path, retries=3):
    """Download inclusive byte range [start_byte, end_byte] to out_path."""
    ctx = make_ssl_ctx()
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={start_byte}-{end_byte}'})
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp, open(out_path, 'wb') as fh:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    fh.write(buf)
            expected = end_byte - start_byte + 1
            if os.path.getsize(out_path) == expected:
                return
        except Exception as exc:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def download_slice(url, start_sec, duration_sec, tmp_dir, workers=3):
    """Download [start_sec, start_sec + duration_sec] in parallel 0.5s chunks and return paths."""
    n_chunks = max(1, int(round(duration_sec / 0.5)))
    chunk_bytes = int(round(0.5 * TEXBAT_FS)) * PAIR_BYTES  # 50,000,000 bytes per 0.5s
    base_byte = int(round(start_sec * TEXBAT_FS)) * PAIR_BYTES

    jobs = []
    for k in range(n_chunks):
        s = base_byte + k * chunk_bytes
        e = s + chunk_bytes - 1
        out_p = os.path.join(tmp_dir, f'chunk_{k:02d}.bin')
        jobs.append((s, e, out_p))

    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        futs = [ex.submit(download_range, url, s, e, p) for s, e, p in jobs]
        for f in futs:
            f.result()
    return [p for _, _, p in jobs]


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt.get('arch', 'SmallCNN')
    if arch == 'SEGNSSNet':
        model = SEGNSSNet(in_channels=ckpt.get('in_channels', 3), num_classes=3).to(device)
    else:
        model = SmallCNN().to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, ckpt['global_mean'], ckpt['global_std'], arch


def predict_specs(model, g_mean, g_std, arch, specs, db_offset, device, attack_thr=None):
    inputs = []
    for S in specs:
        S_cal = S + db_offset
        if arch == 'SEGNSSNet':
            inputs.append(build_features_v5(S_cal, g_mean=g_mean, g_std=g_std))
        else:
            ch_power = (S_cal - g_mean) / (g_std + 1e-6)
            ch_shape = (S_cal - S_cal.mean()) / (S_cal.std() + 1e-6)
            inputs.append(np.stack([ch_power, ch_shape], axis=0))
    X = torch.from_numpy(np.stack(inputs).astype(np.float32)).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(X), dim=1).cpu().numpy()
    preds, confs = [], []
    for p_vec in probs:
        p_atk = float(p_vec[1] + p_vec[2])
        if attack_thr is None:
            pr = int(np.argmax(p_vec))
            cf = float(p_vec[pr])
        else:
            if p_atk >= attack_thr:
                pr = 1 if p_vec[1] >= p_vec[2] else 2
                cf = p_atk
            else:
                pr = 0
                cf = float(p_vec[0])
        preds.append(pr)
        confs.append(cf)
    return preds, confs


def main():
    p = argparse.ArgumentParser(description='5-set streaming download + test + delete for TEXBAT.')
    p.add_argument('--scenario', default='ds2', help='TEXBAT scenario name (e.g. ds2, ds3, ds4, cleanStatic)')
    p.add_argument('--sec-per-set', type=float, default=1.5, help='Seconds to download per set (multiple of 0.5s, default 1.5s = 150 MB)')
    p.add_argument('--workers', type=int, default=3, help='Parallel chunk downloads per set (default 3)')
    p.add_argument('--save-specs-dir', default=None, help='Optional dir to save tiny (64 KB) .npy spectrograms for instant re-testing/training')
    p.add_argument('--extra-model', default=None, help='Optional additional model checkpoint path (e.g. models/v5_sim2real/model.pt)')
    p.add_argument('--attack-thr', type=float, default=None, help='Optional attack probability threshold (e.g. 0.75)')
    args = p.parse_args()

    url = f'{TEXBAT_BASE}/{args.scenario}.bin'
    total_bytes = get_remote_size(url)
    total_sec = total_bytes / (TEXBAT_FS * PAIR_BYTES)
    onset = SPOOF_ONSET.get(args.scenario, 100.0)

    # 5 evenly spaced sets across the recording (Set 1 safely in pre-attack clean region)
    starts = [20.0, 110.0, 200.0, 290.0, 380.0]
    starts = [t for t in starts if t + args.sec_per_set <= total_sec]

    device = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    models_to_test = [
        ('v4_sim2real', *load_model(os.path.join(ROOT, 'models', 'v4_sim2real', 'model.pt'), device)),
    ]
    v5_path = os.path.join(ROOT, 'models', 'v5_sim2real', 'model.pt')
    if os.path.exists(v5_path):
        models_to_test.append(('v5_sim2real', *load_model(v5_path, device)))
    if args.extra_model and os.path.exists(args.extra_model):
        models_to_test.append((os.path.relpath(args.extra_model, ROOT), *load_model(args.extra_model, device)))

    print(f'=== TEXBAT 5-Set Streaming Evaluation: {args.scenario}.bin ===', flush=True)
    print(f'Total remote size: {total_bytes/1e9:.2f} GB ({total_sec:.1f} s) | device={device}', flush=True)
    print(f'Plan: {len(starts)} sets x {args.sec_per_set:.1f}s ({args.sec_per_set*100:.0f} MB raw each, deleted immediately after test)', flush=True)
    print(f'Expected attack onset: {"none (clean)" if onset is None else f"~t={onset:.0f}s"}\n', flush=True)

    db_offset = None
    all_results = []

    for idx, t0 in enumerate(starts, 1):
        phase = 'CLEAN' if (onset is None or t0 < onset) else 'SPOOF'
        t_dl = time.time()
        with tempfile.TemporaryDirectory(prefix=f'texbat_set{idx}_') as tmp_dir:
            chunk_paths = download_slice(url, t0, args.sec_per_set, tmp_dir, workers=args.workers)
            dl_sec = time.time() - t_dl

            specs = []
            for cp in chunk_paths:
                raw = np.fromfile(cp, dtype=np.int16).reshape(-1, 2).astype(np.float32)
                x = raw[:, 0] + 1j * raw[:, 1]
                del raw
                x_26 = resample_iq(x, src_fs=TEXBAT_FS, dst_fs=FS)
                S = downsample(spectrogram(x_26[:CHUNK_N]), OUT_SIZE).astype(np.float32)
                specs.append(S)
                os.remove(cp)  # delete immediately after processing

        if args.save_specs_dir:
            sdir = os.path.join(args.save_specs_dir, args.scenario)
            os.makedirs(sdir, exist_ok=True)
            for k, S in enumerate(specs):
                np.save(os.path.join(sdir, f'set{idx}_{phase.lower()}_t{int(t0):03d}_c{k:02d}.npy'), S)

        raw_mean = float(np.mean([s.mean() for s in specs]))
        raw_std = float(np.mean([s.std() for s in specs]))
        if db_offset is None:
            db_offset = REF_CLEAN_DB - raw_mean
            print(f'[Calibration from Set 1 CLEAN] raw_mean={raw_mean:.2f} dB -> db_offset={db_offset:+.2f} dB\n', flush=True)

        print(
            f'Set {idx}/5 [t={t0:5.1f}s..{t0+args.sec_per_set:5.1f}s | {phase:5s}] '
            f'dl={dl_sec:4.1f}s | raw_dB={raw_mean:5.2f} (std={raw_std:.2f}) | cal_dB={raw_mean+db_offset:5.2f}',
            flush=True,
        )
        per_model_preds = {}
        for mname, m, gm, gs, arch in models_to_test:
            preds, confs = predict_specs(m, gm, gs, arch, specs, db_offset, device, attack_thr=args.attack_thr)
            per_model_preds[mname] = preds
            print(f'   {mname:28s}: {[NAMES[p] for p in preds]} (avg conf {np.mean(confs):.2f})', flush=True)
        all_results.append((idx, t0, phase, raw_mean, per_model_preds))

    print('\n=== Summary ===', flush=True)
    for mname, _, _, _, _ in models_to_test:
        pre_preds = [p for _, _, ph, _, mp in all_results if ph == 'CLEAN' for p in mp[mname]]
        atk_preds = [p for _, _, ph, _, mp in all_results if ph == 'SPOOF' for p in mp[mname]]
        pre_acc = 100.0 * sum(p == 0 for p in pre_preds) / max(len(pre_preds), 1)
        atk_spoof = 100.0 * sum(p == 1 for p in atk_preds) / max(len(atk_preds), 1)
        atk_any = 100.0 * sum(p != 0 for p in atk_preds) / max(len(atk_preds), 1)
        print(f'{mname:28s} | Pre-attack clean: {pre_acc:5.1f}% ({len(pre_preds)} chunks) | '
              f'During-attack spoof: {atk_spoof:5.1f}% | any-attack: {atk_any:5.1f}% ({len(atk_preds)} chunks)', flush=True)


if __name__ == '__main__':
    main()
