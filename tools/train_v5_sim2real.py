"""AEGIS v5_sim2real (Option B — Zero Reprocessing, Uses Existing processed_v4/ from Hugging Face).

Improves on v4_sim2real WITHOUT reprocessing the 26 GB raw dataset by upgrading:
  1) 3-Channel Spectrogram Input (computed on-the-fly from existing 128x128 .npy files,
     so it works identically on processed_v4/ AND cached texbat_specs/):
       - Ch 0: Global-normalized dB power  (preserves absolute power / JSR / spoof jump)
       - Ch 1: Per-sample z-score          (preserves overall spectral shape)
       - Ch 2: Local frequency-spike residual (S - 9-bin freq-average; exposes narrowband
               CW spikes and coherent spoofing ripples while canceling RF bandpass tilt)
  2) Realistic RF Front-End Domain Randomization:
       - Wide thermal noise (N0 = 63..78.5 dB) + physical STFT speckle
       - Parabolic bandpass roll-off + linear tilt (matches real rooftop SDR front-ends)
       - Wider AGC calibration jitter (±0.45 dB) so real clean GPS stays confidently clean
  3) Lightweight SE-CNN with Dual Avg+Max Pooling (SEGNSSNet, ~1.2 MB):
       - Squeeze-and-Excitation (SE) channel attention
       - Concatenated AdaptiveAvgPool + AdaptiveMaxPool so narrowband CW peaks are preserved
       - Label smoothing (0.05) + CosineAnnealingLR for better calibrated probabilities

Keeps v1 (cnn_gnss.pt), v2 (cnn_gnss_finetuned.pt), v3 (v3_sim2real), and v4 (v4_sim2real)
completely untouched. Saves outputs to models/v5_sim2real/.

Run from AEGIS root:
  python3 tools/train_v5_sim2real.py
  python3 tools/train_v5_sim2real.py --download   # auto-downloads processed_v4/ from Hugging Face if missing
"""
import argparse
import csv
import glob
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(__file__))
from train_cnn import LABELS, NAMES, compute_metrics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_V4 = os.path.join(ROOT, 'processed_v4')
OUT_DIR = os.path.join(ROOT, 'models', 'v5_sim2real')
HF_REPO = 'harshthorat/Gnss-Monitoring'

REF_CLEAN_DB = 67.12
GLOBAL_MEAN = 76.73
GLOBAL_STD = 13.18
BATCH_SIZE = 32
EPOCHS = 45


# ---------------------------------------------------------------------------
# 1. Feature Engineering (3 channels directly from 128x128 dB spectrogram)
# ---------------------------------------------------------------------------
def freq_spike_residual(S: np.ndarray, kernel: int = 9) -> np.ndarray:
    """High-pass filter along the frequency axis (axis=0) to expose narrowband CW spikes
    and coherent spectral ripples while canceling smooth RF bandpass roll-off."""
    pad = kernel // 2
    padded = np.pad(S, ((pad, pad), (0, 0)), mode='edge')
    csum = np.cumsum(padded, axis=0, dtype=np.float64)
    csum = np.vstack([np.zeros((1, S.shape[1]), dtype=np.float64), csum])
    local_mean = ((csum[kernel:] - csum[:-kernel]) / kernel).astype(np.float32)
    return (S - local_mean) / 2.0


def build_features_v5(S: np.ndarray, g_mean: float = GLOBAL_MEAN, g_std: float = GLOBAL_STD) -> np.ndarray:
    """Convert a (128, 128) dB spectrogram into a (3, 128, 128) float32 tensor."""
    ch_power = (S - g_mean) / (g_std + 1e-6)
    ch_shape = (S - S.mean()) / (S.std() + 1e-6)
    ch_spike = freq_spike_residual(S, kernel=9)
    return np.stack([ch_power, ch_shape, ch_spike], axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. Sim-to-Real Domain Randomization (Thermal Noise + RF Front-End + Jitter)
# ---------------------------------------------------------------------------
def add_sim2real_augment(
    S_db: np.ndarray,
    label_idx: int,
    clean_ref_lin: np.ndarray,
    rng: np.random.Generator,
    n0_db=None,
    jitter_db: float = 0.45,
    apply_rf_tilt: bool = True,
) -> np.ndarray:
    """Simulate real-world rooftop receiver thermal noise, STFT speckle, AGC jitter,
    and gentle RF bandpass roll-off/tilt."""
    if n0_db is None:
        if label_idx == 2:  # jamming: keep noise floor below jammer power
            n0_db = float(rng.uniform(62.0, 73.0))
        else:
            n0_db = float(rng.uniform(63.0, 78.5))
    n0_lin = 10.0 ** (n0_db / 10.0)
    k_shape = float(rng.uniform(80.0, 250.0))
    speckle = rng.gamma(shape=k_shape, scale=1.0 / k_shape, size=S_db.shape).astype(np.float32)
    p_sig = np.power(10.0, S_db / 10.0, dtype=np.float64)
    s_noisy = (10.0 * np.log10(p_sig + n0_lin * speckle + 1e-12)).astype(np.float32)

    clean_floor = float(np.mean(10.0 * np.log10(clean_ref_lin + n0_lin + 1e-12)))
    agc_shift = REF_CLEAN_DB - clean_floor
    if jitter_db > 0:
        agc_shift += float(rng.uniform(-jitter_db, jitter_db))
    s_out = s_noisy + agc_shift

    # Gentle RF front-end bandpass roll-off & linear tilt (preserves mean dB power)
    if apply_rf_tilt and rng.random() < 0.70:
        f_axis = np.linspace(-1.0, 1.0, S_db.shape[0], dtype=np.float32)
        rolloff = float(rng.uniform(0.0, 1.8)) * (f_axis ** 2)
        tilt = float(rng.uniform(-0.6, 0.6)) * f_axis
        curve = -rolloff + tilt
        curve -= curve.mean()
        s_out = s_out + curve[:, None]

    return s_out.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Lightweight SE-CNN with Dual Avg + Max Pooling (SEGNSSNet)
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention."""
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.SiLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).unsqueeze(-1).unsqueeze(-1)
        return x * w


class SEGNSSNet(nn.Module):
    """Lightweight 3-channel CNN with SE attention and Dual (Avg + Max) pooling.

    Dual pooling keeps both smooth power/shape statistics (AvgPool) AND sharp
    narrowband CW tone peaks (MaxPool) all the way into the classifier.
    """
    def __init__(self, in_channels: int = 3, num_classes: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.SiLU(inplace=True),
            SEBlock(32), nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.SiLU(inplace=True),
            SEBlock(64), nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.SiLU(inplace=True),
            SEBlock(128),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.max_pool = nn.AdaptiveMaxPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4 * 2, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        feat = self.features(x)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)
        return self.classifier(pooled)


# ---------------------------------------------------------------------------
# 4. Dataset Loader (Reuses processed_v4/ Directly — Zero Reprocessing)
# ---------------------------------------------------------------------------
def load_processed_v4(auto_download: bool = False):
    manifest = os.path.join(PROC_V4, 'labels_v4.csv')
    if not os.path.exists(manifest):
        if auto_download:
            print(f'processed_v4/ not found locally — downloading from Hugging Face ({HF_REPO})...', flush=True)
            from huggingface_hub import snapshot_download
            snapshot_download(
                repo_id=HF_REPO,
                repo_type='dataset',
                allow_patterns='processed_v4/*',
                local_dir=ROOT,
            )
        else:
            raise FileNotFoundError(
                f'Missing {manifest}.\n'
                f'Download the 219 MB processed_v4/ folder from Hugging Face without reprocessing raw data:\n'
                f'  python3 tools/train_v5_sim2real.py --download\n'
                f'or:\n'
                f'  huggingface-cli download {HF_REPO} --repo-type dataset --include "processed_v4/*" --local-dir .'
            )
    with open(manifest) as fh:
        rows = list(csv.reader(fh))[1:]
    if not rows:
        raise RuntimeError(f'{manifest} is empty.')
    print(f'Loaded processed_v4/ manifest: {len(rows)} spectrogram chunks (zero reprocessing!)', flush=True)
    return rows


def build_clean_reference(rows):
    specs = [np.load(os.path.join(ROOT, p)).astype(np.float64) for p, lbl, _, _ in rows if lbl == 'clean']
    return np.mean([np.power(10.0, s / 10.0) for s in specs], axis=0)


class V5Dataset(Dataset):
    def __init__(self, rows, clean_ref_lin, augment: bool = False, seed: int = 42):
        self.rows = rows
        self.clean_ref_lin = clean_ref_lin
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.specs = [np.load(os.path.join(ROOT, p)).astype(np.float32) for p, _, _, _ in rows]
        self.labels = [LABELS[lbl] for _, lbl, _, _ in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        S = self.specs[idx].copy()
        y = self.labels[idx]
        if self.augment:
            # Random circular time shift
            S = np.roll(S, int(self.rng.integers(0, S.shape[1])), axis=1)
            if self.rng.random() < 0.88:
                S = add_sim2real_augment(S, y, self.clean_ref_lin, self.rng)
            else:
                S = S + float(self.rng.uniform(-0.35, 0.35))
            # Light SpecAugment time-strip cutout (20% chance)
            if self.rng.random() < 0.20:
                w = int(self.rng.integers(2, 8))
                t0 = int(self.rng.integers(0, S.shape[1] - w))
                S[:, t0:t0 + w] = float(S.mean())
        x = torch.from_numpy(build_features_v5(S))
        return x, torch.tensor(y, dtype=torch.long)


# ---------------------------------------------------------------------------
# 5. Evaluation Helpers (Sim + Noisy Sim + Real TEXBAT Zero-Shot + ROC-AUC)
# ---------------------------------------------------------------------------
def compute_binary_roc_auc(y_true_attack, scores_attack) -> float:
    """Pure-NumPy ROC-AUC (no sklearn dependency)."""
    y = np.asarray(y_true_attack, dtype=np.int32)
    s = np.asarray(scores_attack, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-s)
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return float(np.trapezoid(tpr, fpr) if hasattr(np, 'trapezoid') else np.trapz(tpr, fpr))


def eval_rows(model, rows, clean_ref_lin, device, n0_db=None):
    rng = np.random.default_rng(777)
    inputs, truths = [], []
    for p, lbl, _, _ in rows:
        S = np.load(os.path.join(ROOT, p)).astype(np.float32)
        y = LABELS[lbl]
        if n0_db is not None:
            S = add_sim2real_augment(
                S, y, clean_ref_lin, rng,
                n0_db=min(n0_db, 72.0) if y == 2 else n0_db,
                jitter_db=0.0,
                apply_rf_tilt=False,
            )
        inputs.append(build_features_v5(S))
        truths.append(y)
    X = torch.from_numpy(np.stack(inputs).astype(np.float32))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            preds.extend(model(X[i:i + 32].to(device)).argmax(1).cpu().numpy().tolist())
    acc, f1, cm, pc = compute_metrics(preds, truths)
    return acc, f1, cm, pc, preds, truths


def eval_texbat_all(model, device, specs_dir, attack_thr=None):
    """Evaluate zero-shot on cached real TEXBAT spectrograms (ds2..ds6).
    If attack_thr is None, uses raw argmax; otherwise classifies as attack iff
    P(spoof)+P(jam) >= attack_thr (and picks spoofing vs jamming by higher prob)."""
    active_t = {'ds2': 110, 'ds3': 200, 'ds4': 200, 'ds5': 110, 'ds6': 110}
    lines = []
    c_ok_tot = c_n_tot = s_ok_tot = s_n_tot = atk_ok_tot = 0
    all_gt_atk, all_score_atk = [], []

    for scen in sorted(os.listdir(specs_dir)):
        sdir = os.path.join(specs_dir, scen)
        if not os.path.isdir(sdir):
            continue
        files = sorted(glob.glob(os.path.join(sdir, '*.npy')))
        if not files:
            continue
        set1 = [np.load(f).astype(np.float32) for f in files if 'set1_' in os.path.basename(f)]
        db_offset = REF_CLEAN_DB - float(np.mean([s.mean() for s in set1]))

        inputs, meta = [], []
        for f in files:
            bn = os.path.basename(f)
            t_val = int(bn.split('_t')[1].split('_')[0])
            is_spoof = t_val >= active_t.get(scen, 110)
            S = np.load(f).astype(np.float32) + db_offset
            inputs.append(build_features_v5(S))
            meta.append((bn, is_spoof, float(S.mean()), float(S.std())))

        X = torch.from_numpy(np.stack(inputs).astype(np.float32)).to(device)
        model.eval()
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

        for (_, sp, _, _), p_vec in zip(meta, probs):
            all_gt_atk.append(1 if sp else 0)
            all_score_atk.append(float(p_vec[1] + p_vec[2]))

        c_ok = sum(1 for (_, sp, _, _), pr in zip(meta, preds) if not sp and pr == 0)
        c_n = sum(1 for _, sp, _, _ in meta if not sp)
        s_ok = sum(1 for (_, sp, _, _), pr in zip(meta, preds) if sp and pr == 1)
        a_ok = sum(1 for (_, sp, _, _), pr in zip(meta, preds) if sp and pr in (1, 2))
        s_n = sum(1 for _, sp, _, _ in meta if sp)
        c_ok_tot += c_ok; c_n_tot += c_n
        s_ok_tot += s_ok; s_n_tot += s_n; atk_ok_tot += a_ok

        lines.append(
            f'  [{scen}] clean: {c_ok:2d}/{c_n} ({100*c_ok/max(c_n,1):5.1f}%) | '
            f'exact-spoof: {s_ok:2d}/{s_n} ({100*s_ok/max(s_n,1):5.1f}%) | '
            f'any-attack: {a_ok:2d}/{s_n} ({100*a_ok/max(s_n,1):5.1f}%)'
        )
        for (bn, sp, mdb, sdb), pr, cf in zip(meta, preds, confs):
            gt = 'SPOOF' if sp else 'CLEAN'
            lines.append(f'     {bn:28s} gt={gt:5s} cal={mdb:5.2f}dB std={sdb:.2f} -> {NAMES[pr]:8s} ({cf:.2f})')

    tot_n = c_n_tot + s_n_tot
    exact_ok = c_ok_tot + s_ok_tot
    bin_ok = c_ok_tot + atk_ok_tot
    auc = compute_binary_roc_auc(all_gt_atk, all_score_atk)
    mode_lbl = 'raw argmax' if attack_thr is None else f'thr={attack_thr:.2f}'
    summary = (
        f'  OVERALL ZERO-SHOT TEXBAT ({mode_lbl}): '
        f'3-class={exact_ok}/{tot_n} ({100*exact_ok/max(tot_n,1):.1f}%) | '
        f'Clean-vs-Attack={bin_ok}/{tot_n} ({100*bin_ok/max(tot_n,1):.1f}%) | '
        f'Clean={c_ok_tot}/{c_n_tot} ({100*c_ok_tot/max(c_n_tot,1):.1f}%) | '
        f'ROC-AUC={auc:.4f}'
    )
    lines.insert(0, summary)
    return lines, exact_ok / max(tot_n, 1), bin_ok / max(tot_n, 1), auc


# ---------------------------------------------------------------------------
# 6. Main Training & Reporting Loop
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Train AEGIS v5_sim2real on existing processed_v4/ spectrograms.')
    parser.add_argument('--download', action='store_true',
                        help='Auto-download processed_v4/ (219 MB) from Hugging Face if missing locally')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help=f'Number of epochs (default: {EPOCHS})')
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = load_processed_v4(auto_download=args.download)

    train_rows = [r for r in all_rows if r[2] == 'train']
    val_rows = [r for r in all_rows if r[2] == 'val']
    test_rows = [r for r in all_rows if r[2] == 'test']
    boundary_rows = [r for r in all_rows if r[2] == 'boundary']

    device = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.manual_seed(42)
    np.random.seed(42)

    clean_ref_lin = build_clean_reference(train_rows)

    train_ds = V5Dataset(train_rows, clean_ref_lin, augment=True, seed=42)
    counts = np.bincount(train_ds.labels, minlength=3).astype(np.float64)
    sample_weights = [1.0 / counts[y] for y in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)

    model = SEGNSSNet(in_channels=3, num_classes=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_epoch = 0
    ckpt_path = os.path.join(OUT_DIR, 'model.pt')

    n_params = sum(p.numel() for p in model.parameters())
    print(f'Training v5_sim2real (SEGNSSNet, {n_params:,} params) on {device} | '
          f'train={len(train_rows)} val={len(val_rows)} test={len(test_rows)}', flush=True)

    for epoch in range(1, args.epochs + 1):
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

        _, f1_clean, _, _, _, _ = eval_rows(model, val_rows, clean_ref_lin, device, n0_db=None)
        _, f1_stat, _, _, _, _ = eval_rows(model, val_rows, clean_ref_lin, device, n0_db=72.0)
        _, f1_dyn, _, _, _, _ = eval_rows(model, val_rows, clean_ref_lin, device, n0_db=77.0)
        score = (f1_clean + f1_stat + f1_dyn) / 3.0

        if epoch % 5 == 0 or epoch == 1 or score > best_score:
            print(f'Epoch {epoch:02d}/{args.epochs}  loss={total_loss/len(train_rows):.4f}  '
                  f'val_f1={f1_clean:.3f}  stat_f1={f1_stat:.3f}  dyn_f1={f1_dyn:.3f}', flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save({
                'model_state_dict': model.state_dict(),
                'arch': 'SEGNSSNet',
                'in_channels': 3,
                'global_mean': GLOBAL_MEAN,
                'global_std': GLOBAL_STD,
                'labels': LABELS,
                'version': 'v5_sim2real',
                'notes': 'Option B: processed_v4/ (zero reprocessing) + 3rd freq-spike residual channel + RF bandpass roll-off + SEGNSSNet (Dual Avg+MaxPool) + label smoothing',
            }, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    sim_acc, sim_f1, sim_cm, sim_pc, sim_preds, sim_truths = eval_rows(model, test_rows, clean_ref_lin, device, n0_db=None)
    stat_acc, stat_f1, _, _, _, _ = eval_rows(model, test_rows, clean_ref_lin, device, n0_db=72.0)
    dyn_acc, dyn_f1, _, _, _, _ = eval_rows(model, test_rows, clean_ref_lin, device, n0_db=77.0)

    specs_dir = os.path.join(ROOT, 'texbat_specs')
    texbat_raw_lines, _, _, _ = eval_texbat_all(model, device, specs_dir, attack_thr=None)
    texbat_thr_lines, _, _, _ = eval_texbat_all(model, device, specs_dir, attack_thr=0.75)

    report = []
    report.append(f'=== AEGIS v5_sim2real Report (best epoch {best_epoch}/{args.epochs}) ===')
    report.append(f'Checkpoint: {ckpt_path}')
    report.append(f'\n1) Unseen Simulated Test (clean/spoof/noise+chirp+CW): acc={sim_acc:.3f} | macro-F1={sim_f1:.3f}')
    report.append(f'Confusion matrix [clean, spoofing, jamming]:\n{sim_cm}')
    for name, prec, rec, f1, sup in sim_pc:
        report.append(f'  {name:9s} prec={prec:.3f} rec={rec:.3f} f1={f1:.3f} support={sup}')

    report.append('\n2) Unseen Simulated Breakdown by Condition (+ Failure Boundary):')
    by_tag = {}
    for (_, lbl, _, tag), pr, tr in zip(test_rows, sim_preds, sim_truths):
        by_tag.setdefault((lbl, tag), []).append(int(pr == tr))
    if boundary_rows:
        _, _, _, _, b_preds, b_truths = eval_rows(model, boundary_rows, clean_ref_lin, device, n0_db=None)
        for (_, lbl, _, tag), pr, tr in zip(boundary_rows, b_preds, b_truths):
            by_tag.setdefault((lbl, f'boundary:{tag}'), []).append(int(pr == tr))
    for (lbl, tag), hits in sorted(by_tag.items()):
        report.append(f'  [{lbl:8s}] {tag:22s}: {sum(hits):3d}/{len(hits):3d} ({100*np.mean(hits):5.1f}%)')

    report.append(f'\n3) Noisy Simulated Test: static(N0=72dB) acc={stat_acc:.3f} f1={stat_f1:.3f} | '
                  f'dynamic(N0=77dB) acc={dyn_acc:.3f} f1={dyn_f1:.3f}')

    report.append('\n4) Real TEXBAT Zero-Shot Evaluation — RAW ARGMAX (ZERO TEXBAT training!):')
    report.extend(texbat_raw_lines)

    report.append('\n5) Real TEXBAT Zero-Shot Evaluation — Calibrated Threshold (thr=0.75):')
    report.extend(texbat_thr_lines)

    text = '\n'.join(report)
    print('\n' + text, flush=True)
    with open(os.path.join(OUT_DIR, 'metrics.txt'), 'w') as fh:
        fh.write(text + '\n')


if __name__ == '__main__':
    main()
