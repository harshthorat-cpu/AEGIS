# AEGIS GNSS Monitoring — Issue Context, Fixes & Improvement Roadmap

This document captures the issues encountered while downloading and training on [`harshthorat/Gnss-Monitoring`](https://huggingface.co/datasets/harshthorat/Gnss-Monitoring), the fixes already applied, the measured training results, and concrete improvements for higher classification performance across `clean`, `spoofing`, and `jamming`.

---

## 1. Hugging Face Dataset Download Issue

### Root Cause
Running `hf download harshthorat/Gnss-Monitoring --type dataset` repeatedly aborted partway through with:

```text
File ".../httpx2/_decoders.py", line 191, in decode
  decompressed = self._decompress(data, output_buffer_limit=output_buffer_limit)
TypeError: process() takes no keyword arguments
```

- `huggingface_hub 2.8.0` uses `httpx2 2.14.0`, which passes `output_buffer_limit=...` to `brotli.Decompressor().process(...)` whenever the Hub serves a brotli-compressed response (such as `.gitattributes`).
- The system Python had Ubuntu's older `brotli 1.0.9` (`/usr/lib/python3/dist-packages/brotli.py`), whose `process()` method does not accept keyword arguments.
- Because `hf download` fetches files in parallel, a few `.bin` files completed before `.gitattributes` crashed a worker thread and aborted the whole snapshot download.
- **Secondary environment issues noticed:**
  - `XDG_CACHE_HOME` and `TMPDIR` were pointed outside this workspace (`/home/sra/tirth/karma-bottle-flip/...`), causing `hf` to look there for tokens/cache instead of a local directory.
  - Downloads ran unauthenticated (subject to lower Hub rate limits and default `10s` download timeout).

### Fix Applied & Verification
- Upgraded `brotli` to `1.2.1` in user site-packages (`python3 -m pip install --user --upgrade brotli`).
- Resumed download into `Gnss-Monitoring/` using an isolated `HF_HOME` / `TMPDIR`, `--max-workers 4`, and `HF_HUB_DOWNLOAD_TIMEOUT=60`, then cleaned up the temporary cache.
- Verified **99 / 99 files** locally with an exact byte-for-byte match against Hugging Face Hub (**23,209,688,652 bytes / 23.21 GB**):
  - `Gnss-Monitoring/dataset/clean/`: 11 files (1.3 GB)
  - `Gnss-Monitoring/dataset/jamming/`: 42 files (11 GB)
  - `Gnss-Monitoring/dataset/spoofing/`: 44 files (10 GB)

---

## 2. Code & Pipeline Bugs Identified and Fixed

### A. Hard Runtime Bugs (would crash immediately)
1. **Broken `labels.csv` → `train_cnn.py` path (`FileNotFoundError`)**
   - `tools/prepare_dataset.py` saved spectrograms to `processed/{split}/{label}/{name}` but wrote `{split}/{label}/{name}` (omitting `processed/`) into `labels.csv`.
   - `tools/train_cnn.py` loaded `os.path.join(ROOT, path)`, failing immediately.
   - **Fixed:** `prepare_dataset.py` now writes `processed/{split}/{label}/{name}`, and `train_cnn.py` resolves both formats safely.
2. **Dataset directory mismatch**
   - `tools/prepare_dataset.py` looked for `./dataset/{label}` instead of `Gnss-Monitoring/dataset/{label}`.
   - **Fixed:** Resolved `DATASET_DIR = os.path.join(ROOT, 'Gnss-Monitoring', 'dataset')` (and `processed/` + `labels.csv` relative to repo root).

### B. Silent Data & Evaluation Bugs
3. **Zero `clean` files in the test set**
   - Independent per-file `rng.random()` with seed `42` produced `clean: 10 train / 1 val / 0 test`, leaving `clean` completely missing from test evaluation.
   - **Fixed:** Stratified deterministic 80/10/10 file split guaranteeing every class is present in `train`, `val`, and `test`.
4. **Spoofing pair leakage across splits**
   - Splitting `spoofing/` by individual file allowed different power offsets (`-20, -10, 0, +10 dB`) of the same `pairXX` location pair to land in both `train` and `test`.
   - **Fixed:** Grouped `spoofing/` splits by pair prefix (`pair00..pair09`, `spoof`) so all offsets of a pair stay in the same split.
5. **Half the complex I/Q spectrum discarded & aliased downsampling**
   - `prepare_dataset.py` sliced `[:, :NPERSEG // 2]` on a complex FFT, dropping all negative frequencies (`-1.3 MHz .. 0 Hz`), and used strided slicing `A[::4, ::19]` (dropping ~95% of time frames and clipping trailing bins).
   - **Fixed:** Full-band `np.fft.fftshift(np.fft.fft(...))` and block-average downsampling into `(128, 128)`, parallelized across CPU cores (all 97 files → 2,283 chunks in 51s).
6. **Checkpointing & test evaluation flaws**
   - `train_cnn.py` originally evaluated `test_loader` on the final epoch's weights rather than reloading `models/cnn_gnss.pt`.
   - Selecting the best checkpoint by raw `val_acc` rewarded ignoring the minority `clean` class (only `19 / 251 = 7.6%` of `val`), giving `0.924` val accuracy at Epoch 1 with **0% recall on `clean`**.
   - **Fixed:** Class-weighted `CrossEntropyLoss`, checkpoint selection by **validation macro-F1**, reloading the best checkpoint for test evaluation, and per-class precision/recall/F1 + per-file breakdown.
7. **Per-sample z-score normalization destroyed absolute power cues**
   - Normalizing each spectrogram independently (`(x - x.mean()) / x.std()`) erased the `+3.3 dB` to `+10.9 dB` power jump of `0 / +10 dB` spoofing and the `+1.3` to `+42.6 dB` noise-floor jump of jamming.
   - **Fixed:** Upgraded `SmallCNN` to **2-channel input `(2, 128, 128)`** combining global-normalized dB power (Channel 0) + per-sample spectral shape (Channel 1), with `BatchNorm2d`, `AdaptiveAvgPool2d`, and `CosineAnnealingLR`. Normalization stats are saved inside `models/cnn_gnss.pt`.

---

## 3. Signal Physics & Training Results

### Observed Training-Set Spectrogram Statistics (dB)
| Group | Chunks | Mean dB (± std across chunks) | Intra-chunk Std (dB) | Min / Max (dB) |
|---|---:|---:|---:|---:|
| `clean` | 211 | `67.12 ± 0.49` | `4.86` | `58.05 / 76.35` |
| `spoof_off-20` | 211 | `67.00 ± 0.42` | `4.85` | `58.12 / 76.10` |
| `spoof_off-10` | 211 | `67.48 ± 0.38` | `4.84` | `58.70 / 76.54` |
| `spoof_off0` | 211 | `70.43 ± 1.37` | `4.82` | `61.81 / 79.35` |
| `spoof_off10` | 211 | `78.01 ± 2.28` | `4.83` | `69.20 / 86.94` |
| `jam_jsr-10` | 173 | `68.42 ± 0.01` | `4.10` | `61.12 / 76.98` |
| `jam_jsr0` | 95 | `72.30 ± 0.00` | `2.02` | `68.15 / 77.92` |
| `jam_jsr10` | 154 | `80.11 ± 0.01` | `0.67` | `77.51 / 82.69` |
| `jam_jsr20` | 154 | `89.76 ± 0.00` | `0.57` | `87.33 / 91.90` |
| `jam_jsr30` | 116 | `99.72 ± 0.00` | `0.57` | `97.35 / 101.84` |
| `jam_jsr40` | 114 | `109.72 ± 0.00` | `0.57` | `107.31 / 111.84` |

### Model Performance (RTX 3060, 1,861 train / 251 val / 171 test)
| Metric | Baseline (1-ch z-score, raw `val_acc`) | Improved (2-ch power+shape, macro-F1 ckpt) |
|---|---:|---:|
| **Best Val Macro-F1** | `0.630` | **`0.828`** (Epoch 24, `val_acc=0.916`) |
| **Test Accuracy** | `0.889` | **`0.912`** |
| **Test Macro-F1** | `0.630` | **`0.753`** |
| `clean` (`n=19`) | `prec=0.000 / rec=0.000 / f1=0.000` | `prec=1.000 / rec=0.211 / f1=0.348` |
| `spoofing` (`n=76`) | `prec=0.800 / rec=1.000 / f1=0.889` | `prec=0.835 / rec=1.000 / f1=0.910` |
| `jamming` (`n=76`) | `prec=1.000 / rec=1.000 / f1=1.000` | `prec=1.000 / rec=1.000 / f1=1.000` |

**Test Confusion Matrix `[clean, spoofing, jamming]` (Improved model):**
```text
[[ 4 15  0]   # clean_loc06:     4/19 (21.1%)
 [ 0 76  0]   # pair04 (all 4): 76/76 (100.0% across -20, -10, 0, +10 dB)
 [ 0  0 76]]  # jamming (4):    76/76 (100.0% across JSR 0, 10, 20, 30 dB)
```

### Core Remaining Bottleneck
Look closely at the statistics table above:
- **`jamming`** is 100% separable because broadband noise both raises the floor and flattens the GPS C/A sinc spectrum (`std` drops from `4.86 dB` → `0.57 dB`).
- **Strong `spoofing` (`0 dB`, `+10 dB`)** is clearly separable from `clean` (`70.4–78.0 dB` vs `67.1 dB`).
- **Weak `spoofing` (`-20 dB`, `-10 dB`)** has `mean = 67.00–67.48 dB` and `std = 4.84–4.85 dB` — **physically overlapping with `clean` (`67.12 ± 0.49 dB`, `std = 4.86 dB`)**. Because a `-20 dB` spoofer adds only 1% power (`alpha = 0.1`) on top of spread-spectrum GPS signals, a coarse `128×128` power spectrogram cannot cleanly separate `-20 dB` spoofing from natural location-to-location variation in `clean`, forcing a direct precision/recall tradeoff on `clean`.

---

## 4. Recommended Improvements (Prioritized by Impact)

### Priority 1 — Signal-Processing & Feature Representations (Biggest Win for Weak Spoofing)
1. **Add GPS C/A Code Correlation / Acquisition Features**
   - Real GNSS anti-spoofing relies on **PRN code-phase × Doppler cross-correlation** (FFT acquisition).
   - A clean signal shows a **single correlation peak** per visible PRN; a spoofed signal (even at `-10 dB`) produces **secondary/vestigial correlation peaks**, distorted early-late symmetry, or excess satellite count / anomalous C/N0 distribution.
   - Extracting top-K PRN peak-to-second-peak ratios, C/N0 spread, and correlation peak widths and fusing them with the CNN (or training a GBDT/MLP head on top) will dramatically improve `clean` vs weak `spoofing` (`-10 / -20 dB`).
2. **Higher-Resolution Spectral & Statistical RF Features**
   - Block-averaging `1024 × 2538` down to `128 × 128` smears fine Doppler/carrier-beat ripples created when two GPS constellations interfere.
   - Add complementary RF statistics as auxiliary features (or extra channels): **spectral flatness, spectral kurtosis, I/Q amplitude kurtosis/skewness, cyclic autocorrelation, and fine-resolution PSD around ±10 kHz**.

### Priority 2 — Dataset Quality, Balance & Evaluation Rigor
3. **Balance `clean` and Diversify `jamming` Base Signals**
   - Currently `clean` has only **11 files** (249 chunks, 11% of dataset) vs `44` spoofing and `42` jamming files — meaning `val` and `test` only contain **1 clean location each** (`clean_loc02`, `clean_loc06`), which makes `val`/`test` clean recall noisy.
   - Generate more `clean` locations (e.g., 30–40 locations) and generate `jamming` across **multiple** base locations (in `tools/build_full_dataset.py`, all 36 `jammed_jsr*_r*.bin` files currently reuse only `clean_loc00.bin`).
   - Add **non-AWGN jamming types** (CW tone, swept chirp, pulsed jamming) so the detector generalizes beyond flat broadband noise.
4. **Stratified K-Fold Cross-Validation & Per-Offset Reporting**
   - With only 11 clean files and 11 spoofing pairs, single-split test metrics depend heavily on which single `clean_locXX` lands in `test`.
   - Use **5-fold cross-validation grouped by location/pair** and report spoofing recall separately for **detectable (`0, +10 dB`)** vs **sub-threshold (`-10, -20 dB`)** regimes.
   - Consider whether `-20 dB` spoofing (which cannot realistically capture a tracking loop since it is 100× weaker than the authentic signal) should be treated as a separate difficulty tier or excluded from binary training labels.

### Priority 3 — Model & Training Refinements
5. **Balanced Batch Sampling & Probability Threshold Tuning**
   - Pair class-weighted loss with **`WeightedRandomSampler`** (or **Focal Loss**) so every mini-batch contains ~33% `clean` samples rather than ~11%.
   - Calibrate the softmax decision threshold for `clean` vs `spoofing` on the validation set to hit a target false-alarm rate (FAR) on `clean` signals.
6. **RF-Safe Data Augmentation**
   - Apply **random circular time shifts** across spectrogram columns and **mild amplitude/gain jitter** (e.g., ±0.5–1.0 dB) so the model learns spectral/temporal structure rather than memorizing fixed simulator gain levels.
7. **Upgrade Backbone / Hybrid Fusion**
   - Once more `clean` diversity and RF/correlation features are added, compare `SmallCNN` against a lightweight **ResNet-18 (1-stage/2-stage)** or a **2D-CNN + tabular RF feature fusion** model.
