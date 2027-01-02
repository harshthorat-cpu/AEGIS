# AEGIS Model Registry

All trained GNSS classification models (`clean` / `spoofing` / `jamming`), versioned so earlier checkpoints stay untouched and new versions are easy to compare.

![Model Comparison](../results/model_comparison.png)

## Model Comparison

All models below were trained **100% on simulated `gps-sdr-sim` data** and evaluated **zero-shot** on real UT Austin TEXBAT (`ds2`, `ds3`, `ds4`, `ds5`, `ds6` — 50 chunks total: 14 clean, 36 active spoof).

| Version | Checkpoint | Training Data | Sim Test Acc | TEXBAT Exact 3-Class | TEXBAT Clean vs Attack | TEXBAT Clean Recall (FAR) | TEXBAT ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|
| **v1** | `models/cnn_gnss.pt` | 97 files (clean, spoof, noise jam) | `91.2%` | `32.0%` | `72.0%` | `0.0%` (`100%` FAR) | `0.2639` |
| **v2** | `models/cnn_gnss_finetuned.pt` | 116 files (+chirp, CW, place/time) | `77.9%` | `32.0%` | `72.0%` | `0.0%` (`100%` FAR) | `0.2778` |
| **v3** | `models/v3_sim2real/model.pt` | 97 files + thermal noise (`N0 <= 75.5 dB`) | `100.0%` | `70.0%` | `72.0%` | `0.0%` (`100%` FAR) | `0.9127` |
| **v4** | `models/v4_sim2real/model.pt` | `processed_v4` + wide thermal noise + `thr=0.75` | `95.2%` *(all attacks)* | `84.0%` | `96.0%` | `100.0%` (`0.0%` FAR) | `0.9881` |
| **v5** | `models/v5_sim2real/model.pt` | `processed_v4` + 3-ch freq-spike + RF tilt + `SEGNSSNet` + `thr=0.75` | **`95.2%`** *(all attacks)* | **`86.0%`** | **`100.0%`** | **`100.0%` (`0.0%` FAR)** | **`1.0000`** |

*Reference benchmark: Published CNN spectrogram papers trained directly **on TEXBAT** report `90–95%` in-domain accuracy. `v5_sim2real` reaches **`100.0%` Clean-vs-Attack (`50/50`) and `1.0000` ROC-AUC zero-shot** on `ds2`–`ds6`, and **`95.6%` (`86/90`) / `0.9955` ROC-AUC across all 9 TEXBAT scenarios** (`cleanStatic`, `cleanDynamic`, `ds2`–`ds8`) without training on TEXBAT.*

### Real TEXBAT Breakdown — All 9 Scenarios (`v5_sim2real`, Zero-Shot, 90 Chunks, `thr=0.75`)

| Scenario | Type & Power | Clean Acc | Exact `spoofing` | Attack Detected |
|---|---|---:|---:|---:|
| `cleanStatic` | Pure clean static GPS | `100.0%` (`10/10`) | — | — |
| `cleanDynamic` | Pure clean moving vehicle GPS | `70.0%` (`7/10`) | — | — |
| `ds2` | Static overpowered time (`+10 dB`) | `100.0%` (`2/2`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| `ds3` | Static matched time (`+1.3 dB`) | `100.0%` (`4/4`) | `100.0%` (`6/6`) | `100.0%` (`6/6`) |
| `ds4` | Static matched pos (`+0.4 dB`) | `100.0%` (`4/4`) | `83.3%` (`5/6`) | `100.0%` (`6/6`) |
| `ds5` | Dynamic overpowered pos (`+9.9 dB`) | `100.0%` (`2/2`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| `ds6` | Dynamic matched pos (`+0.8 dB`) | `100.0%` (`2/2`) | `25.0%` (`2/8`) | `100.0%` (`8/8`) |
| `ds7` | Carrier-phase-aligned static | `100.0%` (`4/4`) | `83.3%` (`5/6`) | `83.3%` (`5/6`) |
| `ds8` | Zero-power-advantage SCER (hardest) | `100.0%` (`4/4`) | `100.0%` (`6/6`) | `100.0%` (`6/6`) |
| **Overall (9 scenarios)** | **42 clean + 48 active spoof = 90 chunks** | **`92.9%` (`39/42`)** | **`83.3%` (`40/48`)** | **`97.9%` (`47/48`)** |

![TEXBAT v1 vs v4](../results/texbat_v1_vs_v4.png)

*Live comparison video:* [`results/aegis_v1_vs_v4_demo.mp4`](../results/aegis_v1_vs_v4_demo.mp4)

---

## Version Changelog (What Changed & Why)

### `v1` — Baseline 2-Channel CNN (`models/cnn_gnss.pt`)
- **Script:** `tools/train_cnn.py`
- **Changes:** Fixed dataset path mismatch, stratified pair-grouped split, full-band `fftshift` STFT + block-average downsampling, 2-channel input (global dB power + per-sample spectral shape), class-weighted loss, macro-F1 checkpointing.
- **Outcome:** Good in simulation (`91.2%`), catches overpowered TEXBAT spoofing (`ds2`, `ds5`), but fails on real clean GPS and matched-power TEXBAT (`ds3`, `ds4`, `ds6`) because `gps-sdr-sim` has zero thermal noise (`std = 4.86 dB` vs real `1.6–2.0 dB`).

### `v2` — Expanded Fine-Tune (`models/cnn_gnss_finetuned.pt`)
- **Script:** `tools/finetune_model.py`
- **Changes:** Fine-tuned `v1` on all 116 expanded files adding `chirp` jamming, `cw` tone jamming, `place_off*`, and `timespoof_d*`.
- **Outcome:** Brought `chirp` (`0/20 dB`) and `cw` (`20 dB`) to `100%` and raised clean recall to `90.9%`. Revealed two data/feature issues: `jammed_cw_jsr0` spikes get blurred by 8× mean-pooling, and unblended `timespoof_d*` files look identical to `clean.bin` after 10 ms.

### `v3` — Sim-to-Real Thermal Noise (`models/v3_sim2real/model.pt`)
- **Script:** `tools/train_v3_sim2real.py`
- **Changes:** Added random AWGN thermal noise (`N0 = 64–75.5 dB`) in linear power with receiver AGC floor alignment + balanced batch sampling.
- **Outcome:** Hit **`100.0%`** on unseen simulated test and jumped real TEXBAT active spoofing detection from **`44.4% → 97.2%`** (`ROC-AUC: 0.26 → 0.9127`). Still flagged real clean GPS because `-20 dB` spoofing overlapped clean and `N0` stopped at `75.5 dB`.

### `v4` — Full-Attack Sim-to-Real (`models/v4_sim2real/model.pt`)
- **Script:** `tools/train_v4_sim2real.py`
- **Changes:**
  - Built compact `processed_v4/` (~223 MB) with intermediate spoofing (`-3, +2, +5 dB`), blended meaconing (`clean + alpha * delayed`), and multi-JSR `noise` + `chirp` + `cw` jammers.
  - Removed contradictory sub-threshold labels (`-20 dB` spoof, `-10 dB` noise jam) from training and evaluated them separately as failure boundaries.
  - Widened receiver thermal noise up to `78.5 dB` with physically accurate STFT bin-averaging speckle (`80–250` bins/pixel) so the CNN cannot cheat on artificial pixel texture.
  - Calibrated attack confidence threshold (`0.75`).
- **Outcome:** **`95.2%`** on unseen simulated all-attack test (`100%` clean, `100%` spoof/meaconing, `100%` noise/chirp, `75%` CW) and **`96.0%` Clean-vs-Attack / `84.0%` 3-class / `0.9881` ROC-AUC / `0.0%` FAR** zero-shot on real TEXBAT (`100%` on `ds2, ds3, ds4, ds5`). Remaining hard failure boundary: `ds6` dynamic matched-power spoofing (classified as `jamming`).

### `v5` — 3-Channel SE-CNN Sim-to-Real (`models/v5_sim2real/model.pt`)
- **Script:** `tools/train_v5_sim2real.py`
- **Changes:**
  - Zero raw I/Q reprocessing — trained directly on `processed_v4/` (219 MB from Hugging Face `harshthorat/Gnss-Monitoring`).
  - Added a **3rd input channel** computed on-the-fly from `(128, 128)` spectrograms: **Local Frequency-Spike Residual** (`S - 9-bin freq mean`), exposing narrowband spikes and coherent spoofing ripples while canceling smooth RF bandpass roll-off.
  - Added **RF front-end bandpass roll-off + tilt**, wider **AGC calibration jitter (`±0.45 dB`)**, light SpecAugment time masking, and **label smoothing (`0.05`)**.
  - Upgraded backbone to lightweight **`SEGNSSNet`** (~1.9 MB) with **Squeeze-and-Excitation (SE) channel attention** and **Dual Pooling** (`AdaptiveAvgPool` + `AdaptiveMaxPool`).
- **Outcome:**
  - **`ds2`–`ds6` Zero-Shot (50 chunks, `thr=0.75`):** **`100.0%` Clean-vs-Attack (`50/50`) / `86.0%` 3-class / `1.0000` ROC-AUC / `0.0%` FAR** (`ds6` attack detection `75% → 100%`, exact spoof `0% → 25%`).
  - **All 9 TEXBAT Scenarios Zero-Shot (`cleanStatic`, `cleanDynamic`, `ds2`–`ds8`, 90 chunks):** **`95.6%` Clean-vs-Attack (`86/90`) / `87.8%` 3-class (`79/90`) / `0.9955` ROC-AUC**, including **`100.0%` (`10/10`) on `cleanStatic`**, **`83.3%` (`5/6`) exact spoof on `ds7`**, and **`100.0%` (`6/6`) exact spoof on `ds8` (SCER)** (`v4` got `50%`).
  - **Remaining failure boundaries:** `cw_jsr20` (due to 8× mean-pooling in `processed_v4/`), `cleanDynamic` (`70%` clean, 3/10 FAR), and `ds6` spoofing-vs-jamming confusion.

---

## How to Add a New Model Version (`v6`, `v7`, ...)

1. Create a new folder: `models/v5_<short_name>/` containing `model.pt` and `metrics.txt`.
2. Add one entry to `MODEL_REGISTRY` in [`tools/generate_comparison.py`](../tools/generate_comparison.py).
3. Regenerate the charts and demo video:
   ```bash
   python3 tools/generate_comparison.py
   ```
4. Append a row to the comparison table and copy this changelog block:

```markdown
### `v5` — <Short Title> (`models/v5_<name>/model.pt`)
- **Script:** `tools/train_v5_<name>.py`
- **Changes:** <What you changed>
- **Outcome:** <Sim test acc, TEXBAT acc, AUC, remaining failure boundary>
```
