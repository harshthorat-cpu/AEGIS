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
| **v4** | `models/v4_sim2real/model.pt` | `processed_v4` + wide thermal noise + `thr=0.75` | **`95.2%`** *(all attacks)* | **`84.0%`** | **`96.0%`** | **`100.0%` (`0.0%` FAR)** | **`0.9881`** |

*Reference benchmark: Published CNN spectrogram papers trained directly **on TEXBAT** report `90–95%` in-domain accuracy. `v4_sim2real` reaches **`96.0%` Clean-vs-Attack (`100%` on `ds2, ds3, ds4, ds5`) zero-shot** without training on TEXBAT.*

### Real TEXBAT Breakdown (`v4_sim2real`, Zero-Shot)

| Scenario | Type & Power | Clean Acc | Exact `spoofing` | Attack Detected |
|---|---|---:|---:|---:|
| `ds2` | Static overpowered time (`+10 dB`) | `100.0%` (`2/2`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| `ds3` | Static matched time (`+1.3 dB`) | `100.0%` (`4/4`) | `100.0%` (`6/6`) | `100.0%` (`6/6`) |
| `ds4` | Static matched pos (`+0.4 dB`) | `100.0%` (`4/4`) | `100.0%` (`6/6`) | `100.0%` (`6/6`) |
| `ds5` | Dynamic overpowered pos (`+9.9 dB`) | `100.0%` (`2/2`) | `100.0%` (`8/8`) | `100.0%` (`8/8`) |
| `ds6` | Dynamic matched pos (`+0.8 dB`) | `100.0%` (`2/2`) | `0.0%` *(called `jamming`)* | `75.0%` (`6/8`) |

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

---

## How to Add a New Model Version (`v5`, `v6`, ...)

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
