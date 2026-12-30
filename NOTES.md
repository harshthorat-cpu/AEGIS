# AEGIS — Project Notes & Progress Log

AI-based GNSS jamming & spoofing detection with failure boundary analysis.
Signals generated with **2026 ephemeris data** (auto3580_conv.26n).

---

## 📋 Progress Log

| Date | Milestone | Status |
|---|---|---|
| 2026-12-28 | Weeks 1–2: GNSS fundamentals, jamming vs spoofing, research papers | ✅ Done |
| 2026-12-28 | gps-sdr-sim installed & compiled; 2026 ephemeris downloaded & converted | ✅ Done |
| 2026-12-28 | Week 3: clean, spoofed, jammed signals generated (2026 data) | ✅ Done |
| 2026-12-28 | Week 4: labeled dataset with power sweeps | ✅ Done |
| 2026-12-29 | Project moved to **Aegis** repo; all tools restored | ✅ Done |
| 2026-12-29 | Trained model evaluated on local signals: overall 66.7% — weak spoofing (-20 dB) missed (37%), chirp/CW jammers misclassified as clean (trained on noise only) | ✅ Done |
| 2026-12-29 | Expanded dataset generated (time spoofing 1µs–10ms, chirp/CW jammers); fine-tuned model: test acc 60%→85%; time spoofing & chirp now 100%; clean class and CW tone still need more training data | ✅ Done |
| — | Rebuild full dataset (tools/build_full_dataset.py) | ⬜ Pending |
| — | Weeks 5–6: spectrograms, chunking, CNN training | ⬜ Pending |
| — | Week 7: failure boundary analysis | ⬜ Pending |
| — | Weeks 8–9: TEXBAT validation + Paper #1 | ⬜ Pending |
| — | Weeks 10–11: ADS-B spoofing study + Paper #2 | ⬜ Pending |
| — | Week 12: final writing & submission | ⬜ Pending |

---

## Folder Structure

```
Aegis/
├── signals/          # Base generated signals (copy from gps-sdr-sim or regenerate)
├── dataset/          # Labeled dataset for training
│   ├── clean/
│   ├── spoofing/
│   └── jamming/
├── tools/            # Python scripts (see below)
├── models/           # Trained CNN weights
├── GNSS_notes/       # GNSS learning notes & diagrams
├── spectrograms.png  # Sample spectrogram figure
└── NOTES.md
```

## Tools (tools/)

| Script | Purpose |
|---|---|
| `jamming.py` | Add jamming (noise/chirp/tone) at target JSR |
| `blend_spoof.py` | Blend clean + spoof at power offset |
| `convert_ephemeris.py` | Convert RINEX ephemeris for gps-sdr-sim |
| `build_full_dataset.py` | Build full dataset (locations × power levels × repeats) |
| `prepare_dataset.py` | Chunk signals → spectrogram samples + labels.csv + splits |
| `train_cnn.py` | Train small CNN (clean/spoofing/jamming), Mac + NVIDIA GPU |
| `plot_spectrograms.py` | Plot spectrogram figures |

## Dataset Contents (after build_full_dataset.py)

### Spoofing — power offset sweep
Model: `received = clean + alpha * spoof`, `alpha = 10^(offset_dB/20)`
- offsets: **-20, -10, 0, +10 dB** (weak → strong spoofing)

### Jamming — JSR sweep (noise)
JSR(dB) = 10*log10(P_jammer / P_signal)
- JSR: **-10, 0, 10, 20, 30, 40 dB**, 6 noise repeats each

## Data Formats
- Base signals (gps-sdr-sim output): int16 interleaved I/Q, 2.6 MSPS
- Blended/jammed files: float32 interleaved I/Q (avoids clipping)

## Tools Usage
```bash
PY=/Users/apple/gps-sdr-sim/venv/bin/python   # venv with numpy, matplotlib

# Build full dataset (from Aegis root)
$PY tools/build_full_dataset.py

# Add jamming
$PY tools/jamming.py signals/clean.bin out.bin 20 noise

# Blend spoofing
$PY tools/blend_spoof.py signals/clean.bin signals/spoof.bin dataset/spoofing -20 -10 0 10

# Prepare training samples
$PY tools/prepare_dataset.py

# Train CNN (needs torch installed in venv)
$PY tools/train_cnn.py
```

## Next Steps
1. Rebuild full dataset: `python tools/build_full_dataset.py`
2. Install PyTorch: `pip install torch` in venv
3. Prepare samples: `python tools/prepare_dataset.py`
4. Train CNN: `python tools/train_cnn.py`
5. Failure boundary analysis, TEXBAT validation, ADS-B study, papers
