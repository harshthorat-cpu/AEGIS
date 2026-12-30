# AEGIS — AI-Based GNSS Jamming & Spoofing Detection

> **Detect GPS jamming and spoofing attacks with neural networks — and find the exact point where detection fails.**

## 📖 About

**AEGIS** is an AI-based research project for GNSS (GPS) security. It detects and classifies **jamming** and **spoofing** attacks using a **Convolutional Neural Network (CNN)** trained on spectrogram images of received signals.

GNSS signals arrive on Earth at extremely low power (~−130 dBm) and use open, unencrypted structures, making them vulnerable to:
- **Jamming** — noise flooding that blinds the receiver (denial of service)
- **Spoofing** — fake but realistic signals that trick the receiver into a false position (silent deception)

Most research reports detection accuracy in one ideal situation. **AEGIS** goes further: it performs a **failure boundary analysis** — systematically varying attack power to find the **exact interference levels where detection collapses**, and explaining *why*.

## ✨ Key Features

- 🎯 3-class classification: **clean / jamming / spoofing**
- 📊 Failure boundary analysis: accuracy vs. interference power
- 🔍 Failure cause analysis: spectrogram + confidence inspection
- ✅ Real-data validation: **TEXBAT** (UT Austin)
- ✈️ ADS-B extension: spoofed aircraft message detection (OpenSky + pyModeS)
- 🔌 Wired hardware phase: HackRF → attenuator → GNSS receiver (cable only)

## 🛠️ Tools

| Category | Tool |
|---|---|
| Signal generation | gps-sdr-sim (open-source) |
| ML & processing | Python, NumPy, PyTorch, Matplotlib |
| Real spoofing data | TEXBAT dataset |
| Real flight data | OpenSky Network, pyModeS |
| Hardware (Phase 2) | HackRF One, RTL-SDR, GNSS receiver |

All scripts are in [`tools/`](tools/) — see [`NOTES.md`](NOTES.md) for details.

## 🚀 Quick Start

```bash
# Build the full dataset
python tools/build_full_dataset.py

# Prepare training samples
python tools/prepare_dataset.py

# Train the CNN
python tools/train_cnn.py
```

## 📅 Timeline (12 weeks)

| Sprint | Weeks | Task |
|---|---|---|
| 1 | 1–2 | GNSS fundamentals & security |
| 2 | 3–4 | Signal generation & dataset |
| 3 | 5–6 | Spectrograms + CNN training |
| 4 | 7 | Failure boundary analysis |
| 5 | 8–9 | TEXBAT validation + Paper #1 |
| 6 | 10–11 | ADS-B study + Paper #2 |
| 7 | 12 | Final writing & submission |

## ⚠️ Safety & Legal

- All attacks are generated **in simulation only** — no radio transmission
- Hardware phase uses **cabled connections only** (HackRF → DC block + 50–60 dB attenuator → receiver). **Never transmit fake GNSS/ADS-B signals over the air** — it is illegal.

## 👥 Team

- Pushkar Dube
- Sarvaarth Narang
- Harsh Thorat

## 📚 References

- Psiaki & Humphreys, *GNSS Spoofing and Detection* (2016)
- *Recent Advances on Jamming and Spoofing Detection in GNSS*, Sensors 2024
- arXiv:2501.02352 — GNSS/GPS Spoofing and Jamming Identification using ML & DL
- TEXBAT dataset — Radionavigation Laboratory, UT Austin

## 📄 License

MIT License. Open-source tools used under their respective licenses.
