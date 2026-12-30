# AEGIS

GNSS (GPS) jamming and spoofing detection using a CNN trained on signal spectrograms.

The goal is to classify raw I/Q GNSS signals into `clean`, `spoofing`, and `jamming`, and find the exact power levels where detection fails.

## Setup & Run

Download the dataset from Hugging Face:

```bash
hf download harshthorat/Gnss-Monitoring --type dataset --local-dir Gnss-Monitoring
```

Prepare spectrograms and labels:

```bash
python3 tools/prepare_dataset.py
```

Train the CNN:

```bash
python3 tools/train_cnn.py
```

Fine-tune on the expanded dataset (chirp/CW jamming, place/time spoofing):

```bash
python3 tools/finetune_model.py
```

Evaluate or visualize:

```bash
python3 tools/evaluate_model.py
python3 tools/visualize_model.py
```
