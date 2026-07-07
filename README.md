# LA-LST: LSTM + Switch Transformer for APT Attack Detection

> A deep learning pipeline that detects **Advanced Persistent Threat (APT)** activities in network traffic by combining flow-based features, GAN-based data augmentation, and an ensemble of LSTM and Switch Transformer (Mixture-of-Experts).

---

## Table of Contents

1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Installation](#installation)
5. [Usage](#usage)
6. [Model Components](#model-components)
7. [References](#references)

---

## Overview

APT (Advanced Persistent Threat) attacks are stealthy, long-term intrusions that are notoriously hard to detect because they blend into normal traffic. This project tackles the problem with a three-stage pipeline:

1. **Feature extraction** from raw `.pcap` files using **CICFlowMeter** (84 statistical flow features).
2. **GAN-based augmentation** to synthesize APT sequences and rebalance the dataset (real-world APT traffic is rare).
3. **An ensemble classifier** (`ELModel`) that couples an **LSTM** for temporal dynamics with a **Switch Transformer** (Mixture-of-Experts) for contextual pattern recognition over flow sequences grouped by IP pair.

The classifier outputs a binary label — `APT` vs. `BENIGN`.

---

## Dataset

- **Source:** [Stratosphere Laboratory Malware Datasets](https://www.stratosphereips.org/datasets-malware)
- **Features:** Extracted with [CICFlowMeter](https://github.com/ahlashkari/CICFlowMeter) — 84 statistical features per flow (packet sizes, IAT stats, flag counts, subflow info, etc.)
- **Labels:** `APT` (malicious) vs. `BENIGN` (normal)
- **Split:** 80/20 train/test via `GroupShuffleSplit`.

A small sample is provided under `sample/sample_data.csv`.

---

## Project Structure

```
LA-LST/
├── main.py # Entry point: load → preprocess → GAN → train → visualize
├── train.py # Training loop, evaluate, train_epoch, history tracking
├── README.md
├── .gitignore
│
├── sample/
│ └── sample_data.csv # Small example of the CSV format
│
├── models/
│ ├── gan.py # Generator, Discriminator, train_gan()
│ ├── switch_transformer.py # SwitchTransformer, SwitchMoELayer, Expert
│ └── ensemble_model.py # ELModel (LSTM + Switch Transformer)
│
└── utils/
 ├── preprocess.py # Cleaning + group split + scaling
 ├── dataset.py # IPFlowDataset
 └── visualize.py # plot_confusion_matrix, plot_training_history
```
---

## Installation

### Requirements

- Python 3.9+
- PyTorch (CUDA optional, auto-detected)
- pandas, numpy, scikit-learn, matplotlib

```bash
# Optional: virtual environment
python -m venv .env
source .env/bin/activate # Linux / macOS
# .env\Scripts\activate # Windows

pip install torch pandas numpy scikit-learn matplotlib
```
---

## Usage

```bash
python main.py
```

This runs the full pipeline:

1. Load + preprocess data
2. Build `IPFlowDataset` for train / test
3. Train GAN on real APT sequences (~100 epochs)
4. Generate synthetic APT to rebalance classes
5. Train `ELModel` (default 10 epochs, with early stopping on precision)
6. Plot confusion matrix and training history

GPU is auto-detected; falls back to CPU if unavailable.

---

## Model Components

### SwitchMoELayer (`models/switch_transformer.py`)

Implements **top-1 expert routing** following the Switch Transformers paper (Fedus et al., 2021)

### SwitchTransformer

Standard pre-norm encoder block:

```
x → MultiheadAttention → residual + LayerNorm
 → SwitchMoELayer → residual + LayerNorm
```

### ELModel

LSTM + Switch Transformer ensemble with masked mean pooling that divides by the **real sequence length** (not `max_flows`), correctly handling padded sequences.

---

## References

- CICFlowMeter: https://github.com/ahlashkari/CICFlowMeter
- Stratosphere IPS datasets: https://www.stratosphereips.org/datasets-malware
- Switch Transformers (Fedus et al., 2021): https://arxiv.org/abs/2101.03961

---

## License

This project is for research purposes. Please check the licenses of the source datasets and CICFlowMeter before any commercial use.
>>>>>>> a81a26f (Final fixed)
