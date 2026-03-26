# Voice Command Fingerprinting — Paper Reproduction

Reproduction of **"Fingerprinting Encrypted Voice Traffic on Smart Speakers with Deep Learning"** (WiSec 2020, Wang et al.) on the **Google Home** dataset.

> **Paper:** Wang, C., Kennedy, S., Li, H., Hudson, K., Atluri, G., Wei, X., Sun, W., & Wang, B. (2020). *Fingerprinting Encrypted Voice Traffic on Smart Speakers with Deep Learning.* In WiSec '20. ACM. [doi:10.1145/3395351.3399357](https://doi.org/10.1145/3395351.3399357)

---

## Overview

This project reproduces the closed-world voice command fingerprinting attack on the Google Home dataset using three deep learning architectures:

| Model | Description |
|-------|-------------|
| **CNN** | 4-layer Convolutional Neural Network (Paper Figure 8) |
| **LSTM** | 5-layer Stacked Long Short-Term Memory (Paper Figure 10) |
| **SAE** | Stacked Autoencoder with classifier fine-tuning (Paper Figure 9) |

Each model is trained with **5-fold stratified cross-validation** (64% train / 16% val / 20% test) on two traffic representations:
- **Both traffic** (outgoing + incoming): Numeric and Binary formats
- **Incoming traffic only**: Numeric and Binary formats

---

## Key Results

<p align="center">
  <img src="figures/fig_hero_accuracy_comparison.png" alt="Accuracy Comparison: Reproduced vs Paper" width="720"/>
</p>
<p align="center"><em>Figure: Side-by-side accuracy comparison — reproduced values vs. original paper across all experiment configurations.</em></p>

### Both Outgoing & Incoming Traffic (Table 2 Reproduction)

| Model | Format | Reproduced Accuracy | Paper Accuracy | Difference |
|-------|--------|:-------------------:|:--------------:|:----------:|
| CNN   | Numeric | **99.05%** | 99.22% | −0.17% |
| LSTM  | Numeric | **97.94%** | 98.62% | −0.68% |
| SAE   | Numeric | **91.17%** | 92.34% | −1.17% |
| CNN   | Binary  | **95.53%** | 95.17% | +0.36% |
| LSTM  | Binary  | **96.28%** | 96.90% | −0.62% |
| SAE   | Binary  | **91.61%** | 90.20% | +1.41% |

### Incoming Traffic Only (Table 4 Reproduction)

| Model | Format | Reproduced Accuracy | Paper Accuracy | Difference |
|-------|--------|:-------------------:|:--------------:|:----------:|
| CNN   | Numeric | **87.92%** | 88.50% | −0.58% |
| LSTM  | Numeric | **2.02%** | 92.24% | −90.22%* |
| SAE   | Numeric | **34.67%** | 81.57% | −46.90%* |
| CNN   | Binary  | **8.89%** | 8.90% | −0.01% |

*\*LSTM and SAE incoming numeric results diverge significantly — see [Reproduction Study](REPRODUCTION_STUDY.md) for analysis.*

### Comparison Summary

<p align="center">
  <img src="figures/section7/fig_7_comparison_table.png" alt="Comparison Summary Table" width="700"/>
</p>
<p align="center"><em>Figure: Full comparison table — reproduced accuracy vs. paper targets with match status for each experiment.</em></p>

---

## Training Curves

<p align="center">
  <img src="figures/section6/fig_6_1_curves_combined_gh_both_numeric.png" alt="Training Curves — Both Numeric" width="750"/>
</p>
<p align="center"><em>Figure: Training curves (accuracy & loss) across all 5 folds for the best-performing configuration (Both traffic, Numeric format). All three models converge reliably.</em></p>

### Cross-Validation Stability

<p align="center">
  <img src="figures/section6/fig_6_1_boxplot_gh_both_numeric.png" alt="Fold Accuracy Boxplots" width="600"/>
</p>
<p align="center"><em>Figure: Per-fold accuracy distribution for Both traffic, Numeric format — low variance indicates stable training.</em></p>

---

## Accuracy Deviation from Paper

<p align="center">
  <img src="figures/appendix/fig_app_delta_chart.png" alt="Accuracy Delta Chart" width="650"/>
</p>
<p align="center"><em>Figure: Deviation (Δ%) from the paper's reported accuracy for each experiment. Green bars indicate experiments within ±2% of the paper; red bars indicate large discrepancies (LSTM/SAE incoming-only).</em></p>

---

## Project Structure

```
voice_fingerprint/
├── main.py                     # Entry point — train/evaluate models
├── config.py                   # Hyperparameters (Paper Tables 9 & 10)
├── trainer.py                  # Training pipeline with 5-fold CV
├── inference.py                # Run inference with saved models
├── analysis.py                 # Per-category analysis, data-size impact
├── plot_results.py             # Generate paper figures from results
├── generate_report_figures.py  # Comprehensive figure generation (41 figs)
├── models/
│   ├── cnn.py                  # CNN architecture (Paper Figure 8)
│   ├── lstm.py                 # LSTM architecture (Paper Figure 10)
│   ├── sae.py                  # SAE architecture (Paper Figure 9)
│   └── ensemble.py             # Averaging & Weighted ensemble
├── defense/
│   ├── adaptive_padding.py     # Adaptive padding defense
│   ├── d_star_privacy.py       # d*-privacy mechanism
│   └── defense_pipeline.py     # Defense evaluation pipeline
├── utils/
│   └── data_utils.py           # Dataset loading, formatting, CV splits
├── results/                    # Training results & saved models
│   ├── gh_both_numeric/        # Both traffic, numeric format
│   ├── gh_both_binary/         # Both traffic, binary format
│   ├── gh_incoming_numeric/    # Incoming traffic, numeric format
│   └── gh_incoming_binary/     # Incoming traffic, binary format
├── figures/                    # Generated figures for report (41 PNGs)
│   ├── section5/               # Methodology figures (4)
│   ├── section6/               # Results & analysis figures (26)
│   ├── section7/               # Comparison table (1)
│   ├── section8/               # Challenges & hardware figures (2)
│   └── appendix/               # Supplementary figures (7)
├── requirements.txt            # Python dependencies
|-- document.pdf                # Reproduction study document
└── README.md                   # This file
```

---

## Setup

### Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 3050 6GB and RTX 3090 Ti 24GB)
- ~16 GB disk space for the Google Home dataset

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd voice_fingerprint

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dataset

Download the Google Home dataset from the authors' link, then extract to:
```
data/google_home/closed_world/gamma_100/gamma/
```

The dataset contains **149,745 encrypted traffic traces** across **98 voice command classes**.

<p align="center">
  <img src="figures/section5/fig_5_1_dataset_statistics.png" alt="Dataset Statistics" width="600"/>
</p>
<p align="center"><em>Figure: Google Home dataset statistics — class distribution and trace length summary.</em></p>

---

## Usage

### Training

```bash
# Train all models on both traffic (numeric format):
python main.py \
  --closed_world_dir data/google_home/closed_world/gamma_100/gamma \
  --dataset google_home --traffic both --format numeric --model all

# Train a single model on incoming traffic:
python main.py \
  --closed_world_dir data/google_home/closed_world/gamma_100/gamma \
  --dataset google_home --traffic incoming --format numeric --model cnn

# Resume training from a specific fold:
python main.py \
  --closed_world_dir data/google_home/closed_world/gamma_100/gamma \
  --dataset google_home --traffic both --format numeric --model lstm \
  --resume_fold 3
```

### Run All Experiments

```bash
# Run the full experiment pipeline:
bash run_all_experiments.sh
```

---

## Hardware

Training was performed across two machines:

| Machine | GPU | VRAM | OS | TensorFlow | Experiments |
|---------|-----|------|----|------------|-------------|
| Laptop | RTX 3050 | 6 GB | Ubuntu 22.04 | 2.12 / Keras 3 | Both numeric (CNN, LSTM, SAE), Both binary (CNN, LSTM) |
| Server | RTX 3090 Ti | 24 GB | Windows 11 | 2.10 / Keras 2.10 | Incoming numeric (all), Both binary (SAE), Incoming binary (CNN) |

<p align="center">
  <img src="figures/section8/fig_8_1_hardware_comparison.png" alt="Hardware Comparison" width="600"/>
</p>
<p align="center"><em>Figure: Hardware setup comparison — reproduction environment vs. original paper.</em></p>

---

## Citation

```bibtex
@inproceedings{wang2020fingerprinting,
  title={Fingerprinting Encrypted Voice Traffic on Smart Speakers with Deep Learning},
  author={Wang, Chenggang and Kennedy, Sean and Li, Haipeng and Hudson, King and Atluri, Gowtham and Wei, Xuetao and Sun, Wenhai and Wang, Boyang},
  booktitle={13th ACM Conference on Security and Privacy in Wireless and Mobile Networks (WiSec '20)},
  year={2020},
  publisher={ACM},
  doi={10.1145/3395351.3399357}
}
```

---

## License

This code is for academic research and educational purposes only.
