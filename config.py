"""
Hyperparameter configuration for reproducing:

    "Fingerprinting Encrypted Voice Traffic on Smart Speakers
     with Deep Learning" — Fu et al., WiSec 2020

All hyperparameters are sourced from Tables 9 and 10 of the paper.
Google Home experiments use the same hyperparameters as Amazon Echo
(paper Section 6.1).

Note
----
The experiments were trained using these exact values.  Do not modify
them unless you intend to re-train from scratch.
"""

from __future__ import annotations

from typing import Any

# Type alias for configuration dictionaries
ModelConfig = dict[str, Any]


# ═══════════════════════════════════════════════════════════════════
# Table 9 — Both Outgoing & Incoming Traffic (Numeric Format)
# ═══════════════════════════════════════════════════════════════════

CNN_CONFIG_BOTH: ModelConfig = {
    "input_dim": 475,
    "num_classes": 100,
    "optimizer": "Adamax",
    "learning_rate": 0.002,
    "decay": 0.13,
    "batch_size": 70,
    "conv_activations": ["tanh", "elu", "elu", "selu"],
    "dense_activation": "selu",
    "dropout": [0.1, 0.3, 0.1, 0.0],
    "dense_size": 180,
    "dense2_size": 150,
    "dense2_activation": "selu",
    "conv_filters": [128, 128, 64, 256],
    "filter_sizes": [7, 19, 13, 23],
    "pool_sizes": [1, 1, 1, 1],
    "epochs": 500,
    "early_stop_patience": 6,
}

LSTM_CONFIG_BOTH: ModelConfig = {
    "input_dim": 350,
    "num_classes": 100,
    "optimizer": "Adamax",
    "learning_rate": 0.002,
    "decay": 0.1,
    "batch_size": 130,
    "lstm_activations": ["tanh", "tanh", "tanh", "tanh", "tanh"],
    "recurrent_activation": "hard_sigmoid",
    "dense_activation": "selu",
    "dropout": [0.4, 0.1, 0.1, 0.3, 0.5],
    "dense_size": 70,
    "lstm_layer_sizes": [210, 190, 190, 190, 70],
    "epochs": 500,
    "early_stop_patience": 10,
}

SAE_CONFIG_BOTH: ModelConfig = {
    "input_dim": 375,
    "num_classes": 100,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "decay": 0.30,
    "batch_size": 110,
    "ae_batch_size": 110,
    "sae_activations": ["elu", "tanh", "selu", "elu", "softsign"],
    "dense_activation": "tanh",
    "dropout": [0.2, 0.0, 0.0, 0.3],
    "dense_size": 130,
    "encoder_layer_sizes": [330, 260, 330, 280, 250],
    "decoder_output_activation": "elu",
    "epochs": 500,
    "ae_epochs": 500,
    "early_stop_patience": 6,
}


# ═══════════════════════════════════════════════════════════════════
# Table 10 — Incoming Traffic Only (Numeric Format)
# ═══════════════════════════════════════════════════════════════════

CNN_CONFIG_INCOMING: ModelConfig = {
    "input_dim": 450,
    "num_classes": 100,
    "optimizer": "Adam",
    "learning_rate": 0.002,
    "decay": 0.50,
    "batch_size": 150,
    "conv_activations": ["tanh", "selu", "elu", "selu"],
    "dense_activation": "selu",
    "dropout": [0.2, 0.1, 0.4, 0.5],
    "dense_size": 140,
    "dense2_size": 170,
    "dense2_activation": "elu",
    "conv_filters": [256, 32, 128, 32],
    "filter_sizes": [9, 9, 11, 15],
    "pool_sizes": [3, 2, 1, 2],
    "epochs": 500,
    "early_stop_patience": 6,
}

LSTM_CONFIG_INCOMING: ModelConfig = {
    "input_dim": 300,
    "num_classes": 100,
    "optimizer": "Adamax",
    "learning_rate": 0.002,
    "decay": 0.20,
    "batch_size": 256,
    "lstm_activations": ["tanh", "tanh", "tanh", "tanh", "tanh"],
    "recurrent_activation": "sigmoid",
    "dense_activation": "selu",
    "dropout": [0.1, 0.0, 0.1, 0.0, 0.1, 0.5],
    "dense_size": 150,
    "lstm_layer_sizes": [170, 290, 170, 90, 250],
    "epochs": 500,
    "early_stop_patience": 10,
}

SAE_CONFIG_INCOMING: ModelConfig = {
    "input_dim": 350,
    "num_classes": 100,
    "optimizer": "Adadelta",
    "learning_rate": 0.1,
    "decay": 0.3,
    "batch_size": 130,
    "ae_batch_size": 50,
    "sae_activations": ["elu", "selu", "selu", "softsign", "tanh"],
    "dense_activation": "elu",
    "dropout": [0.1, 0.0, 0.0, 0.0],
    "dense_size": 160,
    "encoder_layer_sizes": [330, 290, 270, 250, 220],
    "decoder_output_activation": "tanh",
    "epochs": 500,
    "ae_epochs": 500,
    "early_stop_patience": 6,
}


# ═══════════════════════════════════════════════════════════════════
# Google Home — Same Hyperparameters as Amazon Echo (Section 6.1)
#   Both traffic:    CNN ~ 99.22%, LSTM ~ 98.62%, SAE ~ 92.34%
#   Incoming only:   CNN ~ 88.50%, LSTM ~ 92.24%, SAE ~ 81.57%
# ═══════════════════════════════════════════════════════════════════

GH_CNN_CONFIG_BOTH: ModelConfig = {**CNN_CONFIG_BOTH}
GH_LSTM_CONFIG_BOTH: ModelConfig = {**LSTM_CONFIG_BOTH}
GH_SAE_CONFIG_BOTH: ModelConfig = {**SAE_CONFIG_BOTH}

GH_CNN_CONFIG_INCOMING: ModelConfig = {**CNN_CONFIG_INCOMING}
GH_LSTM_CONFIG_INCOMING: ModelConfig = {**LSTM_CONFIG_INCOMING}
GH_SAE_CONFIG_INCOMING: ModelConfig = {**SAE_CONFIG_INCOMING}


# ═══════════════════════════════════════════════════════════════════
# Ensemble Weights (Section 6.1)
# ═══════════════════════════════════════════════════════════════════

ENSEMBLE_WEIGHTS: dict[str, float] = {
    "cnn": 0.35,
    "lstm": 0.35,
    "sae": 0.30,
}


# ═══════════════════════════════════════════════════════════════════
# Defense Parameters (Sections 7 & 8)
# ═══════════════════════════════════════════════════════════════════

DEFENSE_EPSILONS: list[float] = [0.005, 0.05, 0.5, 5.0]
DEFENSE_SENSITIVITY: float = 1500.0  # MTU-based max packet size


# ═══════════════════════════════════════════════════════════════════
# General Training Settings
# ═══════════════════════════════════════════════════════════════════

NUM_FOLDS: int = 5
RANDOM_SEED: int = 42


# ═══════════════════════════════════════════════════════════════════
# Dataset Paths (defaults — override via CLI)
# ═══════════════════════════════════════════════════════════════════

AMAZON_ECHO_CLOSED: str = "data/amazon_alexa/closed_world/gamma_100/gamma"
AMAZON_ECHO_OPEN: str = "data/amazon_alexa/open_world/open_world"
GOOGLE_HOME_CLOSED: str = "data/google_home/closed_world/gamma_100/gamma"

DATASET_URLS: dict[str, str] = {
    "amazon_echo": (
        "https://mailuc-my.sharepoint.com/:f:/g/personal/"
        "wang2ba_ucmail_uc_edu/IgCrZIQyqbpMRZg4KSaULCY3AWpJpMaE52"
        "qtz2GCytf_ewY?e=rb45zl"
    ),
    "google_home": (
        "https://mailuc-my.sharepoint.com/:f:/g/personal/"
        "wang2ba_ucmail_uc_edu/IgDjZGjqr-rISLfEBLrnS5MjAchx8DfGov"
        "nVq9Ow3inu6nM?e=z7mxYF"
    ),
}
