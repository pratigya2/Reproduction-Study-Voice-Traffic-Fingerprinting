"""
Deep learning models for encrypted voice traffic fingerprinting.

Architectures from the paper (Figures 9–11):
  - CNN:  4-block 1-D Convolutional Neural Network
  - LSTM: 5-layer Stacked Long Short-Term Memory
  - SAE:  Stacked Autoencoder with pre-training + classifier fine-tuning
  - Ensemble: Averaging and Weighted ensemble of CNN, LSTM, SAE
"""

from models.cnn import build_cnn
from models.lstm import build_lstm
from models.sae import build_autoencoder, build_sae_classifier
from models.ensemble import averaging_ensemble, weighted_ensemble

__all__ = [
    "build_cnn",
    "build_lstm",
    "build_autoencoder",
    "build_sae_classifier",
    "averaging_ensemble",
    "weighted_ensemble",
]
