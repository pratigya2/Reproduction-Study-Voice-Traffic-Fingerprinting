"""
Ensemble methods — Averaging Ensemble (AE) and Weighted Ensemble (WE)
as described in Section 6.1 of the paper.

AE: Simple average of softmax predictions from CNN, LSTM, SAE.
WE: Weighted average using normalized validation accuracies.
    Paper weights: CNN=0.35, LSTM=0.35, SAE=0.30.
"""

import numpy as np


def averaging_ensemble(predictions_list):
    """
    Average the softmax predictions from multiple models.

    Parameters
    ----------
    predictions_list : list of np.ndarray
        Each element is shape (n_samples, n_classes).

    Returns
    -------
    np.ndarray  — predicted class indices, shape (n_samples,)
    """
    avg = np.mean(predictions_list, axis=0)
    return np.argmax(avg, axis=1)


def weighted_ensemble(predictions_list, weights):
    """
    Weighted average of softmax predictions.

    Parameters
    ----------
    predictions_list : list of np.ndarray
        [cnn_preds, lstm_preds, sae_preds], each (n_samples, n_classes).
    weights : list of float
        Normalized weights, e.g. [0.35, 0.35, 0.30].

    Returns
    -------
    np.ndarray  — predicted class indices, shape (n_samples,)
    """
    weighted = np.zeros_like(predictions_list[0])
    for pred, w in zip(predictions_list, weights):
        weighted += w * pred
    return np.argmax(weighted, axis=1)
