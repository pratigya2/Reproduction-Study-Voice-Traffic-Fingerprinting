"""
Data loading, feature extraction, and preprocessing utilities.

Handles the CSV-based traffic trace datasets (Amazon Echo & Google Home):
  - Raw trace loading from CSV files
  - Numeric and binary feature representations
  - StandardScaler normalization
  - K-fold cross-validation splitting (64/16/20 train/val/test)
  - Synthetic data generation for pipeline testing
"""

from utils.data_utils import (
    load_trace,
    load_dataset,
    traces_to_numeric,
    traces_to_binary,
    normalize_features,
    get_kfold_splits,
    prepare_data,
    generate_synthetic_dataset,
)

__all__ = [
    "load_trace",
    "load_dataset",
    "traces_to_numeric",
    "traces_to_binary",
    "normalize_features",
    "get_kfold_splits",
    "prepare_data",
    "generate_synthetic_dataset",
]
