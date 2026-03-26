"""
Data loading, feature extraction, and preprocessing utilities.

The Amazon Alexa dataset stores each traffic trace as a CSV file with:
  time, size, direction

Where:
  - size     → packet size in bytes (always positive)
  - direction → +1.0 = outgoing, -1.0 = incoming

Signed packet size = size * direction  (paper's numeric format)

Directory layout expected:
  data/
  └── amazon_alexa/
      ├── closed_world/
      │   └── gamma_100/
      │       └── gamma/
      │           ├── 1/          # class 1 (voice command 1)
      │           │   ├── Question_??_Speaker_N_.csv
      │           │   └── ...
      │           ├── 2/
      │           └── ... 20/
      └── open_world/
          └── open_world/
              ├── 1/
              └── ... 20/
"""

import csv
import os
import numpy as np
from keras.utils import to_categorical


# ── Loading raw traces ────────────────────────────────────────────

def load_trace(filepath):
    """
    Load a single CSV traffic trace → list of signed packet sizes.

    The CSV has columns: time, size, direction
    Signed size = size * direction  (+ve = outgoing, -ve = incoming).
    """
    sizes = []
    with open(filepath, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header row
        for row in reader:
            if len(row) < 3:
                continue
            try:
                size = float(row[1])
                direction = float(row[2])
                sizes.append(size * direction)
            except ValueError:
                continue
    return sizes


def load_dataset(data_dir, traffic_mode="both"):
    """
    Load all traces from a dataset directory.

    Class label = voice command name extracted from each filename.
    Filenames follow the pattern:  <VoiceCommand>_??_<Speaker>_<N>_.csv
    Everything before the first '_??_' is the voice command (class label).

    Parameters
    ----------
    data_dir : str
        Path to dataset root containing numbered sub-folders (1/, 2/, …).
    traffic_mode : str
        "both"     — keep all packets (outgoing + incoming, signed sizes)
        "incoming" — keep only incoming packets (negative signed sizes)

    Returns
    -------
    traces : list of list[float]
        Raw signed packet-size sequences.
    labels : np.ndarray
        Integer class labels (0-indexed, sorted alphabetically by command).
    """
    # ── First pass: collect all (filepath, question_name) pairs ──────────
    file_entries = []
    folders = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        for fname in sorted(f for f in os.listdir(folder_path) if f.endswith(".csv")):
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath):
                continue
            # Support multiple separator patterns: _??_, _Q___Q__Q__, __Q__Q__
            # (Windows filesystem sanitizes '?' to 'Q' variants)
            if "_Q___Q__Q__" in fname:
                question = fname.split("_Q___Q__Q__")[0]
            elif "__Q__Q__" in fname:
                question = fname.split("__Q__Q__")[0]
            elif "_??_" in fname:
                question = fname.split("_??_")[0]
            else:
                # Fallback: remove trailing numbers and .csv
                question = fname.rsplit("_", 1)[0].replace(".csv", "")
            file_entries.append((fpath, question))

    # ── Build a stable sorted label map (alphabetical) ───────────────────
    unique_questions = sorted(set(q for _, q in file_entries))
    label_map = {q: i for i, q in enumerate(unique_questions)}

    # ── Second pass: load traces ──────────────────────────────────────────
    traces, labels = [], []
    for fpath, question in file_entries:
        trace = load_trace(fpath)
        if not trace:
            continue
        if traffic_mode == "incoming":
            trace = [p for p in trace if p < 0]
        traces.append(trace)
        labels.append(label_map[question])

    return traces, np.array(labels)


# ── Numeric format conversion ─────────────────────────────────────

def traces_to_numeric(traces, max_len):
    """
    Convert raw traces to fixed-length numeric representation.

    Each trace is padded/truncated to `max_len`. Values are the raw
    signed packet sizes (the paper's "numeric format").

    Parameters
    ----------
    traces : list of list[int]
    max_len : int
        Fixed sequence length (= input_dim from config).

    Returns
    -------
    np.ndarray  shape (n_samples, max_len)
    """
    n = len(traces)
    X = np.zeros((n, max_len), dtype=np.float32)
    for i, trace in enumerate(traces):
        length = min(len(trace), max_len)
        X[i, :length] = trace[:length]
    return X


def traces_to_binary(traces, max_len):
    """
    Convert raw traces to fixed-length binary representation.

    Each packet is encoded as +1 (outgoing) or -1 (incoming).
    """
    n = len(traces)
    X = np.zeros((n, max_len), dtype=np.float32)
    for i, trace in enumerate(traces):
        length = min(len(trace), max_len)
        for j in range(length):
            X[i, j] = 1.0 if trace[j] > 0 else -1.0
    return X


# ── Normalization ─────────────────────────────────────────────────

def normalize_features(X, method="standard"):
    """
    Normalize features.

    The original paper code uses sklearn.preprocessing.scale()
    (StandardScaler: zero mean, unit variance) for the numeric format.
    Binary format is NOT normalized in the original code.

    Parameters
    ----------
    X : np.ndarray
    method : str
        'standard' — zero mean, unit variance (matches original code)
        'minmax'   — scale to [0, 1]
    """
    if method == "standard":
        from sklearn.preprocessing import scale
        return scale(X)
    else:
        x_min = X.min()
        x_max = X.max()
        if x_max - x_min == 0:
            return X
        return (X - x_min) / (x_max - x_min)


# ── K-fold splitting ──────────────────────────────────────────────

def get_kfold_splits(X, y, n_splits=5, random_state=42):
    """
    Yield (train_idx, val_idx, test_idx) for each fold.

    Original paper code uses:
      train_test_split(test_size=0.2, random_state=i+44) for each fold
      then validation_split=0.2 inside model.fit() on the 80% train set.
    This gives: 64% train / 16% val / 20% test.

    We replicate this exactly: n_splits random 80/20 splits,
    then further split training into 80/20 for train/val.
    """
    from sklearn.model_selection import train_test_split
    n_samples = len(y)
    all_idx = np.arange(n_samples)

    for i in range(n_splits):
        train_val_idx, test_idx = train_test_split(
            all_idx, test_size=0.2, shuffle=True, random_state=i + 44
        )
        # Further split 80% into train (80%) and val (20%) → 64% / 16%
        # Original code uses validation_split=0.2 in model.fit(),
        # which takes the LAST 20% of training data (after shuffle).
        # We split explicitly to match.
        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.2, shuffle=True, random_state=random_state
        )

        yield train_idx, val_idx, test_idx


# ── Prepare data for each model type ──────────────────────────────

def prepare_data(X, y, model_type="cnn", num_classes=100):
    """
    Reshape and one-hot encode for the given model type.

    CNN/LSTM expect (n, input_dim, 1).
    SAE expects (n, input_dim).
    """
    y_cat = to_categorical(y, num_classes=num_classes)
    if model_type in ("cnn", "lstm"):
        X = X.reshape(X.shape[0], X.shape[1], 1)
    return X, y_cat


# ── Generate synthetic data for testing ───────────────────────────

def generate_synthetic_dataset(num_classes=100, traces_per_class=100,
                               max_len=475, seed=42):
    """
    Generate synthetic traffic traces for testing the pipeline
    when the real dataset is not available.

    Simulates the paper's data statistics: each class has a unique
    distribution of packet sizes (mean/variance) to create separable
    fingerprints.
    """
    rng = np.random.RandomState(seed)
    traces, labels = [], []

    for cls in range(num_classes):
        # Each class gets a unique base pattern
        base_incoming_mean = -200 - cls * 10
        base_outgoing_mean = 100 + cls * 5
        incoming_ratio = 0.3 + 0.005 * cls  # fraction of incoming pkts
        avg_trace_len = 50 + cls * 3

        for _ in range(traces_per_class):
            trace_len = max(10, int(rng.normal(avg_trace_len, 10)))
            trace = []
            for _ in range(trace_len):
                if rng.rand() < incoming_ratio:
                    pkt = int(rng.normal(base_incoming_mean, 50))
                    pkt = min(-1, pkt)
                else:
                    pkt = int(rng.normal(base_outgoing_mean, 30))
                    pkt = max(1, pkt)
                trace.append(pkt)
            traces.append(trace)
            labels.append(cls)

    return traces, np.array(labels)
