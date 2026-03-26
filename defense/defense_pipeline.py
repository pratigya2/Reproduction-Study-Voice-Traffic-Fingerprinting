"""
Defense pipeline — combines adaptive padding + d*-privacy to obfuscate
encrypted traffic traces, reproducing Section 7 & 8 of the paper.

Defense flow (Figure 6):
  1. Adaptive padding: insert dummy packets to hide bursts/gaps
  2. Random dummy packet sizes (from empirical distribution)
  3. Extend trace to next power of 2
  4. d*-privacy: add noise to obfuscate packet sizes per-packet

Evaluation (Table 7):
  Case 1: Train on original, test on obfuscated
  Case 2: Train on obfuscated, test on obfuscated (adaptive attacker)
"""

import os
import csv
import numpy as np

from defense.adaptive_padding import (
    compute_iat_distribution, compute_size_distribution,
    adaptive_padding, extend_to_power_of_two,
)
from defense.d_star_privacy import obfuscate_trace


# ── Raw trace loading (with timing) ─────────────────────────────

def load_raw_trace(filepath):
    """
    Load a single CSV trace including timestamps.

    Returns list of (time, size, direction) tuples.
    """
    tuples = []
    with open(filepath, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) < 3:
                continue
            try:
                t = float(row[0])
                size = float(row[1])
                direction = float(row[2])
                tuples.append((t, size, direction))
            except ValueError:
                continue
    return tuples


def load_raw_dataset(data_dir, max_files=None):
    """
    Load all raw traces (with timing) from a dataset directory.

    Returns
    -------
    raw_traces : list of list[(time, size, direction)]
    labels : list of str  (voice command names)
    filepaths : list of str
    """
    raw_traces = []
    labels = []
    filepaths = []
    count = 0

    folders = sorted(
        [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))],
        key=lambda x: int(x) if x.isdigit() else x,
    )
    for folder in folders:
        folder_path = os.path.join(data_dir, folder)
        for fname in sorted(f for f in os.listdir(folder_path) if f.endswith(".csv")):
            if max_files is not None and count >= max_files:
                return raw_traces, labels, filepaths
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath):
                continue
            question = fname.split("_??_")[0] if "_??_" in fname else fname
            trace = load_raw_trace(fpath)
            if trace:
                raw_traces.append(trace)
                labels.append(question)
                filepaths.append(fpath)
                count += 1

    return raw_traces, labels, filepaths


# ── Full defense pipeline ────────────────────────────────────────

def apply_defense(raw_traces, epsilon=0.005, sensitivity=1500.0, seed=42):
    """
    Apply the full defense pipeline to a list of raw traces.

    Parameters
    ----------
    raw_traces : list of list[(time, size, direction)]
    epsilon : float
        d*-privacy parameter (smaller = more noise/privacy).
        Paper uses 0.005 for strongest defense.
    sensitivity : float
        Max packet size for d*-privacy noise.
    seed : int

    Returns
    -------
    obfuscated_traces : list of list[float]
        Signed packet sizes (size * direction) after defense.
    stats : dict
        Latency and bandwidth statistics.
    """
    rng = np.random.RandomState(seed)

    # Compute empirical distributions from the dataset
    iat_dist = compute_iat_distribution(raw_traces)
    size_dist = compute_size_distribution(raw_traces)

    obfuscated_traces = []
    all_latency = []
    all_bandwidth_overhead = []

    for trace in raw_traces:
        original_bytes = sum(abs(p[1]) for p in trace)
        original_count = len(trace)

        # Step 1: Adaptive padding (insert dummy packets)
        padded = adaptive_padding(trace, iat_dist, size_dist, rng)

        # Step 2: Extend to next power of 2
        padded = extend_to_power_of_two(padded, iat_dist, size_dist, rng)

        # Convert padded back to (time, size, direction) format
        padded_plain = [(p[0], p[1], p[2]) for p in padded]

        # Step 3: d*-privacy noise on packet sizes
        obf, latencies = obfuscate_trace(
            padded_plain, epsilon, sensitivity, rng
        )

        # Convert to signed packet sizes
        signed = [sz * d for (_, sz, d) in obf]
        obfuscated_traces.append(signed)

        # Stats
        obf_bytes = sum(abs(s) for s in signed)
        overhead = obf_bytes - original_bytes
        all_bandwidth_overhead.append(overhead / 1024.0)  # KB
        all_latency.append(latencies)

    # Aggregate stats
    flat_latency = [l for lats in all_latency for l in lats]
    stats = {
        "mean_latency_per_packet_ms": np.mean(flat_latency) if flat_latency else 0,
        "mean_latency_per_trace_ms": np.mean([sum(l) for l in all_latency]) if all_latency else 0,
        "mean_bandwidth_overhead_kb": np.mean(all_bandwidth_overhead) if all_bandwidth_overhead else 0,
    }

    return obfuscated_traces, stats


def generate_obfuscated_dataset(data_dir, epsilon=0.005, traffic_mode="both",
                                sensitivity=1500.0, seed=42, max_files=None):
    """
    Load a dataset, apply the full defense, and return obfuscated traces
    in the same format as data_utils.load_dataset.

    Parameters
    ----------
    data_dir : str
        Path to dataset root.
    epsilon : float
        d*-privacy parameter.
    traffic_mode : str
        "both" or "incoming".
    sensitivity : float
    seed : int
    max_files : int or None

    Returns
    -------
    traces : list of list[float]
        Obfuscated signed packet sizes.
    labels : np.ndarray
        Integer class labels (0-indexed, sorted alphabetically).
    stats : dict
    """
    print(f"[Defense] Loading raw traces from {data_dir}...")
    raw_traces, label_strs, _ = load_raw_dataset(data_dir, max_files=max_files)
    print(f"[Defense] Loaded {len(raw_traces)} raw traces.")

    print(f"[Defense] Applying defense (epsilon={epsilon})...")
    obfuscated, stats = apply_defense(raw_traces, epsilon, sensitivity, seed)

    # Filter by traffic mode
    if traffic_mode == "incoming":
        obfuscated = [[p for p in trace if p < 0] for trace in obfuscated]

    # Build label map
    unique_labels = sorted(set(label_strs))
    label_map = {q: i for i, q in enumerate(unique_labels)}
    labels = np.array([label_map[q] for q in label_strs])

    print(f"[Defense] Done. {len(obfuscated)} obfuscated traces, "
          f"{len(unique_labels)} classes.")
    print(f"[Defense] Stats: {stats}")

    return obfuscated, labels, stats
