"""
Adaptive Padding — defense primitive from Shmatikov & Wang 2006.

Inserts dummy packets based on the distribution of real inter-arrival
times, hiding traffic bursts and gaps. Each real packet is still sent
at its original timestamp (zero added latency for real packets).

Used as the first stage of the paper's defense (Section 7, Figure 6).
"""

import numpy as np


def compute_iat_distribution(traces_raw, direction=None, n_bins=100):
    """
    Compute empirical inter-arrival time distribution from raw traces.

    Parameters
    ----------
    traces_raw : list of list[tuple(time, size, direction)]
        Raw traces with timing info.
    direction : float or None
        If +1.0 or -1.0, compute IAT only for that direction.
    n_bins : int
        Number of histogram bins.

    Returns
    -------
    bin_edges : np.ndarray
    probs     : np.ndarray   (probability for each bin)
    """
    iats = []
    for trace in traces_raw:
        filtered = trace
        if direction is not None:
            filtered = [p for p in trace if p[2] == direction]
        for i in range(1, len(filtered)):
            dt = filtered[i][0] - filtered[i - 1][0]
            if dt > 0:
                iats.append(dt)

    if not iats:
        return np.array([0.0, 1.0]), np.array([1.0])

    iats = np.array(iats)
    counts, bin_edges = np.histogram(iats, bins=n_bins, density=False)
    probs = counts / counts.sum()
    return bin_edges, probs


def sample_iat(bin_edges, probs, rng):
    """Sample an inter-arrival time from the empirical distribution."""
    bin_idx = rng.choice(len(probs), p=probs)
    low, high = bin_edges[bin_idx], bin_edges[bin_idx + 1]
    return rng.uniform(low, high)


def adaptive_padding(trace_tuples, iat_dist, size_dist, rng):
    """
    Apply adaptive padding to a single trace.

    Inserts dummy packets between real packets to fill traffic gaps
    based on the empirical IAT distribution.

    Parameters
    ----------
    trace_tuples : list of (time, size, direction)
        The original trace with timing info.
    iat_dist : tuple (bin_edges, probs)
        Empirical IAT distribution for dummy insertion.
    size_dist : tuple (bin_edges, probs)
        Empirical packet-size distribution for dummy packet sizes.
    rng : np.random.RandomState

    Returns
    -------
    padded_trace : list of (time, size, direction, is_dummy)
    """
    if not trace_tuples:
        return []

    iat_edges, iat_probs = iat_dist
    size_edges, size_probs = size_dist

    padded = []
    for i, pkt in enumerate(trace_tuples):
        padded.append((*pkt, False))  # real packet

        if i < len(trace_tuples) - 1:
            gap = trace_tuples[i + 1][0] - pkt[0]
            cursor = pkt[0]
            while True:
                next_iat = sample_iat(iat_edges, iat_probs, rng)
                cursor += next_iat
                if cursor >= trace_tuples[i + 1][0]:
                    break
                # Insert dummy packet
                dummy_size = sample_iat(size_edges, size_probs, rng)
                dummy_dir = rng.choice([-1.0, 1.0])
                padded.append((cursor, abs(dummy_size), dummy_dir, True))

    return padded


def compute_size_distribution(traces_raw, n_bins=50):
    """Compute empirical packet-size distribution."""
    sizes = []
    for trace in traces_raw:
        for _, sz, _ in trace:
            sizes.append(abs(sz))
    if not sizes:
        return np.array([0.0, 1500.0]), np.array([1.0])
    sizes = np.array(sizes)
    counts, bin_edges = np.histogram(sizes, bins=n_bins, density=False)
    probs = counts / counts.sum()
    return bin_edges, probs


def extend_to_power_of_two(trace_tuples, iat_dist, size_dist, rng):
    """
    Extend trace length to the next power of 2 by appending dummy
    packets (paper Section 7: m' = 2^a where 2^{a-1} < m <= 2^a).
    """
    m = len(trace_tuples)
    if m == 0:
        return trace_tuples
    a = int(np.ceil(np.log2(max(m, 1))))
    target = 2 ** a

    iat_edges, iat_probs = iat_dist
    size_edges, size_probs = size_dist

    last_time = trace_tuples[-1][0] if trace_tuples else 0.0
    cursor = last_time

    while len(trace_tuples) < target:
        cursor += sample_iat(iat_edges, iat_probs, rng)
        dummy_size = sample_iat(size_edges, size_probs, rng)
        dummy_dir = rng.choice([-1.0, 1.0])
        trace_tuples.append((cursor, abs(dummy_size), dummy_dir, True))

    return trace_tuples
