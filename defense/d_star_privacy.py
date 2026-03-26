"""
d*-privacy — differential privacy mechanism for time-series data.

Implements the d*-privacy mechanism from Xiao et al. (CCS 2015):
  "Mitigating Storage Side Channels Using Statistical Privacy Mechanisms"

Applied per-packet to obfuscate packet sizes. With d*-privacy, the
obfuscated outputs of two identical-length sequences with a distance
of d are indistinguishable.

This is used as the second stage of the paper's defense (Section 7).
"""

import numpy as np


def d_star_privacy_noise(epsilon, sensitivity=1.0, rng=None):
    """
    Generate noise from the Laplace mechanism used by d*-privacy.

    noise ~ Laplace(0, sensitivity / epsilon)

    Parameters
    ----------
    epsilon : float
        Privacy parameter. Smaller = more privacy (more noise).
    sensitivity : float
        Sensitivity of the query (default 1.0 for packet sizes).
    rng : np.random.RandomState or None

    Returns
    -------
    float — noise value
    """
    if rng is None:
        rng = np.random.RandomState()
    scale = sensitivity / epsilon
    return rng.laplace(0, scale)


def obfuscate_packet_size(size, epsilon, sensitivity=1500.0, rng=None):
    """
    Add d*-privacy noise to a packet size.

    If noise is positive → additional dummy data is added to increase size.
    If noise is negative → packet size is reduced, excess buffered.

    Parameters
    ----------
    size : float
        Original packet size (positive).
    epsilon : float
        Privacy parameter.
    sensitivity : float
        Max packet size (default 1500 bytes for MTU).
    rng : np.random.RandomState

    Returns
    -------
    obfuscated_size : float
        New packet size (always >= 1).
    buffered : float
        Amount of data to buffer (sent with next packet). Always >= 0.
    """
    if rng is None:
        rng = np.random.RandomState()

    noise = d_star_privacy_noise(epsilon, sensitivity, rng)
    new_size = size + noise

    buffered = 0.0
    if new_size < 1:
        buffered = abs(new_size) + 1
        new_size = 1.0

    return new_size, buffered


def obfuscate_trace(trace_tuples, epsilon, sensitivity=1500.0, rng=None):
    """
    Apply d*-privacy to an entire trace (packet-level obfuscation).

    Implements the buffer mechanism from Section 7:
    - If noise is positive → packet size increases
    - If noise is negative → packet size reduces, excess is buffered
    - Buffered data is prepended to subsequent packets

    Parameters
    ----------
    trace_tuples : list of (time, size, direction[, is_dummy])
        Trace with timing info (after adaptive padding if applied).
    epsilon : float
        Privacy parameter.
    sensitivity : float
        Max packet size.
    rng : np.random.RandomState

    Returns
    -------
    obfuscated : list of (time, size, direction)
    latency_per_packet : list of float
        Milliseconds of latency added per packet due to buffering.
    """
    if rng is None:
        rng = np.random.RandomState()

    obfuscated = []
    buffer_queue = 0.0
    latency_per_packet = []

    for pkt in trace_tuples:
        t, sz, d = pkt[0], abs(pkt[1]), pkt[2]

        # Add buffered data to current packet
        effective_size = sz + buffer_queue
        buffer_queue = 0.0

        # Apply d*-privacy noise
        noise = d_star_privacy_noise(epsilon, sensitivity, rng)
        new_size = effective_size + noise

        latency = 0.0
        if new_size < 1:
            buffer_queue = abs(new_size) + 1
            new_size = 1.0
            # Latency: time until buffer is cleared (approximated)
            latency = buffer_queue * 0.001  # rough ms estimate
        else:
            new_size = max(1.0, new_size)

        obfuscated.append((t, new_size, d))
        latency_per_packet.append(latency)

    return obfuscated, latency_per_packet
