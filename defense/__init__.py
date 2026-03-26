"""
Traffic obfuscation defenses from the paper (Sections 7 & 8).

Implements a two-stage defense pipeline:
  1. Adaptive Padding — inserts dummy packets to hide traffic bursts/gaps
  2. d*-privacy — adds Laplace noise to obfuscate packet sizes

Used to reproduce Table 7 (defense evaluation) and Figure 7
(accuracy vs. privacy parameter epsilon).
"""

from defense.adaptive_padding import (
    adaptive_padding,
    compute_iat_distribution,
    compute_size_distribution,
    extend_to_power_of_two,
)
from defense.d_star_privacy import (
    d_star_privacy_noise,
    obfuscate_packet_size,
    obfuscate_trace,
)
from defense.defense_pipeline import (
    apply_defense,
    generate_obfuscated_dataset,
)

__all__ = [
    "adaptive_padding",
    "compute_iat_distribution",
    "compute_size_distribution",
    "extend_to_power_of_two",
    "d_star_privacy_noise",
    "obfuscate_packet_size",
    "obfuscate_trace",
    "apply_defense",
    "generate_obfuscated_dataset",
]
