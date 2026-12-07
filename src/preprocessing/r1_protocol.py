"""Historical split rules for the frozen R1 benchmark."""

import numpy as np

R1_ULB_PROTOCOL = "r1-ulb-chronological-60-20-20-v1"
SPARKOV_VALIDATION_MONTHS = 3


def ulb_cuts(times):
    """Preserve the audited KAN-4 cuts and keep equal clocks in the later window."""
    n = len(times)
    if not n or times[0] < 0 or np.any(times[1:] < times[:-1]):
        raise ValueError("ULB requires nonnegative sorted timestamps")
    train, valid = (
        int(np.searchsorted(times, times[n * pct // 100])) for pct in (60, 80)
    )
    if not 0 < train < valid < n:
        raise ValueError("ULB needs distinct, nonempty chronological windows")
    return train, valid


def fraction_cuts(times, fractions):
    # Chọn các điểm chia gần nhất giữa các dấu thời gian riêng biệt.
    boundaries = np.flatnonzero(times[:-1] != times[1:]) + 1
    if len(boundaries) < len(fractions):
        raise ValueError(f"Need {len(fractions) + 1} distinct timestamps")

    cuts = []
    first_available = 0
    for index, fraction in enumerate(fractions):
        remaining_cuts = len(fractions) - index - 1
        candidates = boundaries[first_available : len(boundaries) - remaining_cuts]
        nearest = int(np.abs(candidates - len(times) * fraction).argmin())
        cuts.append(int(candidates[nearest]))
        first_available += nearest + 1
    return tuple(cuts)
