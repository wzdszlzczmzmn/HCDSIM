"""Initialization and validation of haplotype-specific copy numbers."""

import numpy as np

MAX_INT32_CN = int(np.iinfo(np.int32).max)


def _check_bin_count(n_bins: int) -> None:
    if type(n_bins) is not int or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")


def initialize_normal_cn(n_bins: int) -> np.ndarray:
    """Return an independent diploid int32 state in maternal, paternal order."""
    _check_bin_count(n_bins)
    return np.ones((n_bins, 2), dtype=np.int32)


def validate_cn_state(cn: np.ndarray, n_bins: int, max_cna_value: int) -> None:
    """Check shape, dtype, signs and per-bin total CN without changing the state."""
    _check_bin_count(n_bins)
    if type(max_cna_value) is not int or not 2 <= max_cna_value <= MAX_INT32_CN:
        raise ValueError(f"max_cna_value must be an integer in [2, {MAX_INT32_CN}]")
    if not isinstance(cn, np.ndarray) or np.ma.isMaskedArray(cn):
        raise TypeError("CN state must be an unmasked NumPy array")
    if cn.shape != (n_bins, 2):
        raise ValueError(f"CN state must have shape ({n_bins}, 2), got {cn.shape}")
    if cn.dtype != np.int32:
        raise ValueError(f"CN state must have dtype int32, got {cn.dtype}")
    if np.any(cn < 0):
        raise ValueError("CN state must contain only non-negative copy numbers")
    if np.any(cn.sum(axis=1, dtype=np.int64) > max_cna_value):
        raise ValueError(f"Total CN in each bin must be at most {max_cna_value}")
