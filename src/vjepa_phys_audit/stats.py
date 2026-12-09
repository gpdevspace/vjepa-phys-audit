"""Paired statistical tests: win rates, exact binomial p-values, 95% bootstrap CIs, paired effect sizes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def exact_binomial_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial sign-test p-value for H0: p = 0.5."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    # Sum_{i=0}^{m} C(n, i) * 0.5^n
    tail = sum(math.comb(n, i) for i in range(m + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_comparison(
    alt_scores: np.ndarray,
    ref_scores: np.ndarray,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare paired surprise scores `alt_scores` vs `ref_scores` (where alt > ref means ref is preferred).

    Returns win rate P(alt > ref), exact sign-test p-value, bootstrap 95% CI on win rate and mean diff,
    and paired Cohen's dz.
    """
    alt = np.asarray(alt_scores, dtype=np.float64)
    ref = np.asarray(ref_scores, dtype=np.float64)
    if alt.shape != ref.shape or alt.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {alt.shape} and {ref.shape}")

    n = int(alt.size)
    diff = alt - ref
    wins = int(np.sum(diff > 0.0))
    ties = int(np.sum(diff == 0.0))
    win_rate = float(np.mean(diff > 0.0))
    mean_diff = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_diff = float(sd_diff / math.sqrt(n)) if n > 1 else 0.0
    cohen_dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diffs = diff[idx]
    boot_win = np.mean(boot_diffs > 0.0, axis=1)
    boot_mean = np.mean(boot_diffs, axis=1)

    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "win_rate": win_rate,
        "win_rate_ci95": [float(np.percentile(boot_win, 2.5)), float(np.percentile(boot_win, 97.5))],
        "sign_test_p": exact_binomial_two_sided_p(wins, n - ties),
        "mean_alt": float(np.mean(alt)),
        "mean_ref": float(np.mean(ref)),
        "mean_diff": mean_diff,
        "se_diff": se_diff,
        "diff_ci95": [float(np.percentile(boot_mean, 2.5)), float(np.percentile(boot_mean, 97.5))],
        "cohen_dz": cohen_dz,
    }
