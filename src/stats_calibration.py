"""Statistical correlation diagnostics and hardware-conditioned ECDF rank calibration."""

from typing import Sequence
import numpy as np
from numpy.typing import ArrayLike
import pandas as pd
from scipy import stats


def global_ecdf_ranks(scores: ArrayLike) -> np.ndarray:
    """Map raw proxy scores to global ECDF percentile ranks in (0, 1]."""
    arr = np.asarray(scores, dtype=float)
    if arr.size == 0:
        return arr.copy()
    return stats.rankdata(arr, method="average") / arr.size


def binned_ecdf_ranks(
    scores: ArrayLike,
    costs: ArrayLike,
    n_bins: int = 4,
) -> np.ndarray:
    """Compute ECDF percentile ranks strictly within discrete hardware-cost quantile bins."""
    score_arr = np.asarray(scores, dtype=float)
    cost_arr = np.asarray(costs, dtype=float)
    if score_arr.size == 0:
        return score_arr.copy()

    tiers = pd.qcut(cost_arr, q=n_bins, labels=False, duplicates="drop")
    calibrated = np.zeros_like(score_arr, dtype=float)

    for tier_id in np.unique(tiers):
        mask = tiers == tier_id
        calibrated[mask] = global_ecdf_ranks(score_arr[mask])

    return calibrated


def kernel_conditional_ecdf(
    scores: ArrayLike,
    costs: ArrayLike,
    bandwidth: float = 0.5,
    exclude_self: bool = False,
) -> np.ndarray:
    """Compute Nadaraya-Watson Gaussian kernel-smoothed conditional ECDF over log10(cost)."""
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive.")

    score_arr = np.asarray(scores, dtype=float)
    cost_arr = np.asarray(costs, dtype=float)
    if score_arr.size == 0:
        return score_arr.copy()

    log_costs = np.log10(np.maximum(cost_arr, 1e-12))
    diff = log_costs[:, None] - log_costs[None, :]
    weights = np.exp(-0.5 * (diff / bandwidth) ** 2)

    if exclude_self and score_arr.size > 1:
        np.fill_diagonal(weights, 0.0)

    # ind[i, j] = 1 if score[j] <= score[i] else 0
    ind = (score_arr[None, :] <= score_arr[:, None]).astype(float)
    denom = np.maximum(weights.sum(axis=1), 1e-12)
    return (weights * ind).sum(axis=1) / denom


def fuse_ranks(df: pd.DataFrame, rank_cols: Sequence[str]) -> np.ndarray:
    """Average multiple calibrated percentile rank columns into one fused score."""
    return df[list(rank_cols)].mean(axis=1).to_numpy(dtype=float)


def compute_rank_correlations(
    df: pd.DataFrame,
    score_cols: Sequence[str],
    cost_cols: Sequence[str],
) -> pd.DataFrame:
    """Compute Spearman rho and Kendall tau between proxy scores and hardware costs."""
    rows: list[dict[str, float | str]] = []
    for s_col in score_cols:
        for c_col in cost_cols:
            rho, rho_p = stats.spearmanr(df[s_col], df[c_col])
            tau, tau_p = stats.kendalltau(df[s_col], df[c_col])
            rows.append(
                {
                    "score": s_col,
                    "cost": c_col,
                    "spearman_rho": float(rho),
                    "spearman_p": float(rho_p),
                    "kendall_tau": float(tau),
                    "kendall_p": float(tau_p),
                }
            )
    return pd.DataFrame(rows)
