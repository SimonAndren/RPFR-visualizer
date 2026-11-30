"""Error statistics for per-site ``1000 ln RPFR`` predictions.

Errors are summarised by their second moment. For residuals ``e = pred - true``
the mean squared error splits as ``MSE = bias² + variance``, and the headline
is ``σ = √MSE`` (the RMSE), in ‰ like the target. σ is also what a model's
uncertainty estimate reports (:mod:`.uncertainty`), so a score and an error
bar are the same kind of number. The mean absolute error is still stored, for
comparison with older model files, but nothing is chosen by it.

Scores are per element, because the elements live on different scales: an
H-site σ of 5 ‰ is good and a C-site σ of 5 ‰ is poor, and one pooled number
would be dominated by hydrogen. Within an element every temperature is scored;
the headline is σ at the reference temperature.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

#: The temperature a single headline number is quoted at.
REFERENCE_TEMPERATURE = 298.15


def reference_column(temperatures: Sequence[float]) -> int:
    """Index of the grid temperature closest to :data:`REFERENCE_TEMPERATURE`."""
    grid = np.asarray(temperatures, dtype=float)
    return int(np.argmin(np.abs(grid - REFERENCE_TEMPERATURE)))


def residual_moments(err: np.ndarray) -> dict[str, np.ndarray]:
    """Per-column bias, variance, σ (RMSE) and MAE of residuals ``(n, T)``."""
    bias = err.mean(axis=0)
    mse = (err**2).mean(axis=0)
    return {
        "bias": bias,
        "var": np.maximum(mse - bias**2, 0.0),
        "rmse": np.sqrt(mse),
        "mae": np.abs(err).mean(axis=0),
    }


def site_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    elements: np.ndarray,
    temperatures: Sequence[float],
) -> dict[str, dict[str, Any]]:
    """Score predictions per element.

    Args:
        y_true: Reference ``1000 ln RPFR``, ``(n_sites, n_temperatures)``.
        y_pred: Predictions of the same shape; NaN where the model had no answer.
        elements: Element symbol per site.
        temperatures: The grid the columns refer to.

    Returns:
        ``{element: {...}}`` with the site count, coverage (fraction of sites
        predicted), and per temperature the bias, error variance, σ (``rmse``)
        and MAE; at the reference temperature the same as ``*_ref`` plus R².
    """
    col = reference_column(temperatures)
    out: dict[str, dict[str, Any]] = {}
    for element in sorted(set(elements.tolist())):
        mask = elements == element
        truth, pred = y_true[mask], y_pred[mask]
        answered = np.isfinite(pred).all(axis=1)
        entry: dict[str, Any] = {
            "n_sites": int(mask.sum()),
            "coverage": float(answered.mean()) if answered.size else 0.0,
        }
        if answered.any():
            err = pred[answered] - truth[answered]
            moments = residual_moments(err)
            ref_truth = truth[answered, col]
            ss_tot = float(((ref_truth - ref_truth.mean()) ** 2).sum())
            ss_res = float((err[:, col] ** 2).sum())
            for name, values in moments.items():
                entry[name] = [float(v) for v in values]
                entry[f"{name}_ref"] = float(values[col])
            entry["r2_ref"] = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            entry["rmse_mean"] = float(moments["rmse"].mean())
        out[element] = entry
    return out


def selection_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """What hyperparameter search minimises: normalised mean squared error.

    Each temperature's MSE is divided by the variance of the target at that
    temperature, then the temperatures are averaged -- so the score is the
    fraction of variance left unexplained, ``1 - R²``, averaged over the grid.
    Unnormalised, the 10 K column (errors about a hundred times those at
    1000 K) would decide every choice by itself.

    A site with no prediction counts as an error of its own magnitude, so a
    setting cannot win by declining to answer the hard cases.
    """
    if not y_true.size:
        return float("inf")
    filled = np.where(np.isfinite(y_pred), y_pred, 0.0)
    mse = ((filled - y_true) ** 2).mean(axis=0)
    spread = y_true.var(axis=0)
    spread = np.where(spread > 0, spread, 1.0)
    return float((mse / spread).mean())


__all__ = [
    "REFERENCE_TEMPERATURE",
    "reference_column",
    "residual_moments",
    "selection_score",
    "site_metrics",
]
