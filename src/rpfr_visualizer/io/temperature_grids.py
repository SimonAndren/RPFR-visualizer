"""Fine, medium and coarse temperature grids, and moving values between them.

Schema 2.6 stores 72 temperatures, 10-1000 K. Not every use needs all of them:
a temperature picker reads more easily with fewer stops, an export of every
site at 72 temperatures is large, and a model that trains one network per
temperature (the MPNN) takes a day on the full file. So each stored grid has
three levels:

* ``fine`` -- every stored temperature.
* ``medium`` -- consecutive temperatures at least ~10 % apart (29 of 72).
* ``coarse`` -- consecutive temperatures at least ~28 % apart (16 of 72).

Spacing is by ratio, i.e. even in ln T, so the low-temperature end, where RPFR
changes fastest, keeps its points. 273.15 K, 298.15 K and both ends of the
stored range are always kept. Levels are derived from whatever grid a file
stores, so an older 13- or 15-point file gets its own, smaller levels.

A model trained on a coarser level predicts the other stored temperatures by
:func:`expand_to_grid`: a monotone cubic (PCHIP) in ``1/T``, the variable
``ln RPFR`` is smoothest in. Measured on all 1,298 molecules of the QM9s v2.6 1%
subsample against the stored values, that adds an RMS error in ``1000 ln RPFR`` of
0.004 ‰ (C) and 0.03 ‰ (H) from the medium level, and 0.025 ‰ (C) and 0.20 ‰
(H) from the coarse level (worst site: 0.84 ‰, H).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

GRID_LEVELS: tuple[str, ...] = ("fine", "medium", "coarse")
DEFAULT_GRID = "fine"

#: Minimum spacing in ln T between consecutive kept temperatures.
GRID_SPACING: dict[str, float] = {"fine": 0.0, "medium": 0.10, "coarse": 0.25}

#: Kept at every level: the two temperatures most results are quoted at.
ANCHOR_TEMPERATURES: tuple[float, ...] = (273.15, 298.15)

_TOL = 1e-6


def check_level(level: str) -> str:
    """Normalise a level name, refusing an unknown one."""
    name = (level or DEFAULT_GRID).strip().lower()
    if name not in GRID_LEVELS:
        raise ValueError(f"No temperature grid {level!r}. Choose {', '.join(GRID_LEVELS)}.")
    return name


def grid_columns(temperatures: Sequence[float], level: str) -> np.ndarray:
    """Indices into *temperatures* (in its own order) of the *level* grid.

    Returned ascending by index, so ``temperatures[cols]`` keeps the stored
    order and can index the stored RPFR arrays directly.
    """
    level = check_level(level)
    temps = np.asarray(temperatures, dtype=float)
    if level == "fine" or temps.size <= 2:
        return np.arange(temps.size)
    order = np.argsort(temps)
    sorted_t = temps[order]
    anchored = np.zeros(sorted_t.size, dtype=bool)
    anchored[[0, -1]] = True
    for anchor in ANCHOR_TEMPERATURES:
        anchored |= np.isclose(sorted_t, anchor, atol=_TOL)
    spacing = GRID_SPACING[level]
    log_t = np.log(sorted_t)
    anchor_idx = np.flatnonzero(anchored)
    kept = [0]
    for i in range(1, sorted_t.size):
        if anchored[i]:
            kept.append(i)
            continue
        far_from_last = log_t[i] - log_t[kept[-1]] >= spacing - _TOL
        nxt = anchor_idx[anchor_idx > i]
        # Not right below an anchor that will be kept anyway: half the spacing
        # keeps 290 K from crowding 298.15 K and 975 K from crowding 1000 K.
        room_before_anchor = nxt.size == 0 or log_t[nxt[0]] - log_t[i] >= spacing / 2 - _TOL
        if far_from_last and room_before_anchor:
            kept.append(i)
    return np.sort(order[np.array(kept)])


def grid_temperatures(temperatures: Sequence[float], level: str) -> tuple[float, ...]:
    """The *level* grid's temperatures, in the stored order."""
    cols = grid_columns(temperatures, level)
    return tuple(float(temperatures[i]) for i in cols)


def is_subgrid(inner: Sequence[float], outer: Sequence[float]) -> bool:
    """Whether every temperature of *inner* is one of *outer*."""
    out = np.asarray(outer, dtype=float)
    return all(np.isclose(out, t, atol=_TOL).any() for t in inner)


def _pchip_slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fritsch-Carlson slopes for every row of *y* over ascending *x*."""
    h = np.diff(x)
    d = np.diff(y, axis=1) / h
    if x.size == 2:
        return np.repeat(d, 2, axis=1)
    m = np.zeros_like(y)
    left, right = d[:, :-1], d[:, 1:]
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = (w1 + w2) / (w1 / left + w2 / right)
    m[:, 1:-1] = np.where(left * right > 0, inner, 0.0)

    def end(dk: np.ndarray, dk1: np.ndarray, hk: float, hk1: float) -> np.ndarray:
        slope = ((2 * hk + hk1) * dk - hk * dk1) / (hk + hk1)
        slope = np.where(slope * dk <= 0, 0.0, slope)
        return np.where((dk * dk1 <= 0) & (np.abs(slope) > np.abs(3 * dk)), 3 * dk, slope)

    m[:, 0] = end(d[:, 0], d[:, 1], h[0], h[1])
    m[:, -1] = end(d[:, -1], d[:, -2], h[-1], h[-2])
    return m


def expand_to_grid(
    values: np.ndarray, source: Sequence[float], target: Sequence[float]
) -> np.ndarray:
    """Values on the *source* temperatures, carried to the *target* temperatures.

    For a quantity like ``1000 ln RPFR``: monotone cubic in ``1/T`` through the
    source points, exact at every target temperature that is also a source
    temperature. Targets outside the source range are NaN rather than
    extrapolated.

    Args:
        values: ``(n, len(source))``; NaN rows stay NaN.
        source: The temperatures *values* are given at (any order).
        target: The temperatures wanted (any order).

    Returns:
        ``(n, len(target))``.
    """
    values = np.asarray(values, dtype=float)
    src = np.asarray(source, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if values.ndim != 2 or values.shape[1] != src.size:
        raise ValueError(f"values must be (n, {src.size}), got {values.shape}")
    out = np.full((values.shape[0], tgt.size), np.nan)
    if src.size == 0 or values.shape[0] == 0:
        return out
    # Ascending in 1/T, which is descending in T.
    order = np.argsort(1.0 / src)
    x, y = 1.0 / src[order], values[:, order]
    xq = 1.0 / tgt
    exact = np.array([np.flatnonzero(np.isclose(src, t, atol=_TOL)) for t in tgt], dtype=object)
    inside = (xq >= x[0] - 1e-12) & (xq <= x[-1] + 1e-12)
    if src.size == 1:
        fitted = np.repeat(y, tgt.size, axis=1)
    else:
        m = _pchip_slopes(x, y)
        k = np.clip(np.searchsorted(x, xq) - 1, 0, x.size - 2)
        h = x[k + 1] - x[k]
        t = (xq - x[k]) / h
        t2, t3 = t * t, t * t * t
        fitted = (
            (2 * t3 - 3 * t2 + 1) * y[:, k]
            + (t3 - 2 * t2 + t) * h * m[:, k]
            + (-2 * t3 + 3 * t2) * y[:, k + 1]
            + (t3 - t2) * h * m[:, k + 1]
        )
    out[:, inside] = fitted[:, inside]
    for j, hit in enumerate(exact):
        if len(hit):
            out[:, j] = values[:, int(hit[0])]
    return out


__all__ = [
    "ANCHOR_TEMPERATURES",
    "DEFAULT_GRID",
    "GRID_LEVELS",
    "GRID_SPACING",
    "check_level",
    "expand_to_grid",
    "grid_columns",
    "grid_temperatures",
    "is_subgrid",
]
