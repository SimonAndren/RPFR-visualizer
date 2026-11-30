"""How far to trust a prediction: σ by element and environment coverage.

A model's error depends above all on two things: the element (H sites live on a
scale ten times wider than C sites) and how familiar the site's surroundings
are. Familiarity is measured by the **match radius**: the widest
local-environment radius (R1-R5, ``local_smiles``) at which the site's
environment occurs among the training sites. 5 means its whole R5
neighbourhood was seen in training; 0 means not even its R1 environment was.

The training environments are recorded once per split in
:data:`COVERAGE_FILENAME`, beside ``split.json``, so every model -- lookup table
or network -- is stratified the same way. Each model then carries, measured on
the validation molecules, the σ (root-mean-square error) and bias of its
predictions for every (element, match radius) cell at every temperature. That
σ is what is shown next to a predicted value: a general estimate for sites of
that kind, not a per-prediction posterior. A cell with fewer than
:data:`MIN_CELL_SITES` validation sites falls back to the element's overall σ.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpfr_visualizer.empirical.metrics import residual_moments
from rpfr_visualizer.empirical.sites import N_RADII, SiteTable, hash_strings

#: Written next to ``split.json`` by training and by ``models evaluate``.
COVERAGE_FILENAME = "environments.npz"
COVERAGE_FORMAT = "rpfr-visualizer/environment-coverage"

#: Fewer validation sites than this in a cell, and the element's σ is used.
MIN_CELL_SITES = 30

#: Key of the all-radii cell in an uncertainty table.
ALL_RADII = "all"

#: Match radius of a site with no descriptors, which no model predicts.
NO_DESCRIPTORS = -1


@dataclass(frozen=True)
class EnvironmentCoverage:
    """The local environments the training sites have, radius by radius.

    Attributes:
        hashes: Per radius (R1 first), the sorted digests of every training
            environment at that radius.
        split_fingerprint: The split whose training molecules these are.
        n_sites: How many training sites were read.
    """

    hashes: tuple[np.ndarray, ...]
    split_fingerprint: str = ""
    n_sites: int = 0

    @classmethod
    def from_table(
        cls, table: SiteTable, rows: np.ndarray, *, split_fingerprint: str = ""
    ) -> EnvironmentCoverage:
        """Record the environments of *rows* (the training sites) of *table*."""
        vocab = table.env_hashes
        hashes = []
        for radius in range(N_RADII):
            ids = table.env_ids[rows, radius]
            ids = np.unique(ids[ids >= 0])
            hashes.append(np.unique(vocab[ids]))
        return cls(tuple(hashes), split_fingerprint, int(np.asarray(rows).size))

    def _radius_from_hashes(self, env_hashes: np.ndarray, present: np.ndarray) -> np.ndarray:
        """Match radius from ``(n, N_RADII)`` digests; *present* marks non-empty ones."""
        out = np.zeros(env_hashes.shape[0], dtype=np.int8)
        for radius in range(N_RADII):
            known = self.hashes[radius]
            col = env_hashes[:, radius]
            pos = np.searchsorted(known, col)
            hit = present[:, radius] & (pos < known.size)
            hit[hit] = known[pos[hit]] == col[hit]
            out[hit] = radius + 1  # ascending, so the widest match wins
        return out

    def match_radius_table(self, table: SiteTable, rows: np.ndarray) -> np.ndarray:
        """Match radius of *rows* of *table*; :data:`NO_DESCRIPTORS` without a graph."""
        rows = np.asarray(rows, dtype=np.int64)
        vocab = table.env_hashes
        ids = table.env_ids[rows]
        present = ids >= 0
        out = self._radius_from_hashes(vocab[np.maximum(ids, 0)], present)
        out[~table.has_graph[rows]] = NO_DESCRIPTORS
        return out

    def match_radius_envs(self, envs: Sequence[Sequence[str]]) -> np.ndarray:
        """Match radius of sites given as their ``local_smiles`` tuples."""
        n = len(envs)
        flat: list[str] = []
        present = np.zeros((n, N_RADII), dtype=bool)
        for i, env in enumerate(envs):
            row = list(env)[:N_RADII] + [""] * max(0, N_RADII - len(env))
            present[i] = [bool(s) for s in row]
            flat.extend(row)
        digests = hash_strings(flat).reshape(n, N_RADII) if n else np.zeros((0, N_RADII))
        out = self._radius_from_hashes(digests.astype(np.uint64), present)
        out[~present.any(axis=1)] = NO_DESCRIPTORS
        return out

    # ----------------------------------------------------------- persistence

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "format": COVERAGE_FORMAT,
            "split_fingerprint": self.split_fingerprint,
            "n_sites": self.n_sites,
        }
        arrays = {f"r{i + 1}": h for i, h in enumerate(self.hashes)}
        arrays["__meta__"] = np.frombuffer(json.dumps(header).encode("utf-8"), dtype=np.uint8)
        partial = target.with_name(target.name + ".tmp")
        with open(partial, "wb") as handle:
            np.savez_compressed(handle, **arrays)  # type: ignore[arg-type]
        partial.replace(target)
        return target

    @classmethod
    def load(cls, path: Path | str) -> EnvironmentCoverage:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(bytes(data["__meta__"]).decode("utf-8"))
            if header.get("format") != COVERAGE_FORMAT:
                raise ValueError(f"{path} is not an environment coverage file")
            hashes = tuple(np.asarray(data[f"r{i + 1}"], dtype=np.uint64) for i in range(N_RADII))
        return cls(hashes, str(header.get("split_fingerprint", "")), int(header.get("n_sites", 0)))


def _cell(err: np.ndarray) -> dict[str, Any]:
    moments = residual_moments(err)
    return {
        "n": int(err.shape[0]),
        "rmse": [float(v) for v in moments["rmse"]],
        "bias": [float(v) for v in moments["bias"]],
    }


def uncertainty_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    elements: np.ndarray,
    radii: np.ndarray | None,
    *,
    split_fingerprint: str = "",
) -> dict[str, Any]:
    """σ and bias per element and match radius, from validation predictions.

    Args:
        y_true: Reference ``1000 ln RPFR``, ``(n_sites, n_temperatures)``.
        y_pred: Predictions; sites with any NaN are left out.
        elements: Element per site.
        radii: Match radius per site, or None to give each element one cell.
        split_fingerprint: The split the radii were measured against.

    Returns:
        A JSON-able table for ``meta["uncertainty"]``.
    """
    answered = np.isfinite(y_pred).all(axis=1) & np.isfinite(y_true).all(axis=1)
    cells: dict[str, dict[str, Any]] = {}
    for element in sorted(set(elements[answered].tolist())):
        mask = answered & (elements == element)
        err = y_pred[mask] - y_true[mask]
        by_radius: dict[str, Any] = {ALL_RADII: _cell(err)}
        if radii is not None:
            r = radii[mask]
            for radius in range(0, N_RADII + 1):
                pick = r == radius
                if pick.any():
                    by_radius[str(radius)] = _cell(err[pick])
        cells[element] = by_radius
    return {
        "source": "validation",
        "strata": "element x match radius" if radii is not None else "element",
        "split_fingerprint": split_fingerprint,
        "min_cell_sites": MIN_CELL_SITES,
        "cells": cells,
    }


def sigma_for(
    table: Mapping[str, Any] | None,
    elements: Sequence[str],
    radii: Sequence[int] | np.ndarray | None,
    n_temperatures: int,
) -> np.ndarray:
    """σ of ``1000 ln RPFR`` (‰) for each site and temperature; NaN where unknown.

    Uses the site's (element, match radius) cell when it holds at least
    ``min_cell_sites`` validation sites, else the element's overall σ.
    """
    out = np.full((len(elements), n_temperatures), np.nan)
    if not table:
        return out
    cells = table.get("cells", {})
    floor = int(table.get("min_cell_sites", MIN_CELL_SITES))
    for i, element in enumerate(elements):
        by_radius = cells.get(element)
        if not by_radius:
            continue
        radius = None if radii is None else int(radii[i])
        if radius is not None and radius == NO_DESCRIPTORS:
            continue
        cell = by_radius.get(str(radius)) if radius is not None else None
        if cell is None or int(cell.get("n", 0)) < floor:
            cell = by_radius.get(ALL_RADII)
        if cell is not None and len(cell.get("rmse", ())) == n_temperatures:
            out[i] = cell["rmse"]
    return out


__all__ = [
    "ALL_RADII",
    "COVERAGE_FILENAME",
    "MIN_CELL_SITES",
    "NO_DESCRIPTORS",
    "EnvironmentCoverage",
    "hash_strings",
    "sigma_for",
    "uncertainty_table",
]
