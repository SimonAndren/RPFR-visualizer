"""Tests for ElementStatsCache and dataset-median standards."""

from __future__ import annotations

from pathlib import Path

import pytest

from rpfr_visualizer.analysis.element_stats import ElementStatsCache
from rpfr_visualizer.analysis.fingerprint_explorer import request_from_preset
from rpfr_visualizer.analysis.models import AnalysisKind
from rpfr_visualizer.analysis.reference import StandardReference
from rpfr_visualizer.io.providers import HDF5Provider
from rpfr_visualizer.io.schema import TEMPERATURES_K


def test_stats_from_molecules(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols, temperatures=TEMPERATURES_K)
    assert cache.n_sites > 0
    assert "C" in cache.elements() or "H" in cache.elements()
    element = cache.elements()[0]
    med = cache.median_rpfr(element, 300.0)
    assert med is not None and med > 0
    rng = cache.quantity_range(element, 300.0, kind="rpfr")
    assert rng is not None
    lo, hi = rng
    assert lo <= med <= hi


def test_stats_epsilon_range(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols)
    element = cache.elements()[0]
    pct = cache.percentiles(element, 300.0, kind="epsilon")
    assert pct is not None
    assert pct.p5 <= pct.p50 <= pct.p95
    # Median site vs median → ε ≈ 0
    assert abs(pct.p50) < 1e-6


def test_stats_off_grid_median(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols)
    element = cache.elements()[0]
    med = cache.median_rpfr(element, 250.0, warn=False)
    assert med is not None and med > 0


def test_stats_from_hdf5(synthetic_h5_path: Path) -> None:
    cache = ElementStatsCache.from_hdf5(synthetic_h5_path)
    assert cache.n_sites > 0
    assert cache.elements()


def test_standard_reference_uses_median(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols)
    element = cache.elements()[0]
    ref = StandardReference(stats=cache)
    mol = mols[0]
    resolved = ref.resolve_rpfr(
        target_molecule=mol,
        target_atom_index=0,
        element=element,
        temperature=300.0,
    )
    assert resolved == pytest.approx(cache.median_rpfr(element, 300.0))  # type: ignore[arg-type]


def test_standard_reference_override(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols)
    element = cache.elements()[0]
    ref = StandardReference(stats=cache).with_override(element, 1.234)
    mol = mols[0]
    assert (
        ref.resolve_rpfr(
            target_molecule=mol,
            target_atom_index=0,
            element=element,
            temperature=300.0,
        )
        == 1.234
    )
    cleared = ref.without_override(element)
    assert cleared.resolve_rpfr(
        target_molecule=mol,
        target_atom_index=0,
        element=element,
        temperature=300.0,
    ) == pytest.approx(cache.median_rpfr(element, 300.0))  # type: ignore[arg-type]


def test_vs_standard_preset_with_stats(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    mols = [provider.get_molecule(mid) for mid in provider.list_ids()]
    cache = ElementStatsCache.from_molecules(mols)
    request = request_from_preset("vs_standard", stats=cache, element="C")
    assert request.kind == AnalysisKind.EPSILON
    assert isinstance(request.reference, StandardReference)
    assert request.reference.stats is cache


def test_sample_keys_is_a_seeded_uniform_sample() -> None:
    """Not the first n keys: sorted as strings those are 1, 10, 100, ... and then
    one contiguous block, which describes a corner of the dataset."""
    from rpfr_visualizer.analysis.element_stats import sample_keys

    keys = sorted(str(i) for i in range(1, 10_001))
    picked = sample_keys(keys, 200)
    assert len(picked) == 200 == len(set(picked))
    assert picked == sample_keys(keys, 200)
    assert picked != keys[:200]
    assert picked == [k for k in keys if k in set(picked)]  # file order kept
    assert max(int(k) for k in picked) - min(int(k) for k in picked) > 5_000
    assert sample_keys(keys[:5], 200) == keys[:5]
    assert sample_keys(keys, None) == keys


def test_a_cache_from_the_old_first_n_sample_is_recomputed(
    synthetic_h5_path: Path, tmp_path: Path
) -> None:
    import json

    cache = tmp_path / "stats.json"
    fresh = ElementStatsCache.from_hdf5_cached(synthetic_h5_path, cache_path=cache, max_molecules=2)
    assert fresh.sampling == "random:0"

    payload = json.loads(cache.read_text())
    payload.pop("sampling")
    payload["n_sites"] = -1  # marks the stale copy
    cache.write_text(json.dumps(payload))

    again = ElementStatsCache.from_hdf5_cached(synthetic_h5_path, cache_path=cache, max_molecules=2)
    assert again.n_sites == fresh.n_sites
    assert ElementStatsCache.load(cache).sampling == "random:0"
