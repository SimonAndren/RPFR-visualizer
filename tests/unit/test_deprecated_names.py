"""The β names from before the rename to RPFR still work, and warn."""

from __future__ import annotations

from pathlib import Path

import pytest

from rpfr_visualizer.analysis import temperature
from rpfr_visualizer.analysis.element_stats import ElementStatsCache
from rpfr_visualizer.analysis.fingerprint_explorer import request_from_preset
from rpfr_visualizer.analysis.models import AnalysisKind, AnalysisRequest
from rpfr_visualizer.analysis.reference import ReferenceFrame, StandardReference
from rpfr_visualizer.io.providers import HDF5Provider
from rpfr_visualizer.io.schema import TEMPERATURES_K, MoleculeRecord, SiteRecord
from rpfr_visualizer.io.validate import ValidationReport
from rpfr_visualizer.viz.colors import quantity_symbol
from rpfr_visualizer.viz.explorer.controller import ExplorerController
from rpfr_visualizer.viz.explorer.state import ExplorerState

RPFR = tuple(1.0 + 10.0 / t for t in TEMPERATURES_K)


def _site(**kwargs: object) -> SiteRecord:
    return SiteRecord(molecule_id=1, atom_index=0, element="C", **kwargs)  # type: ignore[arg-type]


def test_site_record_old_field_and_keyword() -> None:
    with pytest.deprecated_call():
        site = _site(beta=RPFR, beta_sigma=RPFR)
    assert site.rpfr == RPFR and site.rpfr_sigma == RPFR
    with pytest.deprecated_call():
        assert site.beta == RPFR
    with pytest.deprecated_call():
        assert site.beta_sigma == RPFR


def test_site_record_both_keywords_is_an_error() -> None:
    with pytest.deprecated_call(), pytest.raises(TypeError, match="rpfr= only"):
        _site(beta=RPFR, rpfr=RPFR)


def test_beta_at_forwards_to_rpfr_at() -> None:
    site = _site(rpfr=RPFR)
    molecule = MoleculeRecord(molecule_id=1, smiles="C", n_atoms=1, sites=[site])
    with pytest.deprecated_call():
        assert site.beta_at(305.0, warn=False) == site.rpfr_at(305.0, warn=False)
    with pytest.deprecated_call():
        assert molecule.beta_at(0, 298.15) == molecule.rpfr_at(0, 298.15)


def test_temperature_functions_and_result_class() -> None:
    temps = list(TEMPERATURES_K)
    with pytest.deprecated_call():
        old = temperature.interpolate_beta(temps, betas=RPFR, temperature=305.0, warn=False)
    assert old == temperature.interpolate_rpfr(temps, RPFR, 305.0, warn=False)
    with pytest.deprecated_call():
        value = temperature.beta_at_temperature(temps, RPFR, 305.0, warn=False)
    assert value == temperature.rpfr_at_temperature(temps, RPFR, 305.0, warn=False)
    with pytest.deprecated_call():
        grid, _ = temperature.beta_curve(temps, RPFR, num=5)
    assert len(grid) == 5
    with pytest.deprecated_call():
        assert temperature.BetaAtResult is temperature.RpfrAtResult


def test_analysis_kind_and_request() -> None:
    assert AnalysisKind.BETA is AnalysisKind.RPFR
    assert AnalysisKind.RPFR.value == "rpfr"
    with pytest.deprecated_call():
        assert AnalysisKind("beta") is AnalysisKind.RPFR
    with pytest.deprecated_call():
        request = AnalysisRequest(kind=AnalysisKind.RPFR, beta_method="local2")
    assert request.rpfr_method == "local2"
    with pytest.deprecated_call():
        assert request.beta_method == "local2"


def test_cold_beta_preset() -> None:
    with pytest.deprecated_call():
        request = request_from_preset("cold_beta")
    assert request == request_from_preset("cold_rpfr")


def test_element_stats_old_names_and_old_cache(synthetic_h5_path: Path) -> None:
    provider = HDF5Provider(synthetic_h5_path)
    cache = ElementStatsCache.from_molecules(
        [provider.get_molecule(mid) for mid in provider.list_ids()]
    )
    element = cache.elements()[0]
    expected = cache.median_rpfr(element, 300.0)
    with pytest.deprecated_call():
        assert cache.median_beta(element, 300.0) == expected
    with pytest.deprecated_call():
        assert cache.percentiles(element, 300.0, kind="beta") == cache.percentiles(
            element, 300.0, kind="rpfr"
        )
    with pytest.deprecated_call():
        assert cache.by_element[element].beta == cache.by_element[element].rpfr

    # A cache file written before the rename stores the series under "beta".
    payload = cache.to_dict()
    for data in payload["by_element"].values():
        data["beta"] = data.pop("rpfr")
    assert ElementStatsCache.from_dict(payload).median_rpfr(element, 300.0) == expected


def test_reference_frames() -> None:
    with pytest.deprecated_call():
        standard = StandardReference(beta_by_element={"C": 1.2})
    assert standard.rpfr_by_element == {"C": 1.2}
    with pytest.deprecated_call():
        assert standard.beta_by_element == {"C": 1.2}
    molecule = MoleculeRecord(molecule_id=1, smiles="C", n_atoms=1, sites=[_site(rpfr=RPFR)])
    query = {
        "target_molecule": molecule,
        "target_atom_index": 0,
        "element": "C",
        "temperature": 300.0,
    }
    with pytest.deprecated_call():
        assert standard.resolve_beta(**query) == 1.2

    with pytest.deprecated_call():

        class OldFrame(ReferenceFrame):
            def resolve_beta(self, **_: object) -> float:
                return 2.0

    assert OldFrame().resolve_rpfr(**query) == 2.0


def test_validation_report_counts() -> None:
    report = ValidationReport(
        n_molecules=1, n_qc_pass=1, n_qc_fail=0, n_nan_rpfr=2, n_unphysical_rpfr=3
    )
    with pytest.deprecated_call():
        assert report.n_nan_beta == 2
    with pytest.deprecated_call():
        assert report.n_unphysical_beta == 3


def test_explorer_state_and_controller_names() -> None:
    state = ExplorerState()
    with pytest.deprecated_call():
        state.beta_method = "local2"
    assert state.rpfr_method == "local2"
    with pytest.deprecated_call():
        assert state.beta_source == state.rpfr_source
    for old in ("available_beta_sources", "use_beta_source", "beta_source_note"):
        assert callable(getattr(ExplorerController, old))


def test_old_kind_name_keeps_its_symbol() -> None:
    assert quantity_symbol("beta") == quantity_symbol("rpfr") == "RPFR"
