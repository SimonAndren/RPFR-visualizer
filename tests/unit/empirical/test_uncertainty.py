"""σ-based scores, training-environment coverage and the per-site uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from rpfr_visualizer.empirical import SiteTable, make_split, split_hdf5, train_all
from rpfr_visualizer.empirical.metrics import selection_score, site_metrics
from rpfr_visualizer.empirical.store import ModelStore, apply_model
from rpfr_visualizer.empirical.train import evaluate_model, evaluate_saved, train_model
from rpfr_visualizer.empirical.uncertainty import (
    COVERAGE_FILENAME,
    NO_DESCRIPTORS,
    EnvironmentCoverage,
    sigma_for,
    uncertainty_table,
)
from rpfr_visualizer.io.schema import MoleculeRecord, SiteRecord

TEMPS = (100.0, 298.15, 1000.0)


# ----------------------------------------------------------------- metrics


def test_site_metrics_report_bias_variance_and_sigma():
    truth = np.zeros((4, 3))
    pred = np.array([[1.0] * 3, [3.0] * 3, [1.0] * 3, [3.0] * 3])
    entry = site_metrics(truth, pred, np.array(["C"] * 4), TEMPS)["C"]
    assert entry["bias_ref"] == pytest.approx(2.0)
    assert entry["var_ref"] == pytest.approx(1.0)
    assert entry["rmse_ref"] == pytest.approx(np.sqrt(5.0))  # σ² = bias² + variance
    assert entry["mae_ref"] == pytest.approx(2.0)


def test_selection_score_is_not_decided_by_the_widest_temperature():
    """Normalised per temperature, a model good at 1000 K and poor at 100 K is not
    outranked by one that is merely good at 100 K, where the numbers are big."""
    rng = np.random.default_rng(0)
    truth = rng.normal(size=(500, 2)) * np.array([100.0, 1.0])
    good_cold = truth + rng.normal(size=truth.shape) * np.array([10.0, 0.9])
    good_hot = truth + rng.normal(size=truth.shape) * np.array([11.0, 0.1])
    assert selection_score(truth, good_hot) < selection_score(truth, good_cold)
    # Unnormalised, the 100 K column would have picked the other one.
    assert ((good_hot - truth) ** 2).mean() > ((good_cold - truth) ** 2).mean()


def test_selection_score_penalises_declining_to_answer():
    truth = np.full((10, 2), 5.0) + np.arange(10)[:, None]
    assert selection_score(truth, np.full_like(truth, np.nan)) > selection_score(truth, truth)


# ---------------------------------------------------------------- coverage


def _site(mol: int, atom: int, element: str, envs: tuple[str, ...], y: float) -> SiteRecord:
    return SiteRecord(
        molecule_id=mol,
        atom_index=atom,
        element=element,
        beta=tuple(np.exp(np.full(3, y) / 1000.0)),
        temperatures=TEMPS,
        local_smiles=envs,
        bond_order=["C-H"] if element == "C" else ["H-C"],
    )


def test_match_radius_is_the_widest_radius_seen_in_training():
    train = MoleculeRecord(
        molecule_id=1,
        smiles="C",
        n_atoms=1,
        sites=[_site(1, 0, "C", ("a", "a2", "a3", "a4", "a5"), 1.0)],
    )
    table = SiteTable.from_molecules([train])
    coverage = EnvironmentCoverage.from_table(table, np.arange(len(table)), split_fingerprint="f")
    radii = coverage.match_radius_envs(
        [
            ("a", "a2", "a3", "a4", "a5"),  # all seen
            ("a", "a2", "x3", "x4", "x5"),  # R2 seen
            ("x", "x2", "x3", "x4", "x5"),  # nothing seen
            ("", "", "", "", ""),  # no descriptors
        ]
    )
    assert radii.tolist() == [5, 2, 0, NO_DESCRIPTORS]
    np.testing.assert_array_equal(coverage.match_radius_table(table, np.arange(1)), [5])


def test_coverage_round_trips_without_pickle(tmp_path):
    coverage = EnvironmentCoverage(
        tuple(np.sort(np.array([i, i + 7], dtype=np.uint64)) for i in range(5)), "abc", 9
    )
    path = coverage.save(tmp_path / COVERAGE_FILENAME)
    again = EnvironmentCoverage.load(path)
    assert again.split_fingerprint == "abc" and again.n_sites == 9
    for a, b in zip(coverage.hashes, again.hashes, strict=True):
        np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------- uncertainty


def test_uncertainty_table_and_lookup_by_element_and_radius():
    n = 200
    elements = np.array(["C"] * n)
    radii = np.array([5] * 150 + [1] * 40 + [0] * 10)
    err = np.where(radii[:, None] == 5, 1.0, 4.0) * np.array([1.0, 1.0, 1.0])
    signs = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)[:, None]
    table = uncertainty_table(np.zeros((n, 3)), err * signs, elements, radii)

    sigma = sigma_for(table, ["C", "C", "C", "C", "H"], [5, 1, 0, NO_DESCRIPTORS, 5], 3)
    assert sigma[0, 1] == pytest.approx(1.0)
    assert sigma[1, 1] == pytest.approx(4.0)
    # 10 sites at R0 is under the floor: the element's overall σ instead.
    assert sigma[2, 1] == pytest.approx(table["cells"]["C"]["all"]["rmse"][1])
    assert np.isnan(sigma[3]).all()  # no descriptors, no prediction
    assert np.isnan(sigma[4]).all()  # element never seen


@pytest.fixture
def additive():
    from tests.unit.empirical.test_models import _additive_molecule

    rng = np.random.default_rng(1)
    molecules = [_additive_molecule(i, rng) for i in range(60)]
    keys = [str(m.molecule_id) for m in molecules]
    return molecules, SiteTable.from_molecules(molecules), make_split(keys, n_train=40, n_test=10)


def test_evaluate_model_adds_sigma_scores_and_an_uncertainty_table(additive):
    molecules, table, split = additive
    model = train_model("cluster_mean", table, split)
    coverage = EnvironmentCoverage.from_table(
        table, table.rows_for(split.train), split_fingerprint=split.fingerprint
    )
    evaluate_model(model, table, split, coverage=coverage)

    assert model.meta["metrics"] == "sigma"
    assert "rmse_ref" in model.meta["test"]["C"]
    unc = model.meta["uncertainty"]
    assert unc["strata"] == "element x match radius"
    assert unc["split_fingerprint"] == split.fingerprint
    assert set(unc["cells"]) == {"C", "H"}

    swapped = apply_model(molecules[0], model, coverage)
    for site in swapped.sites:
        assert site.match_radius in range(0, 6)
        assert site.beta_sigma is not None and len(site.beta_sigma) == 3
        assert site.sigma_at(250.0) is not None


def test_apply_model_without_coverage_uses_the_element_sigma(additive):
    molecules, table, split = additive
    model = train_model("bond_additivity", table, split)
    evaluate_model(model, table, split)
    swapped = apply_model(molecules[0], model)
    site = swapped.sites[0]
    assert site.match_radius is None
    expected = model.meta["uncertainty"]["cells"][site.element]["all"]["rmse"]
    np.testing.assert_allclose(site.beta_sigma, expected)


def test_dataset_values_carry_no_sigma(additive):
    molecules, _table, _split = additive
    assert molecules[0].sites[0].sigma_at(298.15) is None


# ------------------------------------------------------------ end to end


def test_train_all_records_coverage_and_uncertainty(synthetic_h5_path, tmp_path):
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    train_all(["cluster_mean"], synthetic_h5_path, split, tmp_path, log=lambda _m: None)
    assert (tmp_path / COVERAGE_FILENAME).exists()
    store = ModelStore(tmp_path)
    assert store.coverage is not None
    assert store.coverage.split_fingerprint == split.fingerprint
    assert "uncertainty" in store.infos()["cluster_mean"].meta


def test_evaluate_saved_rescores_without_refitting(synthetic_h5_path, tmp_path):
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    train_all(["bond_additivity"], synthetic_h5_path, split, tmp_path, log=lambda _m: None)
    (tmp_path / COVERAGE_FILENAME).unlink()
    store = ModelStore(tmp_path)
    before = store.get("bond_additivity").fits["C"].weights.copy()

    saved = evaluate_saved(synthetic_h5_path, tmp_path, log=lambda _m: None)

    assert [p.name for p in saved] == ["bond_additivity.npz"]
    assert (tmp_path / COVERAGE_FILENAME).exists()
    again = ModelStore(tmp_path)
    np.testing.assert_array_equal(again.get("bond_additivity").fits["C"].weights, before)
    assert "evaluated_utc" in again.infos()["bond_additivity"].meta


def test_evaluate_saved_needs_the_split(tmp_path, synthetic_h5_path):
    with pytest.raises(ValueError, match="split.json"):
        evaluate_saved(synthetic_h5_path, tmp_path, log=lambda _m: None)


# ------------------------------------------------------- temperature grids


def test_a_coarse_model_fits_fewer_temperatures_and_predicts_them_all(synthetic_h5_path, tmp_path):
    from rpfr_visualizer.io.loader import QM9sDataset
    from rpfr_visualizer.io.temperature_grids import grid_temperatures

    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    paths = train_all(
        ["cluster_mean"], synthetic_h5_path, split, tmp_path, log=lambda _m: None, grid="coarse"
    )
    assert [p.name for p in paths] == ["cluster_mean_coarse.npz"]
    store = ModelStore(tmp_path)
    model = store.get("cluster_mean_coarse")
    stored = model.output_temperatures
    assert model.temperatures == grid_temperatures(stored, "coarse")
    assert len(model.temperatures) < len(stored)
    assert model.meta["grid"] == "coarse"
    assert "coarse grid" in model.meta["label"]
    # Scores and σ describe every stored temperature, interpolated ones included.
    test = next(iter(model.meta["test"].values()))
    assert len(test["rmse"]) == len(stored)

    dataset = QM9sDataset(synthetic_h5_path)
    molecule = dataset.get_molecule(int(split.test[0]))
    swapped = store.apply(molecule, "cluster_mean_coarse")
    assert len(swapped.sites[0].beta) == len(stored)
    assert all(np.isfinite(s.beta).all() for s in swapped.sites if s.element == "H")


def test_a_fine_model_keeps_its_plain_name(synthetic_h5_path, tmp_path):
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    paths = train_all(["bond_additivity"], synthetic_h5_path, split, tmp_path, log=lambda _m: None)
    assert [p.name for p in paths] == ["bond_additivity.npz"]
    model = ModelStore(tmp_path).get("bond_additivity")
    assert model.output_temperatures == model.temperatures
