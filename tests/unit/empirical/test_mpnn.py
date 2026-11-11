"""The MPNN model: graph building, training, persistence, and life without torch."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from rpfr_visualizer.empirical import (
    GraphTable,
    ModelStore,
    MPNNModel,
    infer_bonds,
    load_model,
    split_hdf5,
    train_all,
)
from rpfr_visualizer.empirical.base import MODEL_FORMAT
from rpfr_visualizer.empirical.graphs import BOND_TYPES
from rpfr_visualizer.empirical.mpnn import warm_start_plan
from rpfr_visualizer.io.loader import QM9sDataset

#: Small enough to train in a second or two on a CPU.
TINY = {"hidden": (8,), "layers": (1,), "lr": (1e-2,), "max_epochs": 3, "device": "cpu"}


def _bond_set(bonds):
    return {(i, j, BOND_TYPES[t]) for i, j, t in bonds}


# ------------------------------------------------------------------ graphs


def test_bonds_are_matched_by_element_type_and_distance():
    # Formaldehyde: C=O and two C-H, with the H atoms closer to O than to each other.
    elements = ["C", "O", "H", "H"]
    xyz = np.array([[0, 0, 0], [1.21, 0, 0], [-0.55, 0.94, 0], [-0.55, -0.94, 0]])
    paths = [["C=O", "C-H", "C-H"], ["O=C"], ["H-C", "H-C-O"], ["H-C"]]
    assert _bond_set(infer_bonds(elements, xyz, paths)) == {
        (0, 1, "="),
        (0, 2, "-"),
        (0, 3, "-"),
    }


def test_a_short_pair_takes_the_higher_order_bond():
    # C0=C1-C2: C1 needs one double and one single bond to carbon. The shorter
    # pair is the double bond; visiting single first would swap them.
    elements = ["C", "C", "C"]
    xyz = np.array([[0, 0, 0], [1.34, 0, 0], [2.85, 0, 0]])
    paths = [["C=C"], ["C=C", "C-C"], ["C-C"]]
    assert _bond_set(infer_bonds(elements, xyz, paths)) == {(0, 1, "="), (1, 2, "-")}


def test_paths_that_cannot_be_satisfied_are_dropped():
    # The demo file gives every atom "C-H", which no H atom can make.
    assert infer_bonds(["C", "H"], np.zeros((2, 3)), [["C-H"], ["C-H"]]) == []


def test_graph_table_reads_the_file_and_the_records_alike(synthetic_h5_path):
    dataset = QM9sDataset(synthetic_h5_path)
    keys = [str(i) for i in dataset.molecule_ids]
    from_file = GraphTable.from_hdf5(synthetic_h5_path, keys)
    from_records = GraphTable.from_molecules([dataset.get_molecule(int(k)) for k in keys])
    np.testing.assert_array_equal(from_file.x, from_records.x)
    np.testing.assert_array_equal(from_file.edge_index, from_records.edge_index)
    np.testing.assert_array_equal(from_file.atom_ptr, from_records.atom_ptr)
    np.testing.assert_allclose(from_file.y, from_records.y)


def test_batch_renumbers_atoms_from_zero(subsample_h5_path):
    if subsample_h5_path is None:
        pytest.skip("Local 1% subsample not found")
    keys = sorted(QM9sDataset(subsample_h5_path).molecule_ids)[:3]
    table = GraphTable.from_hdf5(subsample_h5_path, [str(k) for k in keys])
    batch = table.batch(np.array([2, 0]))
    n2 = table.atom_ptr[3] - table.atom_ptr[2]
    assert batch.x.shape[0] == n2 + table.atom_ptr[1]
    assert batch.edge_index.min() == 0 and batch.edge_index.max() == batch.x.shape[0] - 1
    # The second molecule's edges are shifted past the first molecule's atoms.
    first_edges = table.edge_ptr[3] - table.edge_ptr[2]
    assert batch.edge_index[:, first_edges:].min() >= n2


def test_inferred_bonds_match_topo_dist_on_the_real_subsample(subsample_h5_path):
    if subsample_h5_path is None:
        pytest.skip("Local 1% subsample not found")
    import h5py

    keys = [str(k) for k in QM9sDataset(subsample_h5_path).molecule_ids[:200]]
    table = GraphTable.from_hdf5(subsample_h5_path, keys)
    with h5py.File(subsample_h5_path, "r") as h5:
        for m, key in enumerate(keys):
            if not table.has_graph[m]:
                continue
            start = table.atom_ptr[m]
            edges = table.edge_index[:, table.edge_ptr[m] : table.edge_ptr[m + 1]] - start
            adjacency = np.zeros_like(h5[key]["topo_dist"][()], dtype=bool)
            adjacency[edges[0], edges[1]] = True
            np.testing.assert_array_equal(adjacency, h5[key]["topo_dist"][()] == 1, err_msg=key)


# --------------------------------------------------------- without torch


def _fake_mpnn_file(path):
    header = {"format": MODEL_FORMAT, "kind": "mpnn", "name": "mpnn", "label": "MPNN"}
    np.savez(path, __meta__=np.frombuffer(json.dumps(header).encode(), dtype=np.uint8))
    return path


def test_without_torch_an_mpnn_file_is_listed_as_unavailable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    path = _fake_mpnn_file(tmp_path / "mpnn.npz")
    store = ModelStore(tmp_path)
    assert store.names() == ()
    assert "torch" in store.unavailable()["mpnn"]
    assert "rpfr-visualizer[models]" in store.unavailable()["mpnn"]
    with pytest.raises(KeyError, match="cannot be loaded"):
        store.get("mpnn")
    with pytest.raises(ImportError, match="torch"):
        load_model(path)


def test_without_torch_training_mpnn_explains_itself(synthetic_h5_path, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    with pytest.raises(ValueError, match="torch"):
        train_all(["mpnn"], synthetic_h5_path, split, tmp_path, log=lambda _m: None)


def test_package_and_gui_import_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None\n"
        "import rpfr_visualizer.empirical, rpfr_visualizer.gui.app, rpfr_visualizer.cli\n"
        "assert 'mpnn' in rpfr_visualizer.empirical.MODEL_KINDS\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_listing_models_does_not_import_torch(tmp_path):
    _fake_mpnn_file(tmp_path / "mpnn.npz")
    code = (
        "import sys\n"
        "from rpfr_visualizer.empirical import ModelStore\n"
        f"ModelStore({str(tmp_path)!r}).infos()\n"
        "assert 'torch' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ------------------------------------------------------------- with torch


@pytest.fixture
def trained(synthetic_h5_path, tmp_path):
    pytest.importorskip("torch")
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    paths = train_all(
        ["mpnn"], synthetic_h5_path, split, tmp_path, log=lambda _m: None, options={"mpnn": TINY}
    )
    return paths[0], split


def test_tiny_fit_on_the_demo_file_writes_a_scored_model(trained):
    path, _split = trained
    assert path.name == "mpnn.npz"
    model = load_model(path)
    assert isinstance(model, MPNNModel)
    n_temps = len(model.temperatures)
    assert model.meta["hyperparameters"] == {
        "networks": n_temps,
        "hidden": 8,
        "layers": 1,
        "lr": 0.01,
    }
    assert model.complete and model.meta["complete"]
    # One network per temperature, each predicting its own column.
    assert [n.columns for n in model.networks] == [(k,) for k in range(n_temps)]
    assert model.meta["architecture"]["elements"] == list(model.elements)
    # One training molecule: a test element it lacks has no head, so no answer.
    for element, entry in model.meta["test"].items():
        assert entry["coverage"] == (1.0 if element in model.elements else 0.0)
    assert model.meta["n_sites"]["train"] > 0


def test_saved_mpnn_predicts_identically(trained, synthetic_h5_path):
    path, _split = trained
    loaded = load_model(path)
    reloaded = load_model(loaded.save(path.with_name("again.npz")))
    for before, after in zip(loaded.networks, reloaded.networks, strict=True):
        assert before.columns == after.columns
        for (name, a), b in zip(before.state.items(), after.state.values(), strict=True):
            np.testing.assert_array_equal(a, b, err_msg=name)
    dataset = QM9sDataset(synthetic_h5_path)
    for mol_id in dataset.molecule_ids:
        molecule = dataset.get_molecule(mol_id)
        pred = loaded.predict_molecule(molecule)
        assert pred.shape == (molecule.n_atoms, len(loaded.temperatures))
        np.testing.assert_array_equal(pred, reloaded.predict_molecule(molecule))


def test_mpnn_file_is_not_a_pickle(trained):
    path, _split = trained
    with np.load(path, allow_pickle=False) as data:
        assert all(data[name].dtype != object for name in data.files)


@pytest.fixture
def demo_graphs(synthetic_h5_path):
    pytest.importorskip("torch")
    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    table = GraphTable.from_hdf5(synthetic_h5_path, [*split.train, *split.val, *split.test])
    return table, table.molecules_for(split.train), table.molecules_for(split.val)


def test_fit_predictions_survive_the_round_trip(demo_graphs, tmp_path):
    table, train, val = demo_graphs
    model = MPNNModel()
    model.fit(table, train, val, **TINY)
    molecules = np.flatnonzero(table.has_graph)
    loaded = load_model(model.save(tmp_path / "m"))
    np.testing.assert_array_equal(
        loaded.predict_graphs(table, molecules), model.predict_graphs(table, molecules)
    )


def test_each_temperature_column_comes_from_its_own_network(demo_graphs):
    table, train, val = demo_graphs
    model = MPNNModel()
    model.fit(table, train, val, **TINY)
    molecules = np.flatnonzero(table.has_graph)
    full = model.predict_graphs(table, molecules)
    # Dropping one network blanks exactly its column and leaves the rest alone.
    dropped = model.networks.pop(4)
    partial = model.predict_graphs(table, molecules)
    assert dropped.columns == (4,)
    assert np.isnan(partial[:, 4]).all()
    np.testing.assert_array_equal(np.delete(partial, 4, axis=1), np.delete(full, 4, axis=1))
    assert not model.complete


def test_joint_mode_trains_one_network_for_the_grid(demo_graphs):
    table, train, val = demo_graphs
    model = MPNNModel()
    model.fit(table, train, val, per_temperature=False, **TINY)
    assert len(model.networks) == 1
    assert model.networks[0].columns == tuple(range(len(table.temperatures)))
    assert model.complete


def test_warm_start_plan_grows_outward_from_anchors():
    plan = warm_start_plan(8, anchors=[2, 6])
    assert plan[:2] == [(2, None), (6, None)]
    assert sorted(c for c, _p in plan) == list(range(8))
    for column, parent in plan[2:]:
        assert abs(column - parent) == 1
        assert parent in [c for c, _p in plan[: plan.index((column, parent))]]
    # Columns between two anchors start from the nearer one.
    assert dict(plan)[3] == 2 and dict(plan)[5] == 6


def test_warm_start_plan_treats_finished_columns_as_roots():
    plan = warm_start_plan(5, anchors=[3], done=[0])
    assert plan[0] == (3, None)
    assert dict(plan)[1] == 0
    assert 0 not in dict(plan)


def test_warm_started_networks_start_from_their_neighbour(demo_graphs):
    table, train, val = demo_graphs
    model = MPNNModel()
    anchor = table.temperatures[5]
    model.fit(table, train, val, warm_start=True, anchors=[anchor], **TINY)
    assert model.complete
    inits = {n.columns[0]: n.record["init"] for n in model.networks}
    assert inits[5] == "scratch"
    assert inits[6] == f"T={table.temperatures[5]:g}"
    assert inits[4] == f"T={table.temperatures[5]:g}"
    assert sum(init == "scratch" for init in inits.values()) == 1


def test_workers_on_disjoint_ranges_complete_one_shared_checkpoint(demo_graphs, tmp_path):
    table, train, val = demo_graphs
    temps = table.temperatures
    checkpoint = tmp_path / "mpnn.checkpoint"
    low, high = (temps[0], temps[5]), (temps[6], temps[-1])

    messages = []
    first = MPNNModel()
    first.fit(
        table,
        train,
        val,
        temperature_range=low,
        checkpoint=checkpoint,
        log=messages.append,
        warm_start=True,
        **TINY,
    )
    assert not first.complete
    assert any("left for other workers" in m for m in messages)
    assert sorted(c for n in first.networks for c in n.columns) == list(range(6))

    second = MPNNModel()
    second.fit(
        table,
        train,
        val,
        temperature_range=high,
        checkpoint=checkpoint,
        warm_start=True,
        anchors=[temps[-1]],
        **TINY,
    )
    assert second.complete
    for before, after in zip(first.networks, second.networks[:6], strict=True):
        assert before.columns == after.columns
        for name, weights in before.state.items():
            np.testing.assert_array_equal(weights, after.state[name])
    inits = {n.columns[0]: n.record["init"] for n in second.networks}
    assert inits[len(temps) - 1] == "scratch" and inits[6] != "scratch"


def test_train_all_saves_only_once_every_worker_is_done(synthetic_h5_path, tmp_path):
    pytest.importorskip("torch")
    from rpfr_visualizer.io.schema import TEMPERATURES_K

    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    cut = TEMPERATURES_K[6]

    def run(lo, hi):
        options = {**TINY, "temperature_range": (lo, hi)}
        return train_all(
            ["mpnn"],
            synthetic_h5_path,
            split,
            tmp_path,
            log=lambda _m: None,
            options={"mpnn": options},
        )

    assert run(0.0, cut) == []
    assert (tmp_path / "mpnn.checkpoint").exists()
    assert not (tmp_path / "mpnn.npz").exists()
    (path,) = run(cut + 1e-6, 1e9)
    assert load_model(path).meta["test"]
    assert not (tmp_path / "mpnn.checkpoint").exists()


def test_min_delta_stops_a_creeping_plateau(demo_graphs):
    table, train, val = demo_graphs
    options = {**TINY, "max_epochs": 30, "patience": 2, "lr": (1e-4,)}
    model = MPNNModel()
    # No improvement can be 100% of the score, so every epoch after the first is stale.
    model.fit(table, train, val, min_delta=1.0, **options)
    assert all(n.record["epochs"] == 3 for n in model.networks)


class _Interrupt(Exception):
    pass


def test_an_interrupted_run_resumes_from_its_checkpoint(demo_graphs, tmp_path):
    table, train, val = demo_graphs
    checkpoint = tmp_path / "mpnn.checkpoint"
    finished = []

    def stop_after_three(message):
        if "done;" in message:
            finished.append(message)
            if len(finished) == 3:
                raise _Interrupt

    with pytest.raises(_Interrupt):
        MPNNModel().fit(table, train, val, checkpoint=checkpoint, log=stop_after_three, **TINY)
    saved = load_model(checkpoint)
    assert isinstance(saved, MPNNModel)
    assert len(saved.networks) == 3 and not saved.meta["complete"]

    messages = []
    model = MPNNModel()
    model.fit(table, train, val, checkpoint=checkpoint, log=messages.append, **TINY)
    assert any("3 resumed" in m for m in messages)
    assert sum("done;" in m for m in messages) == len(table.temperatures) - 3
    assert model.complete
    for before, after in zip(saved.networks, model.networks[:3], strict=True):
        for name, weights in before.state.items():
            np.testing.assert_array_equal(weights, after.state[name])


def test_a_checkpoint_from_other_molecules_is_refused(demo_graphs, tmp_path):
    table, train, val = demo_graphs
    checkpoint = tmp_path / "mpnn.checkpoint"
    MPNNModel().fit(table, train, val, checkpoint=checkpoint, **TINY)
    with pytest.raises(ValueError, match="different training and validation molecules"):
        MPNNModel().fit(table, val, train, checkpoint=checkpoint, **TINY)


def test_train_all_removes_the_checkpoint_once_the_model_is_saved(trained):
    path, _split = trained
    assert not path.with_name("mpnn.checkpoint").exists()


def test_an_element_without_a_head_gets_nan(trained, synthetic_h5_path):
    path, _split = trained
    model = load_model(path)
    molecule = QM9sDataset(synthetic_h5_path).get_molecule(1)
    sites = [dataclasses.replace(molecule.sites[0], element="S"), *molecule.sites[1:]]
    pred = model.predict_molecule(dataclasses.replace(molecule, sites=sites))
    assert np.isnan(pred[0]).all()
    assert np.isfinite(pred[1:]).all()


def test_mpnn_appears_in_the_beta_menu(trained, synthetic_h5_path):
    pytest.importorskip("rdkit")
    from rpfr_visualizer.io.providers import HDF5Provider
    from rpfr_visualizer.viz.explorer import ExplorerController

    path, split = trained
    controller = ExplorerController(
        HDF5Provider(synthetic_h5_path), max_stats_molecules=2, models_dir=path.parent
    )
    assert "mpnn" in controller.available_beta_sources()
    controller.load(split.test[0])
    controller.use_beta_source("mpnn")
    assert controller.state.mol_a is not None
    assert controller.state.mol_a.molecule.source == "model:mpnn"


def test_mpnn_trains_on_the_real_subsample(subsample_h5_path, tmp_path):
    if subsample_h5_path is None:
        pytest.skip("Local 1% subsample not found")
    pytest.importorskip("torch")
    split = split_hdf5(subsample_h5_path, n_train=1000, n_test=240)
    options = {**TINY, "hidden": (32,), "layers": (2,), "lr": (3e-3,), "max_epochs": 8}
    (path,) = train_all(
        ["mpnn"], subsample_h5_path, split, tmp_path, log=lambda _m: None, options={"mpnn": options}
    )
    test = load_model(path).meta["test"]
    assert test["C"]["r2_ref"] > 0.5
    assert test["H"]["coverage"] == 1.0


def test_graph_predictions_line_up_with_site_rows(trained, synthetic_h5_path):
    """predict_sites matches a network's atoms to site rows by key and atom index,
    so an MPNN is scored on exactly the sites the site-table models are."""
    from rpfr_visualizer.empirical import SiteTable
    from rpfr_visualizer.empirical.train import predict_sites

    path, split = trained
    model = load_model(path)
    keys = [*split.train, *split.val, *split.test]
    sites = SiteTable.from_hdf5(synthetic_h5_path, keys)
    graphs = GraphTable.from_hdf5(synthetic_h5_path, list(reversed(keys)))  # other order
    rows = np.flatnonzero(sites.has_graph)
    got = predict_sites(model, sites, rows, graphs=graphs)

    dataset = QM9sDataset(synthetic_h5_path)
    for row, values in zip(rows, got, strict=True):
        key = sites.molecule_keys[sites.site_molecule[row]]
        expected = model.predict_molecule(dataset.get_molecule(int(key)))[sites.site_atom[row]]
        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-6)


def test_trained_mpnn_carries_an_uncertainty_table(trained):
    path, _split = trained
    unc = load_model(path).meta["uncertainty"]
    assert unc["strata"] == "element x match radius"


def test_a_coarse_mpnn_trains_one_network_per_coarse_temperature(synthetic_h5_path, tmp_path):
    pytest.importorskip("torch")
    from rpfr_visualizer.io.temperature_grids import grid_temperatures

    split = split_hdf5(synthetic_h5_path, n_train=1, n_test=1)
    (path,) = train_all(
        ["mpnn"],
        synthetic_h5_path,
        split,
        tmp_path,
        log=lambda _m: None,
        options={"mpnn": TINY},
        grid="coarse",
    )
    model = load_model(path)
    coarse = grid_temperatures(model.output_temperatures, "coarse")
    assert path.name == "mpnn_coarse.npz"
    assert len(model.networks) == len(coarse) < len(model.output_temperatures)
    assert not (tmp_path / "mpnn_coarse.checkpoint").exists()
