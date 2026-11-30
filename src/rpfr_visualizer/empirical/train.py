"""Fit, tune and score empirical models against a shared split.

The protocol is fixed so models stay comparable: fit on the training
molecules, pick hyperparameters by validation error, then score once on the
test molecules. The test set is never seen before that last step, and the
model is *not* refitted on train + validation afterwards -- the saved model is
exactly the one the test score describes.

After fitting, every model is evaluated through the same per-site path
(:func:`evaluate_model`): validation and test scores, and an uncertainty table
-- σ per element and match radius, measured on validation -- against the
training environments recorded beside the split (:mod:`.uncertainty`).
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rpfr_visualizer.empirical.base import (
    MODEL_KINDS,
    EmpiricalModel,
    GraphTableModel,
    SiteTableModel,
)
from rpfr_visualizer.empirical.graphs import GraphTable
from rpfr_visualizer.empirical.metrics import (
    REFERENCE_TEMPERATURE,
    reference_column,
    site_metrics,
)
from rpfr_visualizer.empirical.sites import N_RADII, SiteTable
from rpfr_visualizer.empirical.split import SPLIT_FILENAME, DatasetSplit
from rpfr_visualizer.empirical.uncertainty import (
    ALL_RADII,
    COVERAGE_FILENAME,
    EnvironmentCoverage,
    uncertainty_table,
)
from rpfr_visualizer.io.temperature_grids import DEFAULT_GRID, check_level, grid_columns


@dataclass(frozen=True)
class SplitRows:
    """Each split's part of a table: usable site rows, or molecules for a graph table."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def split_rows(table: SiteTable | GraphTable, split: DatasetSplit) -> SplitRows:
    """Which rows of *table* (molecules, for a :class:`GraphTable`) are in each part."""
    pick = table.molecules_for if isinstance(table, GraphTable) else table.rows_for
    return SplitRows(train=pick(split.train), val=pick(split.val), test=pick(split.test))


def _split_keys(split: DatasetSplit) -> list[str]:
    return sorted({*split.train, *split.val, *split.test}, key=str)


def read_split_table(
    path: Path | str,
    split: DatasetSplit,
    *,
    progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
) -> SiteTable:
    """Read every split molecule's sites from *path* in one pass."""
    return SiteTable.from_hdf5(path, _split_keys(split), progress=progress)


def read_split_graphs(
    path: Path | str,
    split: DatasetSplit,
    *,
    progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
) -> GraphTable:
    """Read every split molecule's graph from *path* in one pass."""
    return GraphTable.from_hdf5(path, _split_keys(split), progress=progress)


def _table_kind(cls: type[EmpiricalModel]) -> type[SiteTable] | type[GraphTable]:
    """Which table a model kind is trained from."""
    if issubclass(cls, SiteTableModel):
        return SiteTable
    if issubclass(cls, GraphTableModel):
        return GraphTable
    raise ValueError(f"{cls.kind!r} is trained from neither a site table nor a graph table")


def train_model(
    kind: str,
    table: SiteTable | GraphTable,
    split: DatasetSplit,
    *,
    name: str | None = None,
    rows: SplitRows | None = None,
    data_file: str | None = None,
    options: Mapping[str, Any] | None = None,
    log: Callable[[str], None] | None = None,
) -> EmpiricalModel:
    """Fit one model kind with validation tuning, and score it on test.

    *table* is a :class:`SiteTable` for the descriptor models and a
    :class:`GraphTable` for the graph models. *options* are passed to the
    model's ``fit`` (a graph model also gets *log*). The scores land in
    ``model.meta["validation"]`` and ``model.meta["test"]``.
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"Unknown model kind {kind!r}. Known: {', '.join(sorted(MODEL_KINDS))}")
    cls = MODEL_KINDS[kind]
    wanted = _table_kind(cls)
    if not isinstance(table, wanted):
        raise ValueError(f"{kind!r} is trained from a {wanted.__name__}")
    reason = cls.unavailable_reason()
    if reason is not None:
        raise ValueError(reason)
    rows = rows or split_rows(table, split)
    if rows.train.size == 0:
        raise ValueError("No usable training sites: is the split from this file?")

    model = cls(name=name)
    options = dict(options or {})
    if isinstance(model, SiteTableModel) and isinstance(table, SiteTable):
        model.fit(table, rows.train, rows.val, **options)

        def sites(part: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return table.y[part], model.predict_table(table, part), table.element[part]

    elif isinstance(model, GraphTableModel) and isinstance(table, GraphTable):
        model.fit(table, rows.train, rows.val, log=log, **options)
        usable = table.usable()

        def sites(part: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            atoms = table.atoms_of(part)
            keep = usable[atoms]
            pred = model.predict_graphs(table, part)[keep]
            return table.y[atoms[keep]], pred, table.element[atoms[keep]]

    else:  # pragma: no cover - _table_kind already matched the two
        raise AssertionError(kind)

    if not model.complete:
        # A worker that trained only part of the grid: another worker finishes
        # the model, and scores it then.
        return model

    def n_sites(part: np.ndarray) -> int:
        if isinstance(table, GraphTable):
            return int(table.usable()[table.atoms_of(part)].sum())
        return int(part.size)

    def score(part: np.ndarray) -> dict[str, Any]:
        if part.size == 0:
            return {}
        return site_metrics(*sites(part), table.temperatures)

    model.meta.update(
        {
            "label": cls.label,
            "temperatures": list(table.temperatures),
            "target": "1000 ln RPFR (per mil)",
            "split": {
                "fingerprint": split.fingerprint,
                "seed": split.seed,
                "sizes": split.sizes,
                "source": dict(split.source),
            },
            "data_file": data_file,
            "n_sites": {
                "train": n_sites(rows.train),
                "val": n_sites(rows.val),
                "test": n_sites(rows.test),
            },
            "validation": score(rows.val),
            "test": score(rows.test),
            "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )
    return model


def predict_sites(
    model: EmpiricalModel,
    sites: SiteTable,
    rows: np.ndarray,
    *,
    graphs: GraphTable | None = None,
) -> np.ndarray:
    """*model*'s ``1000 ln RPFR`` for *rows* of *sites*, whatever table it reads.

    A graph model is run on the molecules of *rows* in *graphs* (which must
    hold them) and its atoms are matched to the site rows by molecule key and
    atom index, so every kind is scored on exactly the same sites.
    """
    rows = np.asarray(rows, dtype=np.int64)
    n_temps = len(model.temperatures)
    if isinstance(model, SiteTableModel):
        return model.predict_table(sites, rows)
    if not isinstance(model, GraphTableModel):
        raise ValueError(f"{model.kind!r} reads neither a site table nor a graph table")
    if graphs is None:
        raise ValueError(f"{model.kind!r} needs the molecular graphs to be evaluated")
    out = np.full((rows.size, n_temps), np.nan)
    if rows.size == 0:
        return out
    where = {key: i for i, key in enumerate(graphs.molecule_keys)}
    site_keys = np.array([sites.molecule_keys[m] for m in sites.site_molecule[rows]], dtype=object)
    gmol = np.array([where.get(k, -1) for k in site_keys], dtype=np.int64)
    known = gmol >= 0
    known[known] &= graphs.has_graph[gmol[known]]
    molecules = np.unique(gmol[known])
    if molecules.size == 0:
        return out
    pred_atoms = np.full((graphs.n_atoms, n_temps), np.nan)
    pred_atoms[graphs.atoms_of(molecules)] = model.predict_graphs(graphs, molecules)
    atom = graphs.atom_ptr[gmol[known]] + sites.site_atom[rows[known]]
    out[known] = pred_atoms[atom]
    return out


def ensure_coverage(
    out_dir: Path | str,
    split: DatasetSplit,
    sites: SiteTable | None,
    *,
    read: Callable[[], SiteTable] | None = None,
    log: Callable[[str], None] = print,
) -> EnvironmentCoverage:
    """The training environments of *split*, from *out_dir* or recorded now.

    Reuses ``environments.npz`` when it was made from this split. Otherwise it
    is built from the training rows of *sites* (or of the table *read*
    returns, when *sites* lacks the training molecules) and saved.
    """
    path = Path(out_dir) / COVERAGE_FILENAME
    if path.exists():
        try:
            found = EnvironmentCoverage.load(path)
            if found.split_fingerprint == split.fingerprint:
                return found
        except (OSError, ValueError, KeyError):
            pass
    table = sites
    if table is None or table.rows_for(split.train[:1]).size == 0:
        if read is None:
            raise ValueError("The training molecules are needed to record their environments")
        log("reading the training molecules to record their environments ...")
        table = read()
    coverage = EnvironmentCoverage.from_table(
        table, table.rows_for(split.train), split_fingerprint=split.fingerprint
    )
    coverage.save(path)
    log(f"recorded the environments of {coverage.n_sites:,} training sites in {path}")
    return coverage


def evaluate_model(
    model: EmpiricalModel,
    sites: SiteTable,
    split: DatasetSplit,
    *,
    coverage: EnvironmentCoverage | None = None,
    graphs: GraphTable | None = None,
) -> None:
    """Score *model* on validation and test, and measure its uncertainty.

    Overwrites ``meta["validation"]``, ``meta["test"]`` and
    ``meta["uncertainty"]``; refits nothing. *sites* must hold the validation
    and test molecules. Without *coverage* the uncertainty is per element only.
    """
    temps = tuple(model.output_temperatures)
    if len(temps) != len(sites.temperatures) or not np.allclose(temps, sites.temperatures):
        raise ValueError(f"{model.name!r} predicts on another temperature grid than this file")
    parts = {"validation": sites.rows_for(split.val), "test": sites.rows_for(split.test)}
    for label, rows in parts.items():
        if rows.size == 0:
            model.meta[label] = {}
            continue
        pred = model.to_output_grid(predict_sites(model, sites, rows, graphs=graphs))
        model.meta[label] = site_metrics(sites.y[rows], pred, sites.element[rows], temps)
        if label == "validation":
            radii = coverage.match_radius_table(sites, rows) if coverage is not None else None
            model.meta["uncertainty"] = uncertainty_table(
                sites.y[rows],
                pred,
                sites.element[rows],
                radii,
                split_fingerprint=coverage.split_fingerprint if coverage is not None else "",
            )
    model.meta["metrics"] = "sigma"


def train_all(
    kinds: Sequence[str],
    data: Path | str,
    split: DatasetSplit,
    out_dir: Path | str,
    *,
    progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
    log: Callable[[str], None] = print,
    options: Mapping[str, Mapping[str, Any]] | None = None,
    grid: str = DEFAULT_GRID,
) -> list[Path]:
    """Read *data* once, train every kind in *kinds*, save each into *out_dir*.

    *options* maps a kind to keyword arguments for its ``fit``. Each table the
    kinds need (sites, graphs) is read once and shared.

    *grid* (``fine``, ``medium`` or ``coarse``) is the temperature level the
    models are fitted on. Below ``fine`` a model predicts the rest of the
    stored grid by interpolation in 1/T, is scored there like any other, and
    is saved as ``<kind>_<grid>`` so it sits beside the fine one.
    """
    grid = check_level(grid)
    out = Path(out_dir)
    classes = []
    for kind in kinds:
        if kind not in MODEL_KINDS:
            known = ", ".join(sorted(MODEL_KINDS))
            raise ValueError(f"Unknown model kind {kind!r}. Known: {known}")
        reason = MODEL_KINDS[kind].unavailable_reason()
        if reason is not None:
            raise ValueError(reason)
        classes.append(MODEL_KINDS[kind])
    tables: dict[type, tuple[SiteTable | GraphTable, SplitRows]] = {}
    # The site table is read for every run: it holds the environments the
    # uncertainty is stratified by, and the sites every model is scored on.
    for table_kind in dict.fromkeys([SiteTable, *(_table_kind(cls) for cls in classes)]):
        table: SiteTable | GraphTable
        if table_kind is SiteTable:
            table = read_split_table(data, split, progress=progress)
            rows = split_rows(table, split)
            log(
                f"{len(table):,} sites from {len(table.molecule_keys):,} molecules; "
                f"usable: {rows.train.size:,} train, {rows.val.size:,} val, "
                f"{rows.test.size:,} test"
            )
        else:
            table = read_split_graphs(data, split, progress=progress)
            rows = split_rows(table, split)
            log(
                f"{len(table):,} molecular graphs, {table.edge_index.shape[1] // 2:,} bonds; "
                f"usable: {rows.train.size:,} train, {rows.val.size:,} val, "
                f"{rows.test.size:,} test molecules"
            )
        tables[table_kind] = (table, rows)
    split_path = out / SPLIT_FILENAME
    if not split_path.exists() or DatasetSplit.load(split_path).fingerprint != split.fingerprint:
        split.save(split_path)
    sites = tables[SiteTable][0]
    assert isinstance(sites, SiteTable)
    coverage = ensure_coverage(out, split, sites, log=log)
    graph_entry = tables.get(GraphTable)
    graphs = graph_entry[0] if graph_entry is not None else None
    saved = []
    for kind, cls in zip(kinds, classes, strict=True):
        table, rows = tables[_table_kind(cls)]
        name = kind if grid == DEFAULT_GRID else f"{kind}_{grid}"
        columns = grid_columns(table.temperatures, grid)
        if grid != DEFAULT_GRID:
            table = table.on_columns(columns)
        log(f"training {name} on {len(columns)} of {len(sites.temperatures)} temperatures ...")
        fit_options = dict((options or {}).get(kind) or {})
        checkpoint = out / f"{name}.checkpoint" if cls.resumable else None
        if checkpoint is not None:
            fit_options.setdefault("checkpoint", checkpoint)
            log(f"  checkpoint {fit_options['checkpoint']} (re-run the same command to resume)")
        model = train_model(
            kind,
            table,
            split,
            name=name,
            rows=rows,
            data_file=Path(data).name,
            options=fit_options,
            log=log,
        )
        model.meta["grid"] = grid
        if grid != DEFAULT_GRID:
            model.meta["output_temperatures"] = list(sites.temperatures)
            model.meta["label"] = f"{cls.label} ({grid} grid)"
        if not model.complete:
            log(f"{kind}: this worker's part is done; the last worker to finish saves the model")
            continue
        evaluate_model(
            model,
            sites,
            split,
            coverage=coverage,
            graphs=graphs if isinstance(graphs, GraphTable) else None,
        )
        path = model.save(out / f"{model.name}.npz")
        log(format_scores(model.meta))
        log(f"saved {path}")
        # The model file now holds everything the checkpoint did, and scores.
        if checkpoint is not None and fit_options["checkpoint"] == checkpoint:
            checkpoint.unlink(missing_ok=True)
        saved.append(path)
    return saved


def evaluate_saved(
    data: Path | str,
    directory: Path | str,
    names: Sequence[str] | None = None,
    *,
    progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Re-score saved models with the current metrics and add their uncertainty.

    Nothing is refitted: each model in *directory* (or just *names*) predicts
    the validation and test molecules of the split saved there, and its file is
    rewritten with the new scores and uncertainty table. The training
    environments are recorded first if they are not there yet, which reads the
    training molecules once.
    """
    from rpfr_visualizer.empirical.store import ModelStore

    store = ModelStore(directory)
    split = store.split
    if split is None:
        raise ValueError(f"No {SPLIT_FILENAME} in {directory}: the models' split is needed")
    infos = store.infos()
    wanted = list(names) if names else list(infos)
    missing = [n for n in wanted if n not in infos]
    if missing:
        raise ValueError(f"No loadable model {', '.join(missing)} in {directory}")
    coverage = ensure_coverage(
        directory,
        split,
        None,
        read=lambda: SiteTable.from_hdf5(data, sorted(split.train, key=str), progress=progress),
        log=log,
    )
    held_out = sorted({*split.val, *split.test}, key=str)
    sites = SiteTable.from_hdf5(data, held_out, progress=progress)
    graphs: GraphTable | None = None
    saved = []
    for name in wanted:
        info = infos[name]
        trained_on = (info.meta.get("split") or {}).get("fingerprint")
        if trained_on != split.fingerprint:
            log(f"{name}: trained on another split than {SPLIT_FILENAME}; skipped")
            continue
        model = store.get(name)
        if isinstance(model, GraphTableModel) and graphs is None:
            graphs = GraphTable.from_hdf5(data, held_out, progress=progress)
        log(f"evaluating {name} ...")
        evaluate_model(model, sites, split, coverage=coverage, graphs=graphs)
        model.meta["evaluated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec="seconds"
        )
        model._write(info.path)
        log(format_scores(model.meta))
        saved.append(info.path)
    store.refresh()
    return saved


def format_uncertainty(meta: dict[str, Any]) -> str:
    """σ at ~298 K for each element and match radius (validation sites in brackets)."""
    table = meta.get("uncertainty") or {}
    cells = table.get("cells") or {}
    if not cells:
        return ""
    col = reference_column(_output_grid(meta))
    radii = [str(r) for r in range(N_RADII, -1, -1)]
    lines = ["  uncertainty — validation σ (‰) at ~298 K by match radius R5 … R0 [sites]"]
    for element, by_radius in cells.items():
        parts = []
        for radius in radii:
            cell = by_radius.get(radius)
            if cell is not None:
                parts.append(f"R{radius} {cell['rmse'][col]:.3g} [{cell['n']:,}]")
        overall = by_radius.get(ALL_RADII)
        if overall is not None:
            parts.append(f"all {overall['rmse'][col]:.3g}")
        lines.append(f"  {element:<3}" + "  ".join(parts))
    return "\n".join(lines)


def _output_grid(meta: dict[str, Any]) -> list[float]:
    return list(
        meta.get("output_temperatures") or meta.get("temperatures") or [REFERENCE_TEMPERATURE]
    )


def format_scores(meta: dict[str, Any]) -> str:
    """A short table of test σ, bias, MAE and R² at the reference temperature."""
    lines = [f"{meta.get('label', '')} — test set, 1000 ln RPFR (‰) at ~298 K"]
    lines.append(f"  {'el':<3}{'sites':>9}{'σ':>9}{'bias':>9}{'MAE':>9}{'R²':>8}  hyperparameters")
    hyper = meta.get("hyperparameters", {})
    # Per element for the baselines; one shared setting for a network.
    shared = {k: v for k, v in hyper.items() if not isinstance(v, dict)}
    for element, entry in meta.get("test", {}).items():
        if "rmse_ref" not in entry:
            continue
        params = ", ".join(
            f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in (hyper.get(element) if element in hyper else shared).items()
        )
        lines.append(
            f"  {element:<3}{entry['n_sites']:>9,}{entry['rmse_ref']:>9.3f}"
            f"{entry.get('bias_ref', float('nan')):>+9.3f}{entry['mae_ref']:>9.3f}"
            f"{entry['r2_ref']:>8.4f}  {params}"
        )
    return "\n".join(lines)


__all__ = [
    "SplitRows",
    "ensure_coverage",
    "evaluate_model",
    "evaluate_saved",
    "format_scores",
    "format_uncertainty",
    "predict_sites",
    "read_split_graphs",
    "read_split_table",
    "split_rows",
    "train_all",
    "train_model",
]
