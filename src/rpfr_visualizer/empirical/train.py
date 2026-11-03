"""Fit, tune and score empirical models against a shared split.

The protocol is fixed so models stay comparable: fit on the training
molecules, pick hyperparameters by validation error, then score once on the
test molecules. The test set is never seen before that last step, and the
model is *not* refitted on train + validation afterwards -- the saved model is
exactly the one the test score describes.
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
from rpfr_visualizer.empirical.metrics import site_metrics
from rpfr_visualizer.empirical.sites import SiteTable
from rpfr_visualizer.empirical.split import SPLIT_FILENAME, DatasetSplit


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
            "target": "1000 ln beta (per mil)",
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


def train_all(
    kinds: Sequence[str],
    data: Path | str,
    split: DatasetSplit,
    out_dir: Path | str,
    *,
    progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
    log: Callable[[str], None] = print,
    options: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Path]:
    """Read *data* once, train every kind in *kinds*, save each into *out_dir*.

    *options* maps a kind to keyword arguments for its ``fit``. Each table the
    kinds need (sites, graphs) is read once and shared.
    """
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
    for table_kind in dict.fromkeys(_table_kind(cls) for cls in classes):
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
    saved = []
    for kind, cls in zip(kinds, classes, strict=True):
        log(f"training {kind} ...")
        table, rows = tables[_table_kind(cls)]
        fit_options = dict((options or {}).get(kind) or {})
        checkpoint = out / f"{kind}.checkpoint" if cls.resumable else None
        if checkpoint is not None:
            fit_options.setdefault("checkpoint", checkpoint)
            log(f"  checkpoint {fit_options['checkpoint']} (re-run the same command to resume)")
        model = train_model(
            kind,
            table,
            split,
            rows=rows,
            data_file=Path(data).name,
            options=fit_options,
            log=log,
        )
        if not model.complete:
            log(f"{kind}: this worker's part is done; the last worker to finish saves the model")
            continue
        path = model.save(out / f"{model.name}.npz")
        log(format_scores(model.meta))
        log(f"saved {path}")
        # The model file now holds everything the checkpoint did, and scores.
        if checkpoint is not None and fit_options["checkpoint"] == checkpoint:
            checkpoint.unlink(missing_ok=True)
        saved.append(path)
    return saved


def format_scores(meta: dict[str, Any]) -> str:
    """A short table of test MAE / RMSE / R² at the reference temperature."""
    lines = [f"{meta.get('label', '')} — test set, 1000 ln β (‰) at ~298 K"]
    lines.append(f"  {'el':<3}{'sites':>9}{'MAE':>9}{'RMSE':>9}{'R²':>8}  hyperparameters")
    hyper = meta.get("hyperparameters", {})
    # Per element for the baselines; one shared setting for a network.
    shared = {k: v for k, v in hyper.items() if not isinstance(v, dict)}
    for element, entry in meta.get("test", {}).items():
        if "mae_ref" not in entry:
            continue
        params = ", ".join(
            f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in (hyper.get(element) if element in hyper else shared).items()
        )
        lines.append(
            f"  {element:<3}{entry['n_sites']:>9,}{entry['mae_ref']:>9.3f}"
            f"{entry['rmse_ref']:>9.3f}{entry['r2_ref']:>8.4f}  {params}"
        )
    return "\n".join(lines)


__all__ = [
    "SplitRows",
    "format_scores",
    "read_split_graphs",
    "read_split_table",
    "split_rows",
    "train_all",
    "train_model",
]
