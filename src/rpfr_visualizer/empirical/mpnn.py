"""Message-passing neural networks over the molecular graph, one per temperature.

Atoms are nodes and bonds are edges (:mod:`.graphs`). Each atom starts from its
element, degree, hybridization, aromaticity and hydrogen count; each bond
carries its type and its length. A few rounds of message passing let every
atom see its neighbourhood, and then an element-specific head reads off
``1000 ln β``::

    h⁰ = embed(atom features)
    hᵏ⁺¹ = norm(hᵏ + update(hᵏ, Σ_neighbours message(hᵏ, h_nb, bond)))
    1000 ln β(T) = mean_e(T) + std_e(T) · head_e(hᴸ)

By default every grid temperature gets its own network, trained, early-stopped
and selected on validation independently of the others; one file holds them
all and :meth:`MPNNModel.predict_graphs` stacks their outputs. (With
``per_temperature=False`` a single network predicts every temperature at once.)

The target is standardised per element and temperature on the training
sites, so an H site (hundreds of ‰) and a C site (tens) weigh alike in the
loss, and validation scores each element in its own standard deviations
before averaging.

Training a network per temperature on the full file takes days, so after each
one finishes the model so far is written to a checkpoint, and a run started
again with the same checkpoint picks up where the last one stopped.

torch is an optional dependency (the ``models`` extra) and is imported only
inside the methods that train or run the networks.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rpfr_visualizer.empirical.base import GraphTableModel, load_model, register
from rpfr_visualizer.empirical.graphs import GRAPH_FEATURES, GraphTable

if TYPE_CHECKING:
    from rpfr_visualizer.empirical._torch_mpnn import MPNNNet

HIDDEN: tuple[int, ...] = (64, 128)
LAYERS: tuple[int, ...] = (3, 4)
LEARNING_RATES: tuple[float, ...] = (1e-3, 3e-4)
MAX_EPOCHS = 200
PATIENCE = 20
BATCH_SIZE = 64

#: A standard deviation below this is treated as no spread at all.
_MIN_STD = 1e-6


@dataclass
class TemperatureNetwork:
    """One network and the grid columns it predicts.

    Attributes:
        columns: Indices into the temperature grid, in output order.
        hidden: Hidden size.
        layers: Message-passing rounds.
        mean: Per-element target mean, ``(n_elements, len(columns))``.
        std: Per-element target standard deviation, same shape.
        state: The weights, by parameter name.
        record: How it was chosen: settings, best epoch, validation score, search.
    """

    columns: tuple[int, ...]
    hidden: int
    layers: int
    mean: np.ndarray
    std: np.ndarray
    state: dict[str, np.ndarray]
    record: dict[str, Any] = field(default_factory=dict)
    net: MPNNNet | None = None


def _data_fingerprint(graphs: GraphTable, train: np.ndarray, val: np.ndarray) -> str:
    """Identifies the training data, so a checkpoint is not resumed on other data."""
    digest = hashlib.sha256()
    for part in (train, val):
        digest.update("\n".join(sorted(graphs.molecule_keys[i] for i in part)).encode())
        digest.update(b"|")
    digest.update(repr(tuple(graphs.temperatures)).encode())
    return digest.hexdigest()[:16]


def _summary(values: Sequence[Any]) -> Any:
    """One value if every network agrees, else the distinct values joined by '/'."""
    distinct = list(dict.fromkeys(values))
    return distinct[0] if len(distinct) == 1 else "/".join(f"{v:g}" for v in distinct)


@register
class MPNNModel(GraphTableModel):
    """Per-atom ``1000 ln β`` from message-passing networks, one head per element."""

    kind = "mpnn"
    label = "MPNN"
    requires = ("torch",)
    requires_extra = "models"
    resumable = True

    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.elements: tuple[str, ...] = ()
        self.networks: list[TemperatureNetwork] = []

    def _element_index(self, elements: np.ndarray) -> np.ndarray:
        """Head index for each element symbol; -1 for one with no head."""
        index = np.full(elements.shape, -1, dtype=np.int64)
        for k, element in enumerate(self.elements):
            index[elements == element] = k
        return index

    @property
    def complete(self) -> bool:
        """Whether every grid temperature has a network."""
        covered = {c for network in self.networks for c in network.columns}
        return covered == set(range(len(self.temperatures)))

    def fit(
        self,
        graphs: GraphTable,
        train: np.ndarray,
        val: np.ndarray,
        *,
        log: Callable[[str], None] | None = None,
        hidden: Sequence[int] = HIDDEN,
        layers: Sequence[int] = LAYERS,
        lr: Sequence[float] = LEARNING_RATES,
        max_epochs: int = MAX_EPOCHS,
        patience: int = PATIENCE,
        batch_size: int = BATCH_SIZE,
        seed: int = 0,
        device: str | None = None,
        per_temperature: bool = True,
        checkpoint: Path | str | None = None,
    ) -> None:
        """Train, tune and select every network on *train* and *val*.

        Args:
            per_temperature: One network per grid temperature (the default), or
                one network for the whole grid.
            checkpoint: Written after each network; if it exists when training
                starts, its finished networks are kept and only the rest are
                trained. It must come from the same training and validation
                molecules, grid and features.
        """
        from rpfr_visualizer.empirical import _torch_mpnn as tm

        say = log or (lambda _message: None)
        run_on = tm.resolve_device(device)
        train = np.asarray(train, dtype=np.int64)
        target = np.asarray(val if np.size(val) else train, dtype=np.int64)
        usable = graphs.usable()
        train_atoms = graphs.atoms_of(train)
        train_atoms = train_atoms[usable[train_atoms]]
        if train_atoms.size == 0:
            raise ValueError("No usable training sites for the MPNN")
        self.elements = tuple(sorted(set(graphs.element[train_atoms].tolist())))
        index = self._element_index(graphs.element)
        weight = usable & (index >= 0)
        safe = np.maximum(index, 0)

        n_temps = len(graphs.temperatures)
        groups: list[tuple[int, ...]] = (
            [(k,) for k in range(n_temps)] if per_temperature else [tuple(range(n_temps))]
        )
        settings = {
            "hidden": [int(h) for h in hidden],
            "layers": [int(n) for n in layers],
            "lr": [float(r) for r in lr],
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "seed": seed,
            "per_temperature": per_temperature,
        }
        self.meta["temperatures"] = list(graphs.temperatures)
        self.meta["training"] = {
            "device": str(run_on),
            **settings,
            "selection": "validation MAE in per-element standard deviations",
            "data_fingerprint": _data_fingerprint(graphs, train, target),
        }
        self.meta["architecture"] = {
            "features": GRAPH_FEATURES,
            "n_atom_features": int(graphs.x.shape[1]),
            "n_edge_features": int(graphs.edge_attr.shape[1]),
            "elements": list(self.elements),
        }

        done = self._resume(checkpoint, say) if checkpoint is not None else {}
        self.networks = []
        n_grid = len(hidden) * len(layers) * len(lr)
        say(f"  device {run_on}; {len(groups)} networks x {n_grid} settings; {len(done)} resumed")
        started = time.monotonic()
        trained = 0
        for g, columns in enumerate(groups):
            if columns in done:
                self.networks.append(done[columns])
                continue
            temps = ", ".join(f"{graphs.temperatures[c]:g}" for c in columns[:3])
            temps += " ..." if len(columns) > 3 else ""
            label = f"[{g + 1}/{len(groups)}] T={temps} K "
            cols = list(columns)
            y_train, i_train = graphs.y[train_atoms][:, cols], index[train_atoms]
            mean = np.stack([y_train[i_train == k].mean(axis=0) for k in range(len(self.elements))])
            std = np.stack([y_train[i_train == k].std(axis=0) for k in range(len(self.elements))])
            std = np.where(std > _MIN_STD, std, 1.0)
            y = graphs.y[:, cols]
            z = np.where(weight[:, None], (y - mean[safe]) / std[safe], 0.0)
            z = np.nan_to_num(z).astype(np.float32)

            trials: list[dict[str, Any]] = []
            best: tuple[Any, dict[str, Any]] | None = None
            for h in hidden:
                for n_layers in layers:
                    for rate in lr:
                        run = tm.train_run(
                            graphs,
                            train,
                            target,
                            z=z,
                            weight=weight,
                            element=index,
                            n_elements=len(self.elements),
                            hidden=int(h),
                            layers=int(n_layers),
                            lr=float(rate),
                            max_epochs=max_epochs,
                            patience=patience,
                            batch_size=batch_size,
                            seed=seed,
                            device=run_on,
                            log=log,
                            label=label,
                        )
                        trial = {
                            "hidden": int(h),
                            "layers": int(n_layers),
                            "lr": float(rate),
                            "val_score": run.val_score,
                            "best_epoch": run.best_epoch,
                            "epochs": run.epochs,
                            "seconds": round(run.seconds, 1),
                        }
                        trials.append(trial)
                        if best is None or run.val_score < best[1]["val_score"]:
                            best = (run, trial)
            assert best is not None
            run, chosen = best
            self.networks.append(
                TemperatureNetwork(
                    columns=columns,
                    hidden=chosen["hidden"],
                    layers=chosen["layers"],
                    mean=mean,
                    std=std,
                    state={k: v.numpy().astype(np.float32) for k, v in run.state.items()},
                    record={**chosen, "search": trials},
                )
            )
            trained += 1
            if checkpoint is not None:
                self._update_meta()
                self._write(Path(checkpoint))
            elapsed = time.monotonic() - started
            left = sum(1 for c in groups[g + 1 :] if c not in done)
            say(
                f"{label}done; {trained} trained in {elapsed / 3600:.2f} h, "
                f"about {elapsed / trained * left / 3600:.1f} h to go"
            )
        self._update_meta()

    def _resume(self, checkpoint: Path | str, say: Callable[[str], None]) -> dict:
        """The finished networks of *checkpoint*, by columns, if it fits this run."""
        path = Path(checkpoint)
        if not path.exists():
            return {}
        prior = load_model(path)
        if not isinstance(prior, MPNNModel):
            raise ValueError(f"{path} is not an MPNN checkpoint")
        mine, theirs = self.meta["training"], prior.meta.get("training", {})
        for key, what in (
            ("data_fingerprint", "training and validation molecules"),
            ("per_temperature", "one network per temperature"),
        ):
            if theirs.get(key) != mine[key]:
                raise ValueError(
                    f"{path} was trained with different {what}; "
                    "delete it to start over, or train with the settings it was made with"
                )
        if prior.meta["architecture"]["features"] != GRAPH_FEATURES or prior.temperatures != tuple(
            self.meta["temperatures"]
        ):
            raise ValueError(f"{path} was made for other features or another temperature grid")
        if tuple(prior.elements) != self.elements:
            raise ValueError(f"{path} has heads for {prior.elements}, this run {self.elements}")
        for key in ("hidden", "layers", "lr", "max_epochs", "patience", "batch_size"):
            if theirs.get(key) != mine[key]:
                say(f"  note: {path.name} used {key}={theirs.get(key)}, this run {mine[key]}")
        return {network.columns: network for network in prior.networks}

    def _update_meta(self) -> None:
        nets = self.networks
        self.meta["architecture"]["networks"] = [
            {"columns": list(n.columns), "hidden": n.hidden, "layers": n.layers} for n in nets
        ]
        self.meta["hyperparameters"] = {
            "networks": len(nets),
            "hidden": _summary([n.hidden for n in nets]),
            "layers": _summary([n.layers for n in nets]),
            "lr": _summary([n.record.get("lr") for n in nets]),
        }
        self.meta["search"] = [{"columns": list(n.columns), **n.record} for n in nets]
        self.meta["complete"] = self.complete

    def _network(self, network: TemperatureNetwork) -> MPNNNet:
        """*network*'s module on the CPU, built from its weights on first use."""
        if network.net is None:
            import torch

            from rpfr_visualizer.empirical._torch_mpnn import MPNNNet

            arch = self.meta["architecture"]
            net = MPNNNet(
                n_atom_features=int(arch["n_atom_features"]),
                n_edge_features=int(arch["n_edge_features"]),
                hidden=network.hidden,
                layers=network.layers,
                n_elements=len(self.elements),
                n_outputs=len(network.columns),
            )
            net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in network.state.items()})
            network.net = net.eval()
        return network.net

    def predict_graphs(self, graphs: GraphTable, molecules: np.ndarray) -> np.ndarray:
        """Every network's output, stacked into ``(n_atoms, n_temperatures)``.

        A temperature with no network yet (an unfinished checkpoint) is NaN.
        """
        import torch

        from rpfr_visualizer.empirical._torch_mpnn import predict_standardised

        molecules = np.asarray(molecules, dtype=np.int64)
        index = self._element_index(graphs.element)
        atoms = graphs.atoms_of(molecules)
        mine = index[atoms]
        safe = np.maximum(mine, 0)
        out = np.full((atoms.size, len(self.temperatures)), np.nan)
        cpu = torch.device("cpu")
        for network in self.networks:
            z = predict_standardised(self._network(network), graphs, molecules, index, cpu)
            cols = list(network.columns)
            out[:, cols] = z.astype(np.float64) * network.std[safe] + network.mean[safe]
        out[mine < 0] = np.nan
        return out

    # ----------------------------------------------------------- persistence

    def _arrays(self) -> dict[str, np.ndarray]:
        arrays: dict[str, np.ndarray] = {}
        for g, network in enumerate(self.networks):
            prefix = f"n{g:03d}"
            arrays.update({f"{prefix}/net/{k}": v for k, v in network.state.items()})
            arrays[f"{prefix}/mean"] = network.mean
            arrays[f"{prefix}/std"] = network.std
        return arrays

    def _restore(self, arrays: Mapping[str, np.ndarray]) -> None:
        arch = self.meta.get("architecture", {})
        if arch.get("features") != GRAPH_FEATURES or "networks" not in arch:
            raise ValueError(
                f"This MPNN file was made by another version (graph features "
                f"{arch.get('features')!r}); this version builds {GRAPH_FEATURES!r}. Retrain it."
            )
        self.elements = tuple(arch["elements"])
        records = {tuple(r["columns"]): r for r in self.meta.get("search", [])}
        self.networks = []
        for g, spec in enumerate(arch["networks"]):
            prefix = f"n{g:03d}/"
            columns = tuple(int(c) for c in spec["columns"])
            record = {k: v for k, v in records.get(columns, {}).items() if k != "columns"}
            self.networks.append(
                TemperatureNetwork(
                    columns=columns,
                    hidden=int(spec["hidden"]),
                    layers=int(spec["layers"]),
                    mean=np.asarray(arrays[prefix + "mean"], dtype=np.float64),
                    std=np.asarray(arrays[prefix + "std"], dtype=np.float64),
                    state={
                        name.removeprefix(prefix + "net/"): np.asarray(value, dtype=np.float32)
                        for name, value in arrays.items()
                        if name.startswith(prefix + "net/")
                    },
                    record=record,
                )
            )


__all__ = ["HIDDEN", "LAYERS", "LEARNING_RATES", "MPNNModel", "TemperatureNetwork"]
