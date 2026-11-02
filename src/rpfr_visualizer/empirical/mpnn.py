"""Message-passing neural network over the molecular graph.

Atoms are nodes and bonds are edges (:mod:`.graphs`). Each atom starts from its
element, degree, hybridization, aromaticity and hydrogen count; each bond
carries its type and its length. A few rounds of message passing let every
atom see its neighbourhood, and then an element-specific head reads off
``1000 ln β`` at every grid temperature at once::

    h⁰ = embed(atom features)
    hᵏ⁺¹ = norm(hᵏ + update(hᵏ, Σ_neighbours message(hᵏ, h_nb, bond)))
    1000 ln β = mean_e + std_e · head_e(hᴸ)

The target is standardised per element and temperature on the training
sites, so an H site (hundreds of ‰) and a C site (tens) weigh alike in the
loss, and validation scores each element in its own standard deviations
before averaging.

Validation early-stops each run and picks ``hidden``, ``layers`` and ``lr``
from a small grid. torch is an optional dependency (the ``models`` extra) and
is imported only inside the methods that train or run the network.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from rpfr_visualizer.empirical.base import GraphTableModel, register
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


@register
class MPNNModel(GraphTableModel):
    """Per-atom ``1000 ln β`` from a message-passing network, one head per element."""

    kind = "mpnn"
    label = "MPNN"
    requires = ("torch",)
    requires_extra = "models"

    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self.elements: tuple[str, ...] = ()
        self.mean = np.zeros((0, 0))
        self.std = np.zeros((0, 0))
        self.state: dict[str, np.ndarray] = {}
        self._net: MPNNNet | None = None

    def _element_index(self, elements: np.ndarray) -> np.ndarray:
        """Head index for each element symbol; -1 for one with no head."""
        index = np.full(elements.shape, -1, dtype=np.int64)
        for k, element in enumerate(self.elements):
            index[elements == element] = k
        return index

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
    ) -> None:
        from rpfr_visualizer.empirical import _torch_mpnn as tm

        run_on = tm.resolve_device(device)
        usable = graphs.usable()
        train_atoms = graphs.atoms_of(train)
        train_atoms = train_atoms[usable[train_atoms]]
        if train_atoms.size == 0:
            raise ValueError("No usable training sites for the MPNN")
        self.elements = tuple(sorted(set(graphs.element[train_atoms].tolist())))
        index = self._element_index(graphs.element)
        y_train, i_train = graphs.y[train_atoms], index[train_atoms]
        self.mean = np.stack(
            [y_train[i_train == k].mean(axis=0) for k in range(len(self.elements))]
        )
        std = np.stack([y_train[i_train == k].std(axis=0) for k in range(len(self.elements))])
        self.std = np.where(std > _MIN_STD, std, 1.0)

        weight = usable & (index >= 0)
        safe = np.maximum(index, 0)
        z = np.where(weight[:, None], (graphs.y - self.mean[safe]) / self.std[safe], 0.0)
        z = np.nan_to_num(z).astype(np.float32)

        if log is not None:
            log(f"  device {run_on}; {len(hidden) * len(layers) * len(lr)} settings to try")
        target = val if val.size else train
        trials: list[dict[str, Any]] = []
        best: tuple[Any, dict[str, Any]] | None = None
        for h in hidden:
            for n_layers in layers:
                for rate in lr:
                    run = tm.train_run(
                        graphs,
                        np.asarray(train, dtype=np.int64),
                        np.asarray(target, dtype=np.int64),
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
                    )
                    trial = {
                        "hidden": int(h),
                        "layers": int(n_layers),
                        "lr": float(rate),
                        "val_score": run.val_score,
                        "best_epoch": run.best_epoch,
                        "epochs": run.epochs,
                    }
                    trials.append(trial)
                    if best is None or run.val_score < best[1]["val_score"]:
                        best = (run, trial)
        assert best is not None
        run, chosen = best
        self.state = {name: tensor.numpy().astype(np.float32) for name, tensor in run.state.items()}
        self.meta["temperatures"] = list(graphs.temperatures)
        self.meta["architecture"] = {
            "features": GRAPH_FEATURES,
            "n_atom_features": int(graphs.x.shape[1]),
            "n_edge_features": int(graphs.edge_attr.shape[1]),
            "hidden": chosen["hidden"],
            "layers": chosen["layers"],
            "elements": list(self.elements),
        }
        self.meta["hyperparameters"] = {
            "hidden": chosen["hidden"],
            "layers": chosen["layers"],
            "lr": chosen["lr"],
            "epoch": chosen["best_epoch"],
        }
        self.meta["training"] = {
            "device": str(run_on),
            "max_epochs": max_epochs,
            "patience": patience,
            "batch_size": batch_size,
            "seed": seed,
            "selection": "validation MAE in per-element standard deviations",
        }
        self.meta["search"] = trials
        self._net = None

    def _network(self) -> MPNNNet:
        """The network on the CPU, built from :attr:`state` on first use."""
        if self._net is None:
            import torch

            from rpfr_visualizer.empirical._torch_mpnn import MPNNNet

            arch = self.meta["architecture"]
            net = MPNNNet(
                n_atom_features=int(arch["n_atom_features"]),
                n_edge_features=int(arch["n_edge_features"]),
                hidden=int(arch["hidden"]),
                layers=int(arch["layers"]),
                n_elements=len(self.elements),
                n_outputs=len(self.temperatures),
            )
            net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in self.state.items()})
            self._net = net.eval()
        return self._net

    def predict_graphs(self, graphs: GraphTable, molecules: np.ndarray) -> np.ndarray:
        import torch

        from rpfr_visualizer.empirical._torch_mpnn import predict_standardised

        molecules = np.asarray(molecules, dtype=np.int64)
        index = self._element_index(graphs.element)
        z = predict_standardised(self._network(), graphs, molecules, index, torch.device("cpu"))
        atoms = graphs.atoms_of(molecules)
        mine = index[atoms]
        safe = np.maximum(mine, 0)
        out: np.ndarray = z.astype(np.float64) * self.std[safe] + self.mean[safe]
        out[mine < 0] = np.nan
        return out

    # ----------------------------------------------------------- persistence

    def _arrays(self) -> dict[str, np.ndarray]:
        arrays = {f"net/{name}": value for name, value in self.state.items()}
        arrays["norm/mean"] = self.mean
        arrays["norm/std"] = self.std
        return arrays

    def _restore(self, arrays: Mapping[str, np.ndarray]) -> None:
        arch = self.meta.get("architecture", {})
        if arch.get("features") != GRAPH_FEATURES:
            raise ValueError(
                f"This MPNN was trained on graph features {arch.get('features')!r}; "
                f"this version builds {GRAPH_FEATURES!r}. Retrain it."
            )
        self.elements = tuple(arch["elements"])
        self.mean = np.asarray(arrays["norm/mean"], dtype=np.float64)
        self.std = np.asarray(arrays["norm/std"], dtype=np.float64)
        self.state = {
            name.removeprefix("net/"): np.asarray(value, dtype=np.float32)
            for name, value in arrays.items()
            if name.startswith("net/")
        }
        self._net = None


__all__ = ["HIDDEN", "LAYERS", "LEARNING_RATES", "MPNNModel"]
