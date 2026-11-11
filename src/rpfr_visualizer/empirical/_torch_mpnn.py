"""The torch half of the MPNN model: the network and one training run.

Imported only from inside :mod:`rpfr_visualizer.empirical.mpnn`'s methods, so
that importing the package, opening the explorer and loading every other model
kind never needs torch.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from rpfr_visualizer.empirical.graphs import GraphBatch, GraphTable


def resolve_device(device: str | None = None) -> torch.device:
    """*device*, or the best available: CUDA, then Apple's MPS, then CPU."""
    if device and device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MessageLayer(nn.Module):
    """One round of message passing with a residual, normalised update."""

    def __init__(self, hidden: int, n_edge_features: int) -> None:
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * hidden + n_edge_features, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.update = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        messages = self.message(torch.cat([h[dst], h[src], edge_attr], dim=1))
        summed = torch.zeros_like(h).index_add_(0, dst, messages)
        out: torch.Tensor = self.norm(h + self.update(torch.cat([h, summed], dim=1)))
        return out


class MPNNNet(nn.Module):
    """Atom embedding, *layers* message-passing rounds, one output head per element.

    The heads share everything but their last layer: the output is
    ``(n_atoms, n_elements, n_outputs)`` and each atom reads its own element's
    slice, in standardised units.
    """

    def __init__(
        self,
        *,
        n_atom_features: int,
        n_edge_features: int,
        hidden: int,
        layers: int,
        n_elements: int,
        n_outputs: int,
    ) -> None:
        super().__init__()
        self.n_elements = n_elements
        self.n_outputs = n_outputs
        self.embed = nn.Linear(n_atom_features, hidden)
        self.layers = nn.ModuleList(MessageLayer(hidden, n_edge_features) for _ in range(layers))
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, n_elements * n_outputs)
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        element: torch.Tensor,
    ) -> torch.Tensor:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        out = self.head(h).view(-1, self.n_elements, self.n_outputs)
        picked: torch.Tensor = out[torch.arange(out.shape[0], device=out.device), element]
        return picked


def batch_tensors(
    batch: GraphBatch, element: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, ...]:
    """The network's inputs for *batch*; unknown elements (-1) read head 0."""
    return (
        torch.from_numpy(np.ascontiguousarray(batch.x, dtype=np.float32)).to(device),
        torch.from_numpy(np.ascontiguousarray(batch.edge_index)).to(device),
        torch.from_numpy(np.ascontiguousarray(batch.edge_attr, dtype=np.float32)).to(device),
        torch.from_numpy(np.maximum(element[batch.atoms], 0)).to(device),
    )


@torch.no_grad()
def predict_standardised(
    net: MPNNNet,
    graphs: GraphTable,
    molecules: np.ndarray,
    element: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 512,
) -> np.ndarray:
    """Standardised outputs for the atoms of *molecules*, in ``atoms_of`` order."""
    net.eval()
    parts = []
    for start in range(0, molecules.size, chunk):
        batch = graphs.batch(molecules[start : start + chunk])
        parts.append(net(*batch_tensors(batch, element, device)).float().cpu().numpy())
    if not parts:
        return np.zeros((0, net.n_outputs), dtype=np.float32)
    return np.vstack(parts)


@dataclass
class RunResult:
    """What one training run kept: the best epoch's weights and its scores."""

    state: dict[str, torch.Tensor]
    best_epoch: int
    epochs: int
    val_score: float
    seconds: float = 0.0


def _val_score(pred: np.ndarray, z: np.ndarray, weight: np.ndarray, element: np.ndarray) -> float:
    """Root-mean-square error in standard deviations, averaged over elements.

    The target is standardised per element and temperature, so this is the
    square root of the unexplained variance fraction -- the same criterion the
    baselines tune by, and the quantity the MSE loss minimises. Averaging per
    element keeps the score from being all hydrogen.
    """
    scores = []
    for e in np.unique(element[weight]):
        mask = weight & (element == e)
        scores.append(float(np.sqrt(((pred[mask] - z[mask]) ** 2).mean())))
    return float(np.mean(scores)) if scores else math.inf


def train_run(
    graphs: GraphTable,
    train: np.ndarray,
    val: np.ndarray,
    *,
    z: np.ndarray,
    weight: np.ndarray,
    element: np.ndarray,
    n_elements: int,
    hidden: int,
    layers: int,
    lr: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    log: Callable[[str], None] | None = None,
    label: str = "",
    log_every: float = 60.0,
    init_state: dict[str, np.ndarray] | None = None,
    min_delta: float = 0.0,
) -> RunResult:
    """Train one network, early-stopping on the validation molecules.

    Progress goes to *log* at most every *log_every* seconds, so a run on the
    full file reports each epoch and a run on the subsample stays quiet.

    Args:
        z: Standardised target per table atom (zeros where unusable).
        weight: Per table atom, whether it counts towards the loss and score.
        element: Head index per table atom, -1 for an element with no head.
        init_state: Weights to start from instead of a random initialisation.
        min_delta: Relative improvement in the validation score that counts
            as progress for *patience*. The best weights are kept on any
            improvement, but a plateau creeping down by a fraction of a
            percent no longer keeps a run going to *max_epochs*.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MPNNNet(
        n_atom_features=graphs.x.shape[1],
        n_edge_features=graphs.edge_attr.shape[1],
        hidden=hidden,
        layers=layers,
        n_elements=n_elements,
        n_outputs=z.shape[1],
    )
    if init_state is not None:
        net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in init_state.items()})
    net = net.to(device)
    optimiser = torch.optim.Adam(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, factor=0.5, patience=max(1, patience // 3)
    )
    val_atoms = graphs.atoms_of(val)
    best = RunResult(
        state=copy.deepcopy(net.state_dict()), best_epoch=0, epochs=0, val_score=math.inf
    )
    stale = 0
    progress_mark = math.inf
    started = last_log = time.monotonic()
    for epoch in range(1, max_epochs + 1):
        net.train()
        order = rng.permutation(train)
        for start in range(0, order.size, batch_size):
            batch = graphs.batch(order[start : start + batch_size])
            w = torch.from_numpy(weight[batch.atoms].astype(np.float32)).to(device)
            target = torch.from_numpy(z[batch.atoms]).to(device)
            pred = net(*batch_tensors(batch, element, device))
            # No host sync here (a .item() per step stalls MPS); clamp instead.
            loss = (((pred - target) ** 2).mean(dim=1) * w).sum() / w.sum().clamp_min(1.0)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        pred_val = predict_standardised(net, graphs, val, element, device)
        score = _val_score(pred_val, z[val_atoms], weight[val_atoms], element[val_atoms])
        scheduler.step(score)
        best.epochs = epoch
        if score < best.val_score:
            best.val_score, best.best_epoch = score, epoch
            best.state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if progress_mark == math.inf or score < progress_mark * (1.0 - min_delta):
            progress_mark = score
            stale = 0
        else:
            stale += 1
        now = time.monotonic()
        if log is not None and now - last_log >= log_every:
            last_log = now
            log(
                f"  {label}epoch {epoch}: val {score:.4f} σ (best {best.val_score:.4f} at "
                f"{best.best_epoch}), {(now - started) / epoch:.0f} s/epoch"
            )
        if stale >= patience:
            break
    best.seconds = time.monotonic() - started
    if log is not None:
        log(
            f"  {label}hidden={hidden} layers={layers} lr={lr:g}: val {best.val_score:.4f} σ "
            f"at epoch {best.best_epoch} of {best.epochs}, {best.seconds / 60:.1f} min"
        )
    return best


__all__ = ["MPNNNet", "MessageLayer", "predict_standardised", "resolve_device", "train_run"]
