"""Molecular graphs for the models that read a whole molecule at once.

A :class:`GraphTable` holds many molecules as one disjoint graph: per-atom
features, directed edges in both directions with per-bond features, and the
``1000 ln RPFR`` target per atom. Like :class:`~rpfr_visualizer.empirical.sites.SiteTable`
it is built either straight from the HDF5 file, for training, or from loaded
:class:`~rpfr_visualizer.io.schema.MoleculeRecord` objects, for prediction --
through one builder, so the two paths cannot featurise a molecule differently.

The bonds come from the depth-1 entries of ``bond_order`` (``C-H``, ``C=O``,
...), which say how many bonds of each type an atom makes and to which
element, matched to partners by distance (:func:`infer_bonds`). ``topo_dist``
would give the bonds directly, but a loaded record does not carry it, and a
graph read differently at training and at prediction time would be a silent
error. On the 1% subsample the inferred graph matches ``topo_dist == 1``
exactly.

Nothing here needs torch.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import h5py
import numpy as np

from rpfr_visualizer.empirical.sites import _json_paths, to_target
from rpfr_visualizer.io.loader import _decode_str_array, _temperatures_from_file
from rpfr_visualizer.io.schema import MoleculeRecord

#: Bump when the features change, so a model trained on the old ones is refused.
GRAPH_FEATURES = "graph-v1"

#: One-hot vocabularies. Anything else falls into a trailing "other" slot.
ELEMENTS: tuple[str, ...] = ("H", "C", "N", "O", "F")
HYBRIDIZATIONS: tuple[str, ...] = ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2")
BOND_TYPES: tuple[str, ...] = ("-", "=", "#", ":")
MAX_DEGREE = 5
MAX_HYDROGENS = 4

#: Gaussian expansion of the bond length (Å), so the network can read it.
RBF_CENTERS = np.linspace(0.8, 2.0, 13)
RBF_WIDTH = 0.1

N_ATOM_FEATURES = (len(ELEMENTS) + 1) + (MAX_DEGREE + 1) + (len(HYBRIDIZATIONS) + 1) + 1
N_ATOM_FEATURES += MAX_HYDROGENS + 1
N_EDGE_FEATURES = len(BOND_TYPES) + len(RBF_CENTERS)

#: Bond types by typical length, shortest first. Pairs are visited shortest
#: first, so when a pair could take either of two types, the higher order is
#: the one its length speaks for.
_SHORTEST_FIRST = tuple(BOND_TYPES.index(b) for b in ("#", "=", ":", "-"))

#: A depth-1 bond path: ``C-H``, ``C=O``, ``c:c``, ``Cl-C``.
_BOND_PATH = re.compile(r"^([A-Za-z][a-z]?)([-=#:])([A-Za-z][a-z]?)$")


def infer_bonds(
    elements: Sequence[str],
    coordinates: np.ndarray,
    paths: Sequence[Sequence[str]],
) -> list[tuple[int, int, int]]:
    """The bonds of one molecule, as ``(i, j, bond type index)`` with ``i < j``.

    Each atom's depth-1 paths are the bonds it must make (``C=O`` at a carbon:
    one double bond to an oxygen). Candidate pairs are taken shortest first,
    and a pair is bonded when both atoms still need a bond of the same type to
    each other's element -- the highest order such type, when several fit. A path that names the wrong element for its own
    atom, or that no partner can satisfy, is dropped rather than guessed at.
    """
    n = len(elements)
    need: list[dict[tuple[str, str], int]] = [{} for _ in range(n)]
    left = [0] * n
    for i, site_paths in enumerate(paths):
        for path in site_paths:
            match = _BOND_PATH.match(path)
            if match is None or match.group(1).capitalize() != elements[i]:
                continue
            slot = (match.group(3).capitalize(), match.group(2))
            need[i][slot] = need[i].get(slot, 0) + 1
            left[i] += 1
    remaining = sum(left)
    if remaining == 0:
        return []
    xyz = np.asarray(coordinates, dtype=np.float64).reshape(n, 3)
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(np.linalg.norm(xyz[iu] - xyz[ju], axis=1), kind="stable")
    bonds: list[tuple[int, int, int]] = []
    for k in order:
        i, j = int(iu[k]), int(ju[k])
        if not (left[i] and left[j]):
            continue
        for t in _SHORTEST_FIRST:
            bond = BOND_TYPES[t]
            a, b = (elements[j], bond), (elements[i], bond)
            if need[i].get(a, 0) > 0 and need[j].get(b, 0) > 0:
                need[i][a] -= 1
                need[j][b] -= 1
                left[i] -= 1
                left[j] -= 1
                remaining -= 2
                bonds.append((i, j, t))
                break
        if remaining <= 0:
            break
    return bonds


def _one_hot(index: int, size: int) -> np.ndarray:
    out = np.zeros(size, dtype=np.float32)
    out[min(index, size - 1)] = 1.0
    return out


def _vocab_index(value: str, vocab: Sequence[str]) -> int:
    return vocab.index(value) if value in vocab else len(vocab)


def atom_features(
    elements: Sequence[str],
    aromatic: Sequence[bool],
    hybridization: Sequence[str],
    bonds: Sequence[tuple[int, int, int]],
) -> np.ndarray:
    """``(n_atoms, N_ATOM_FEATURES)``: element, degree, hybridization, aromaticity, H count.

    Degree and hydrogen count are read off the bonds, so they describe the
    same graph the messages travel along.
    """
    n = len(elements)
    degree = np.zeros(n, dtype=np.int64)
    hydrogens = np.zeros(n, dtype=np.int64)
    for i, j, _t in bonds:
        degree[i] += 1
        degree[j] += 1
        hydrogens[i] += elements[j] == "H"
        hydrogens[j] += elements[i] == "H"
    rows = [
        np.concatenate(
            [
                _one_hot(_vocab_index(elements[a], ELEMENTS), len(ELEMENTS) + 1),
                _one_hot(int(degree[a]), MAX_DEGREE + 1),
                _one_hot(
                    _vocab_index(str(hybridization[a]).upper(), HYBRIDIZATIONS),
                    len(HYBRIDIZATIONS) + 1,
                ),
                np.array([float(bool(aromatic[a]))], dtype=np.float32),
                _one_hot(int(hydrogens[a]), MAX_HYDROGENS + 1),
            ]
        )
        for a in range(n)
    ]
    return np.vstack(rows) if rows else np.zeros((0, N_ATOM_FEATURES), dtype=np.float32)


def edge_features(bond_type: int, length: float) -> np.ndarray:
    """``(N_EDGE_FEATURES,)``: bond type one-hot, then the RBF-expanded length."""
    rbf = np.exp(-(((length - RBF_CENTERS) / RBF_WIDTH) ** 2))
    return np.concatenate([_one_hot(bond_type, len(BOND_TYPES)), rbf.astype(np.float32)])


def _ranges(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenation of ``arange(s, s + c)`` for each start and count."""
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offsets = np.cumsum(counts) - counts
    return np.repeat(starts - offsets, counts) + np.arange(total, dtype=np.int64)


class GraphBatch(NamedTuple):
    """Some molecules of a :class:`GraphTable`, renumbered as one small graph.

    Attributes:
        atoms: Table index of each atom in the batch, in batch order.
        x: Atom features.
        edge_index: ``(2, n_edges)`` source and destination, in batch numbering.
        edge_attr: Edge features.
    """

    atoms: np.ndarray
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray


@dataclass(frozen=True)
class GraphTable:
    """Many molecular graphs and their per-atom target, as flat arrays.

    Attributes:
        molecule_keys: One entry per molecule, in the order read.
        atom_ptr: Molecule *m*'s atoms are ``atom_ptr[m]:atom_ptr[m + 1]``.
        edge_ptr: Molecule *m*'s edges are ``edge_ptr[m]:edge_ptr[m + 1]``.
        element: Element symbol of each atom.
        x: Atom features, ``(n_atoms, N_ATOM_FEATURES)``.
        edge_index: ``(2, n_edges)`` table-wide atom indices, each bond both ways.
        edge_attr: Edge features, ``(n_edges, N_EDGE_FEATURES)``.
        y: ``1000 ln RPFR`` per atom and temperature; NaN where undefined.
        has_graph: Per molecule; False when it lacks ``bond_order``.
        temperatures: The grid the columns of *y* refer to.
    """

    molecule_keys: tuple[str, ...]
    atom_ptr: np.ndarray
    edge_ptr: np.ndarray
    element: np.ndarray
    x: np.ndarray
    edge_index: np.ndarray
    edge_attr: np.ndarray
    y: np.ndarray
    has_graph: np.ndarray
    temperatures: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.molecule_keys)

    def on_columns(self, columns: Sequence[int] | np.ndarray) -> GraphTable:
        """The same graphs with only the temperature *columns* of the target."""
        cols = np.asarray(columns, dtype=np.int64)
        return dataclasses.replace(
            self,
            y=self.y[:, cols],
            temperatures=tuple(self.temperatures[i] for i in cols),
        )

    @property
    def n_atoms(self) -> int:
        return int(self.atom_ptr[-1])

    def usable(self) -> np.ndarray:
        """Per atom: its molecule has a graph and its target is finite everywhere."""
        counts = np.diff(self.atom_ptr)
        mask: np.ndarray = np.repeat(self.has_graph, counts) & np.isfinite(self.y).all(axis=1)
        return mask

    def molecules_for(self, keys: Iterable[str]) -> np.ndarray:
        """Indices of the molecules *keys* that have a graph."""
        wanted = set(keys)
        mask = np.array([k in wanted for k in self.molecule_keys], dtype=bool)
        return np.flatnonzero(mask & self.has_graph) if mask.size else np.zeros(0, dtype=np.int64)

    def atoms_of(self, molecules: np.ndarray) -> np.ndarray:
        """Table indices of the atoms of *molecules*, in order."""
        molecules = np.asarray(molecules, dtype=np.int64)
        starts = self.atom_ptr[molecules]
        return _ranges(starts, self.atom_ptr[molecules + 1] - starts)

    def batch(self, molecules: np.ndarray) -> GraphBatch:
        """*molecules* as one graph, atoms numbered from zero."""
        molecules = np.asarray(molecules, dtype=np.int64)
        starts = self.atom_ptr[molecules]
        counts = self.atom_ptr[molecules + 1] - starts
        atoms = _ranges(starts, counts)
        e_starts = self.edge_ptr[molecules]
        e_counts = self.edge_ptr[molecules + 1] - e_starts
        edges = _ranges(e_starts, e_counts)
        shift = np.repeat((np.cumsum(counts) - counts) - starts, e_counts)
        return GraphBatch(
            atoms=atoms,
            x=self.x[atoms],
            edge_index=self.edge_index[:, edges] + shift,
            edge_attr=self.edge_attr[edges],
        )

    # ----------------------------------------------------------- construction

    @classmethod
    def from_hdf5(
        cls,
        path: Path | str,
        keys: Sequence[str],
        *,
        progress: Callable[[Iterable[str]], Iterable[str]] | None = None,
    ) -> GraphTable:
        """Read the graphs of molecules *keys* from a QM9s-RPFR file."""
        builder = _GraphBuilder()
        with h5py.File(path, "r") as h5:
            temperatures = _temperatures_from_file(h5)
            iterator: Iterable[str] = progress(keys) if progress else keys
            for key in iterator:
                group = h5[key]
                symbols = _decode_str_array(group["atom_symbol"][()])
                n = len(symbols)
                paths = (
                    [_json_paths(raw) for raw in group["bond_order"][()]]
                    if "bond_order" in group
                    else None
                )
                builder.add(
                    key,
                    symbols,
                    group["coordinates"][()] if "coordinates" in group else np.zeros((n, 3)),
                    paths,
                    group["atom_aromaticity"][()] if "atom_aromaticity" in group else [False] * n,
                    _decode_str_array(group["atom_hybridization"][()])
                    if "atom_hybridization" in group
                    else [""] * n,
                    np.asarray(group["rpfr_single"][()], dtype=np.float64),
                )
        return builder.build(temperatures)

    @classmethod
    def from_molecules(
        cls, molecules: Sequence[MoleculeRecord], *, keys: Sequence[str] | None = None
    ) -> GraphTable:
        """Build a table from loaded records, for prediction."""
        builder = _GraphBuilder()
        temperatures: tuple[float, ...] = ()
        for i, molecule in enumerate(molecules):
            key = keys[i] if keys is not None else str(molecule.molecule_id)
            sites = molecule.sites
            if sites:
                temperatures = tuple(sites[0].temperatures)
            paths = [list(site.bond_order or []) for site in sites]
            builder.add(
                key,
                [site.element for site in sites],
                np.array(
                    [site.coordinates or (0.0, 0.0, 0.0) for site in sites], dtype=np.float64
                ).reshape(len(sites), 3),
                paths if any(paths) else None,
                [bool(site.atom_aromaticity) for site in sites],
                [site.atom_hybridization or "" for site in sites],
                np.array([site.rpfr for site in sites], dtype=np.float64).reshape(len(sites), -1),
            )
        return builder.build(temperatures)


class _GraphBuilder:
    """Accumulates molecules and emits a :class:`GraphTable`."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.atom_counts: list[int] = []
        self.edge_counts: list[int] = []
        self.element: list[str] = []
        self.x: list[np.ndarray] = []
        self.edges: list[np.ndarray] = []
        self.edge_attr: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        self.has_graph: list[bool] = []
        self.offset = 0

    def add(
        self,
        key: str,
        elements: Sequence[str],
        coordinates: np.ndarray,
        paths: Sequence[Sequence[str]] | None,
        aromatic: Sequence[bool],
        hybridization: Sequence[str],
        rpfr: np.ndarray,
    ) -> None:
        n = len(elements)
        elements = [str(e) for e in elements]
        bonds = infer_bonds(elements, coordinates, paths) if paths is not None else []
        xyz = np.asarray(coordinates, dtype=np.float64).reshape(n, 3)
        src, dst, attr = [], [], []
        for i, j, t in bonds:
            feats = edge_features(t, float(np.linalg.norm(xyz[i] - xyz[j])))
            src += [i, j]
            dst += [j, i]
            attr += [feats, feats]
        self.keys.append(key)
        self.atom_counts.append(n)
        self.edge_counts.append(len(src))
        self.element.extend(elements)
        self.x.append(atom_features(elements, aromatic, hybridization, bonds))
        self.edges.append(np.array([src, dst], dtype=np.int64).reshape(2, -1) + self.offset)
        if attr:
            self.edge_attr.append(np.vstack(attr))
        if n:
            self.y.append(to_target(rpfr.reshape(n, -1)))
        self.has_graph.append(paths is not None and n > 0)
        self.offset += n

    def build(self, temperatures: Sequence[float]) -> GraphTable:
        n_temps = len(temperatures)
        atom_ptr = np.zeros(len(self.keys) + 1, dtype=np.int64)
        np.cumsum(self.atom_counts, out=atom_ptr[1:])
        edge_ptr = np.zeros(len(self.keys) + 1, dtype=np.int64)
        np.cumsum(self.edge_counts, out=edge_ptr[1:])
        return GraphTable(
            molecule_keys=tuple(self.keys),
            atom_ptr=atom_ptr,
            edge_ptr=edge_ptr,
            element=np.asarray(self.element, dtype="<U2"),
            x=np.vstack(self.x) if self.x else np.zeros((0, N_ATOM_FEATURES), dtype=np.float32),
            edge_index=np.hstack(self.edges) if self.edges else np.zeros((2, 0), dtype=np.int64),
            edge_attr=np.vstack(self.edge_attr)
            if self.edge_attr
            else np.zeros((0, N_EDGE_FEATURES), dtype=np.float32),
            y=np.vstack(self.y) if self.y else np.zeros((0, n_temps)),
            has_graph=np.asarray(self.has_graph, dtype=bool),
            temperatures=tuple(float(t) for t in temperatures),
        )


__all__ = [
    "GRAPH_FEATURES",
    "N_ATOM_FEATURES",
    "N_EDGE_FEATURES",
    "GraphBatch",
    "GraphTable",
    "atom_features",
    "edge_features",
    "infer_bonds",
]
