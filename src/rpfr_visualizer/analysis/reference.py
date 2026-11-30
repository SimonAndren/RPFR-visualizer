"""Reference frames for isotope enrichment comparisons."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rpfr_visualizer._deprecated import renamed_fields, renamed_method, warn_renamed
from rpfr_visualizer.io.loader import Molecule

if TYPE_CHECKING:
    from rpfr_visualizer.analysis.element_stats import ElementStatsCache


class ReferenceFrame(ABC):
    """Resolve a baseline RPFR for comparing enrichment within an element."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        # A subclass written before the rename to RPFR implements resolve_beta.
        if "resolve_beta" in cls.__dict__ and "resolve_rpfr" not in cls.__dict__:
            warn_renamed(f"{cls.__name__}.resolve_beta()", f"{cls.__name__}.resolve_rpfr()")
            cls.resolve_rpfr = cls.__dict__["resolve_beta"]  # type: ignore[method-assign]

    resolve_beta = renamed_method("resolve_beta", "resolve_rpfr")

    @abstractmethod
    def resolve_rpfr(
        self,
        *,
        target_molecule: Molecule,
        target_atom_index: int,
        element: str,
        temperature: float,
        method: str | None = None,
    ) -> float | None:
        """Return reference RPFR, or None if undefined (e.g. cross-element).

        *method* names the off-grid interpolant. It must reach here: the
        target and the reference are divided by one another, so reading them
        with different interpolants puts the difference between two fits into
        a number meant to carry a physical one.
        """


@dataclass(frozen=True)
class SelfReference(ReferenceFrame):
    """Compare each site to a baseline site within the same molecule."""

    anchor_atom_index: int

    def resolve_rpfr(
        self,
        *,
        target_molecule: Molecule,
        target_atom_index: int,
        element: str,
        temperature: float,
        method: str | None = None,
    ) -> float | None:
        del target_atom_index
        anchor = target_molecule.sites[self.anchor_atom_index]
        if anchor.element != element:
            return None
        return anchor.rpfr_at(temperature, method=method)


@dataclass(frozen=True)
class MoleculeReference(ReferenceFrame):
    """Compare to a site in another molecule (possibly another dataset)."""

    reference_molecule: Molecule
    reference_atom_index: int

    def resolve_rpfr(
        self,
        *,
        target_molecule: Molecule,
        target_atom_index: int,
        element: str,
        temperature: float,
        method: str | None = None,
    ) -> float | None:
        del target_molecule, target_atom_index
        ref_site = self.reference_molecule.sites[self.reference_atom_index]
        if ref_site.element != element:
            return None
        return ref_site.rpfr_at(temperature, method=method)


@dataclass(frozen=True)
class ElementMeanReference(ReferenceFrame):
    """Compare each site to the mean RPFR of same-element sites in the molecule."""

    def resolve_rpfr(
        self,
        *,
        target_molecule: Molecule,
        target_atom_index: int,
        element: str,
        temperature: float,
        method: str | None = None,
    ) -> float | None:
        del target_atom_index
        values = [
            site.rpfr_at(temperature, method=method)
            for site in target_molecule.sites
            if site.element == element
        ]
        if not values:
            return None
        return sum(values) / len(values)


@renamed_fields({"beta_by_element": "rpfr_by_element"})
@dataclass(frozen=True)
class StandardReference(ReferenceFrame):
    """Compare to a constant RPFR per element and/or dataset median RPFR(T).

    Lookup order:
    1. ``rpfr_by_element`` constant override (UI-editable session value)
    2. dataset median RPFR(T) from ``stats`` when provided
    """

    rpfr_by_element: dict[str, float] = field(default_factory=dict)
    stats: ElementStatsCache | None = None

    def resolve_rpfr(
        self,
        *,
        target_molecule: Molecule,
        target_atom_index: int,
        element: str,
        temperature: float,
        method: str | None = None,
    ) -> float | None:
        del target_molecule, target_atom_index
        if element in self.rpfr_by_element:
            return float(self.rpfr_by_element[element])
        if self.stats is not None:
            return self.stats.median_rpfr(element, temperature, warn=False, method=method)
        return None

    def with_override(self, element: str, rpfr: float) -> StandardReference:
        """Return a copy with an edited constant RPFR for *element*."""
        merged = dict(self.rpfr_by_element)
        merged[element] = float(rpfr)
        return StandardReference(rpfr_by_element=merged, stats=self.stats)

    def without_override(self, element: str) -> StandardReference:
        """Return a copy that falls back to dataset median for *element*."""
        merged = dict(self.rpfr_by_element)
        merged.pop(element, None)
        return StandardReference(rpfr_by_element=merged, stats=self.stats)


__all__ = [
    "ElementMeanReference",
    "MoleculeReference",
    "ReferenceFrame",
    "SelfReference",
    "StandardReference",
]
