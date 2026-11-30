# Architecture

`rpfr_visualizer` reads the QM9s-RPFR HDF5 files, indexes them for search, and
serves a local browser explorer over the same Python API.

## Layers

```
 gui/ (rpfr-visualizer gui)      viz/explorer (notebook)      scripts / API
                 \                       |                       /
                  ----------  ExplorerController (no UI)  --------
                                         |
   analysis/ · qc/ · empirical/ · io/search/ (SQLite index) · viz/ (2D, 3D)
                                         |
                              io/ (QM9sDataset, providers)
                                         |
                          local HDF5, schema 2.0 to 2.6
```

The dependency runs one way: `gui/` uses `viz/`, `viz/` uses `analysis/` and
`io/`, and nothing below imports anything above.

## I/O (`io/`)

| Module | Role |
|--------|------|
| `loader.py` | `QM9sDataset`: open a file, list molecules, load `Site` records |
| `schema.py` | Field definitions, `MoleculeRecord`, `SiteRecord`, the temperature grid |
| `temperature_grids.py` | Fine / medium / coarse levels of a stored grid, and carrying values between them in 1/T |
| `validate.py` | The pipeline QC flags as a `ValidationReport` |
| `providers.py` | `HDF5Provider` and `DatasetCatalog`: one file or several under one interface |
| `molecule_index.py` | `MoleculeIndex` over interchangeable SQLite and in-memory backends |
| `search/` | Index build, query grammar, substructure screening. See [search.md](search.md) |

## QC (`qc/`)

Per-molecule `MoleculeQC` reports, with checks grouped by category (structure,
frequencies, assignment, annotation, RPFR, provenance). See [qc.md](qc.md).

## Analysis (`analysis/`)

| Module | Role |
|--------|------|
| `reference.py`, `analyze.py` | Reference frames and the α / 1000 ln α quantities |
| `fractionation.py`, `clumping.py`, `mass_law.py` | Per-site fractionation, clumped Δ, the triple-oxygen mass law |
| `temperature.py` | Off-grid RPFR from ln RPFR against 1/T: local quadratic (default), monotone spline, or polynomial |
| `element_stats.py` | Cached per-element percentiles that scale the opacity |
| `functional_groups.py` | Curated SMARTS presets and site-level group matching |
| `fingerprint_explorer.py` | Site ranking and local-environment grouping |
| `stats.py` | Dataset statistics |

## Empirical models (`empirical/`)

| Module | Role |
|--------|------|
| `split.py` | `DatasetSplit`: the shared train / validation / test split, by molecule |
| `sites.py` | `SiteTable`: per-site `1000 ln RPFR` with interned bond paths and environments |
| `graphs.py` | `GraphTable`: molecules as one disjoint graph, bonds inferred from `bond_order` |
| `base.py` | `EmpiricalModel`, the kind registry, the pickle-free `.npz` format |
| `bond_additivity.py`, `cluster_mean.py` | The two baseline models |
| `mpnn.py`, `_torch_mpnn.py` | The message-passing network; torch lives only in the second, imported lazily |
| `metrics.py` | Per-element scores: bias, error variance and σ (RMSE); the normalised-MSE tuning score |
| `uncertainty.py` | Training-environment coverage (`environments.npz`), σ per element and match radius |
| `train.py` | Fit, tune on validation, score on test, measure uncertainty; `evaluate_saved` re-scores without refitting |
| `store.py` | `ModelStore` and `apply_model`, which the explorer uses to swap RPFR and attach each site's σ |

It depends only on `io/`, plus torch for the MPNN (the optional `models` extra).
The explorer controller uses it. See [models.md](models.md).

## Visualization (`viz/`)

3D ball-and-stick (py3Dmol, bundled locally) and 2D skeletal structures (RDKit
SVG), QC text and multi-molecule grids. `viz/explorer/` is split into state,
controller and view, so the analysis can be driven with no UI attached.

| Module | Role |
|--------|------|
| `explorer/` | `ExplorerState`, `ExplorerController`, the ipywidgets view, and the factories |
| `electron_cloud.py` | `EnrichmentView`: CPK colour per element, opacity for magnitude |
| `depict.py` | The 2D structure, and why a drawing is incomplete when it is |
| `py3dmol_local.py` | The vendored 3Dmol.js loader |
| `qc_strip.py`, `colors.py`, `grid.py` | QC text, colours and symbols, grids |

## GUI (`gui/`)

`rpfr-visualizer gui` serves a local web app over `ExplorerController`, using the
standard-library HTTP server and no framework. Server state is authoritative;
the browser renders what it is sent. See [gui.md](gui.md).

## Dependencies

Core: `h5py`, `pandas`, `numpy`, `tqdm`. Extras: `gui` (RDKit, py3Dmol), `viz`
(adds matplotlib and ipywidgets), `dev`, `e2e` (Playwright).
