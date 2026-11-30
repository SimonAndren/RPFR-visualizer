# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Empirical models of per-site `1000 ln β`, trained on the dataset and shown in
  place of the DFT values from a **β from** menu in the explorer. Two baselines:
  bond additivity (ridge regression on bond-path counts) and cluster mean (the
  mean over training sites with the same local environment). See
  [docs/models.md](docs/models.md)
- `rpfr-visualizer models split | train | list`: one shared split by molecule
  (100k train / 24k test / the rest for validation), validation tuning, and
  scoring on the test set
- The explorer shows whether the open molecule is in the models' training,
  validation or test set. The CSV download has a `beta_source` column
- Schema 2.6: the 72-point grid (10–1000 K) is read and drawn; any
  `qm9s_rpfr_vX.Y.h5` registers as `qm9s_vX.Y`; the newest release on a drive
  is the one opened and preferred; a drive mounted under `/Volumes/<disk>/` is
  found without configuration
- An MPNN model (`models train mpnn`): message-passing neural networks over the
  molecular graph, one per temperature with one output head per element, trained
  on the same split and packed into one file. An interrupted run resumes from a
  checkpoint written after each temperature.
  It needs torch, from the new `models` extra; without it the rest of the
  package and the explorer work as before, and an MPNN file is listed as
  unavailable

- Errors are scored by their second moment: each model stores bias, error
  variance and σ (RMSE) per element and temperature, and the headline is σ.
  Hyperparameter search minimises MSE normalised by each temperature's target
  variance, so 10 K no longer decides every choice; MPNN early stopping uses the
  RMS error in standard deviations
- Uncertainty for every model: σ per element and **match radius** (the widest
  R1–R5 environment present in training), measured on validation. Training
  records the training environments in `environments.npz` beside `split.json`.
  The site table shows ±σ and the match radius under a model, and the CSV gains
  `beta_sigma_permil` and `match_radius`
- `rpfr-visualizer models evaluate`: re-score saved models with the current
  metrics and add their uncertainty, without refitting
- Fine, medium and coarse temperature grids (72, 29 and 16 points on schema
  2.6, evenly spaced in ln T). `models train --grid` fits a model on a coarser
  level and interpolates the rest in 1/T, saved as `<kind>_<grid>`; the
  explorer's temperature picker and the CSV export offer the same levels

### Changed

- The quantity is called RPFR everywhere, as in the papers, never β. Labels,
  docs, docstrings and notebooks say RPFR; the one-compound mass-law exponent
  ln RPFR(¹⁷O) / ln RPFR(¹⁸O) is shown as ¹⁷/¹⁸κ instead of λ (the papers keep
  λ for the two-compound law). `docs/gui.md` now gives the schema 2.6 counts
- **Breaking — CSV download:** the columns `beta`, `reference_beta`,
  `beta_method`, `beta_source` and `beta_sigma_permil` are now `rpfr`,
  `reference_rpfr`, `rpfr_method`, `rpfr_source` and `rpfr_sigma_permil`
- **Breaking — browser API (JSON):** the quantity value `"beta"` is `"rpfr"`;
  the state keys `beta_source`, `beta_sources`, `beta_method` and
  `beta_methods` and the derived-panel payload key `beta` are now `rpfr…`, and
  `POST /api/state` takes `rpfr_method`. `SiteRecord.to_dict()` writes `rpfr`,
  and the element statistics cache stores `rpfr` (old cache files still load)
- **Breaking — Python names**, each kept as a deprecated alias that emits
  `DeprecationWarning`:
  - `SiteRecord.beta`, `SiteRecord.beta_sigma` (attributes and constructor
    keywords) → `rpfr`, `rpfr_sigma`; `SiteRecord.beta_at()` and
    `MoleculeRecord.beta_at()` → `rpfr_at()`
  - `interpolate_beta()`, `beta_curve()`, `beta_at_temperature()` (and their
    `betas=` keyword) → `interpolate_rpfr()`, `rpfr_curve()`,
    `rpfr_at_temperature()` (`rpfrs=`); `BetaAtResult` → `RpfrAtResult`
  - `AnalysisKind.BETA` → `AnalysisKind.RPFR` (`AnalysisKind("beta")` still
    resolves); `AnalysisRequest.beta_method` → `rpfr_method`; the preset
    `cold_beta` → `cold_rpfr`
  - `ElementQuantityStats.beta` → `rpfr`, `ElementStatsCache.median_beta()` →
    `median_rpfr()`, `kind="beta"` → `kind="rpfr"`
  - `ReferenceFrame.resolve_beta()` → `resolve_rpfr()` (a subclass that only
    defines `resolve_beta` still works); `StandardReference.beta_by_element` →
    `rpfr_by_element`
  - `ValidationReport.n_nan_beta`, `n_unphysical_beta` → `n_nan_rpfr`,
    `n_unphysical_rpfr`
  - `ExplorerState.beta_source`, `beta_method` → `rpfr_source`, `rpfr_method`;
    `ExplorerController.available_beta_sources()`, `use_beta_source()`,
    `beta_source_note()` → `…rpfr…`
- **Breaking, no alias:** validation issue types `nan_beta` and
  `unphysical_beta` are `nan_rpfr` and `unphysical_rpfr`, and the summary keys
  `n_nan_beta`, `n_unphysical_beta` are `n_nan_rpfr`, `n_unphysical_rpfr`;
  `dataset_stats()` returns `rpfr_at_temperature` and `rpfr_ranges_by_element`
- Saved model files name their target `1000 ln RPFR (per mil)`. Files saved
  with the old `1000 ln beta (per mil)` label load as before
- `models list`, the β-source menu and the model note quote test σ instead of
  MAE

### Fixed

- The Dataset page no longer builds a search index when none is open. It
  scanned every molecule (8.5 min on full QM9s v2.6) and overwrote the cached
  index of whatever file had built one before. A controller builds one only when
  created with `build_index=True`; `open_explorer` still does, for subsamples
- Listing a file's molecules no longer opens every group to check it: 48 s on
  the full file against 6 s for the names
- The colour-scale statistics use a seeded random sample instead of the first
  200 keys in string order, which were one contiguous block of molecules
- `index build --datasets` with an unknown name lists the available datasets
  instead of raising a traceback
- `scripts/make_subsample.py` names its output after the source's version and
  refuses to overwrite an existing file without `--force`. Its fixed default
  output was the published v2.2 subsample

## [0.1.0] - 2026-10-01

First release of RPFR-visualizer, a browser explorer and Python package for the
QM9s-RPFR database.

### Added

- `rpfr-visualizer gui`: a local web app. Search by name, formula, SMILES,
  molecule ID, functional group (`fg:alcohol`, `fg:a&b`) or SMARTS; show β, α
  or 1000 ln α on the 3D structure and a 2D skeleton; rank sites; inspect data
  quality; download CSVs
- Temperatures: the 15 stored points (20–500 K) are read directly; anything
  else is fitted in ln β against 1/T, by default with a local quadratic through
  the four nearest stored points. Monotone spline and polynomials of degree
  2–5 are offered
- Derived panel: β against temperature, the triple-oxygen mass-law exponent λ,
  and clumped Δᵢⱼ = 1000 ln(βᵢⱼ / βᵢβⱼ) in per mil
- In 3D, colour is the element and opacity is the magnitude of the quantity
  for that element, scaled to the dataset's 5th–95th percentile
- CSV export of one molecule or every search match, at one or several
  temperatures
- A SQLite search index per data release, with `rpfr-visualizer index
  build|info|verify`
- `rpfr-visualizer data fetch`: the published 1% tier of QM9s v2.2 (1,298
  molecules) and its index, checksummed on arrival
- `QM9sDataset` loader for schema 2.0–2.2, structured QC reports, and
  per-site analysis from Python
- Tutorial notebook `docs/explorer_tutorial.ipynb`
