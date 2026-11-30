# Empirical models

The explorer can show RPFR predicted by a model trained on the dataset, in place of
the DFT values stored in the file. Pick the source from **RPFR from** in the
header. That control appears once at least one model has been trained.

Every model predicts `1000 ln RPFR` (in ‰) for each site at every stored
temperature (72 for schema 2.6, 10–1000 K), with a σ saying how far to trust
it. The models are separate for each element (H, C, N, O).

## The protocol

All models are trained against **one shared split**, made by molecule and not
by site, so a molecule never contributes sites to both training and test:

| Split | Molecules | Used for |
|-------|-----------|----------|
| train | 100,000 | fitting |
| validation | the rest (5,366 of QM9s v2.6) | choosing hyperparameters, measuring σ |
| test | 24,000 | the reported score, used once |

The test set is cut first. Changing `--n-train` therefore never moves a molecule
into or out of the test set. Only molecules that pass the pipeline QC and have
`bond_order` and `local_smiles` are split. The others are listed as excluded,
with the reason for each.

Hyperparameters are chosen by **normalised mean squared error** on the
validation molecules: the MSE at each temperature divided by the variance of the
target there, averaged over the grid. That is the fraction of variance left
unexplained, `1 − R²`, averaged over temperatures. Without the normalisation
the 10 K column, whose errors are about a hundred times those at 1000 K,
would make every choice by itself. The MPNN stops early on the same quantity
(the RMS error in each element's standard deviations).

After tuning, the model is **not** refitted on train + validation. The saved
model is exactly the one the test score describes.

The explorer shows whether the open molecule is in the **training set**, the
**validation set** or the **test set**. A prediction for a training molecule
says little about how well the model generalises. A prediction for a test
molecule does.

## Training

The split needs the full file, `qm9s_rpfr_v2.6.h5`, which has enough molecules
for 100k + 24k:

```bash
rpfr-visualizer models split --data /path/to/qm9s_rpfr_v2.6.h5 --out data/models/split.json
rpfr-visualizer models train bond_additivity cluster_mean mpnn \
    --data /path/to/qm9s_rpfr_v2.6.h5 --split data/models/split.json
rpfr-visualizer models list --dir data/models
```

`train` reads the file once and trains every kind you name. It then prints each
model's test scores and writes `data/models/<kind>.npz` next to `split.json`,
together with `environments.npz`, the training environments the uncertainty is
stratified by. The explorer looks for models in `<data dir>/models`.

`--grid medium` or `--grid coarse` fits the models on fewer temperatures (see
[Temperature grids](#temperature-grids)) and saves them as `<kind>_<grid>.npz`,
beside any fine ones.

To re-score models that are already trained -- after a change to the metrics,
or to give an older file its uncertainty table -- without refitting them:

```bash
rpfr-visualizer models evaluate --data /path/to/qm9s_rpfr_v2.6.h5 --dir data/models
```

It reads the validation and test molecules (and, the first time, the training
molecules, to record their environments), and rewrites each model file with new
scores and a new uncertainty table. The fitted parameters are untouched.

To try the workflow on the 1% subsample, scale the split down:

```bash
rpfr-visualizer models split --data data/raw/qm9s_v2.6_1pt.h5 --n-train 1000 --n-test 240
```

## Models

### Bond additivity (`bond_additivity`)

A site's `1000 ln RPFR` is an element baseline plus one increment for each bond
path leaving the site, fitted by ridge regression:

    1000 ln RPFR(site, T) = b_e(T) + Σ_p n_p · w_p(T)

The paths come from `bond_order` (`C-H`, `C-C=O`, `C-N-C-H`, ...). Depth 1
covers only the bonds the atom itself makes, which is classic bond additivity.
Depths 2 and 3 add next-nearest corrections. Validation picks the depth (1–3)
and the ridge strength for each element.

### Cluster mean (`cluster_mean`)

A site gets the mean value of the training sites with the same local
environment (`local_smiles`, radii R1–R5). It uses the widest radius whose
cluster has at least `min_count` training sites. If no radius qualifies, it
falls back to narrower radii and finally to the element mean. Validation picks
`R_max` and `min_count` for each element. This is the nearest-neighbour
baseline, against which any learned model should be judged.

### MPNN (`mpnn`)

Message-passing neural networks over the molecular graph, one for each
temperature of the grid (72 for schema 2.6). Atoms are nodes and bonds are
edges. An atom starts from its element, degree, hybridization, aromaticity and
number of attached hydrogens. A bond carries its type and its length, read from
the stored coordinates. Each round of message passing mixes every atom with its
bonded neighbours. After the last round, an output head for the atom's element
predicts `1000 ln RPFR` at that network's temperature.

Each temperature's network is trained, stopped early and selected on the
validation molecules independently of the others. All of them are stored in
one `mpnn.npz`, which appears once in the **RPFR from** menu; a prediction stacks
their outputs into one value per temperature. With `--joint`, a single network
predicts every temperature at once instead.

The target is standardised for each element and temperature on the training
sites, so H sites and C sites count equally in the loss. Each run stops early
on the validation molecules. Validation then picks the hidden size, the number
of rounds and the learning rate from a grid (by default 64 or 128, 3 or 4, and
1e-3 or 3e-4). It compares runs by the validation RMS error in each element's
standard deviations, averaged over the elements. On the full file, train with a grid of
one setting (for example `--hidden 128 --layers 4 --lr 1e-3`), so validation
selects only the stopping epoch: the full default grid for every temperature
would take months.

Training every network from scratch on the full file takes about 16 minutes
per temperature, about 19 hours for the 72. `--warm-start 100 300 600` is
faster: the networks nearest those temperatures are trained from scratch, then
the rest are trained outward along the grid, each starting from its trained
neighbour's weights. Neighbouring temperatures have nearly the same
standardised target, so a warm start converges in far fewer epochs. Each
network is still stopped and selected on its own validation score, and the
model file records where each one started. On five temperatures of the 1%
subsample, warm-started networks stopped after 31–68 epochs instead of running
all 80, and reached a lower validation error (0.107–0.117 against 0.124–0.129
standard deviations).

To train in parallel, start several `models train mpnn` workers with the same
`--out` and disjoint `--temperature-range LO HI`, for example one on the GPU
for the low temperatures and one with `--device cpu` for the high ones. They
share one checkpoint: each worker merges its networks into it under a file
lock, and only the worker that finishes the last temperature scores the model
and writes `mpnn.npz`. On an M1 Pro the GPU worker keeps the GPU busy with
small kernels, so a second GPU worker gains little, while a CPU worker trains
at about 60% of the GPU's speed.

Training on the full file still takes hours. After each temperature's network is
finished, the model so far is written to `<out>/mpnn.checkpoint`. If the run
is interrupted, run the same `models train mpnn` command again: it keeps the
finished networks and trains only the rest. It refuses a checkpoint made from
other training or validation molecules, another temperature grid or other graph
features. Once the model is scored and saved as `mpnn.npz`, the checkpoint is
deleted. Progress is printed about once a minute, with an estimate of the time
left.

The bonds are taken from the depth-1 entries of `bond_order` (`C-H`, `C=O`),
which give each atom's bonds by type and partner element, and are matched to
partners by distance. A loaded molecule does not carry `topo_dist`, and
training and prediction must build the graph the same way. On the 1% subsample
the inferred bonds match `topo_dist == 1` for every molecule.

The MPNN needs torch, which is an optional extra:

```bash
pip install 'rpfr-visualizer[models]'     # or: uv sync --extra models
```

Without torch, everything else works: the package, the explorer and the other
models. An `mpnn.npz` file is then left out of the **RPFR from** menu, and
`models list` says why. Training uses CUDA or Apple's MPS when available and
the CPU otherwise. `models train` takes options for the grid and the run:
`--hidden`, `--layers`, `--lr`, `--max-epochs`, `--patience`, `--batch-size`
`--device`, `--joint`, `--warm-start` and `--temperature-range`. On the 1% subsample the network is small enough that
`--device cpu` is about twice as fast as MPS.

### Planned

An OrbNet-Equi model will use the same split and file format, behind the same
switch. It is not implemented yet.

## Scores

Errors are summarised by their second moment. For residuals
`e = predicted − DFT`, the mean squared error splits as `MSE = bias² + variance`,
and the headline is **σ = √MSE** (the RMSE), in ‰ like the target. Every model
file stores, for each element and each temperature, the bias, the error
variance and σ (and the MAE, for comparison with older files), plus R² at
298.15 K. `models list` prints them.

Scores are per element, because the elements live on different scales: an
H-site σ of 20 ‰ is ordinary, and a C-site σ of 20 ‰ is not.

Full QM9s v2.6: 100,000 train / 5,366 validation / 24,000 test molecules,
432,230 test sites. Test σ of `1000 ln RPFR` (‰):

| Model | Element | 10 K | 100 K | 298 K | 500 K | 1000 K | bias at 298 K | MAE at 298 K | R² at 298 K |
|---|---|---|---|---|---|---|---|---|---|
| bond additivity | C | 150 | 13.2 | 3.25 | 1.50 | 0.439 | +0.00 | 2.43 | 0.931 |
|  | H | 1417 | 133 | 35.6 | 16.5 | 5.52 | +0.04 | 26.6 | 0.830 |
|  | N | 135 | 12.3 | 3.39 | 1.64 | 0.511 | +0.01 | 2.24 | 0.923 |
|  | O | 180 | 14.4 | 3.37 | 1.53 | 0.452 | −0.03 | 2.41 | 0.892 |
| cluster mean | C | 67.8 | 6.43 | 1.85 | 0.882 | 0.267 | +0.05 | 0.96 | 0.978 |
|  | H | 744 | 71.0 | 20.0 | 10.4 | 4.07 | −0.32 | 13.7 | 0.946 |
|  | N | 58.9 | 5.44 | 1.61 | 0.792 | 0.248 | +0.01 | 0.80 | 0.983 |
|  | O | 81.3 | 6.69 | 1.66 | 0.756 | 0.223 | +0.01 | 0.99 | 0.974 |
| MPNN | C | 21.6 | 1.85 | 0.430 | 0.167 | 0.043 | +0.03 | 0.30 | 0.999 |
|  | H | 266 | 23.9 | 6.31 | 2.80 | 0.798 | −0.15 | 4.16 | 0.995 |
|  | N | 25.4 | 2.06 | 0.450 | 0.174 | 0.045 | +0.03 | 0.30 | 0.999 |
|  | O | 40.0 | 2.84 | 0.505 | 0.181 | 0.044 | +0.01 | 0.35 | 0.998 |

The MPNN's σ is about a quarter of cluster mean's and an eighth of bond
additivity's, at every temperature. All three are essentially unbiased:
nearly all of each MSE is variance.

Validation chose depth 3 for bond additivity for every element. For cluster
mean it chose `min_count = 1` everywhere, `R_max = 4` for C and `R_max = 5` for
H, N and O. The cluster-mean file is about 300 MB and takes a second or two to
load the first time it is chosen.

The MPNN in `data/models` was trained before the switch to σ, so its early
stopping used the validation MAE in standard deviations. Its scores above come
from `models evaluate`, which re-scores without refitting. The bond-additivity
and cluster-mean models were retrained under the normalised-MSE criterion.

## Uncertainty

Every prediction comes with a σ: the root-mean-square error the model made on
validation sites **of the same element and match radius**.

The **match radius** says how familiar a site's surroundings are. It is the
widest radius R1–R5 at which the site's local environment (`local_smiles`)
occurs anywhere among the training sites: R5 means its whole five-bond
neighbourhood was seen in training, R0 that not even its nearest neighbours
were. It is measured against `environments.npz`, written once per split, so
every model is stratified the same way, lookup table and network alike.

Validation σ at 298 K (‰) by match radius, full QM9s v2.6. The number of
validation sites in each cell is in brackets:

| Element | Model | R5 | R4 | R3 | R2 | R1 | all |
|---|---|---|---|---|---|---|---|
| C | sites | [1,508] | [5,078] | [12,665] | [13,201] | [1,789] | |
|  | bond additivity | 3.01 | 2.49 | 2.72 | 3.64 | 4.62 | 3.21 |
|  | cluster mean | 0.35 | 0.47 | 0.84 | 2.04 | 5.15 | 1.81 |
|  | MPNN | 0.17 | 0.26 | 0.36 | 0.51 | 0.67 | 0.43 |
| H | sites | [14,527] | [20,697] | [13,906] | [689] | | |
|  | bond additivity | 28.6 | 32.7 | 44.4 | 53.3 | | 35.7 |
|  | cluster mean | 17.4 | 18.0 | 21.0 | 58.1 | | 19.8 |
|  | MPNN | 4.63 | 6.12 | 7.32 | 8.84 | | 6.15 |

N and O follow C. Two things stand out:

- **Familiarity matters most to the lookup table.** Cluster mean's carbon σ
  grows fifteen-fold from R5 to R1, because a novel environment falls back to a
  narrower cluster. The MPNN's grows four-fold. Bond additivity barely
  depends on it.
- **R5 matches are rare.** Only 4 % of test C sites (30 % of H sites) have an
  R5 environment that occurs in training; most carbons match at R2–R3. QM9
  molecules have at most nine heavy atoms, so an R5 environment is most of the
  molecule. (An earlier version of this page said most test environments had an
  exact R5 match. They do not.)

**Is σ honest?** It was measured on validation, so it was checked on the test
set, which it never saw. At 298 K the test RMSE divided by the predicted σ is
1.00 ± 0.03 for every model and element. About 95 % of test errors fall within
2σ (a Gaussian would give 95.4 %), and 72–82 % within 1σ (a Gaussian would
give 68 %). The errors are heavier-tailed than a Gaussian: mostly small, with
a few large ones, and σ covers both.

A cell with fewer than 30 validation sites (for example O at R1) uses the
element's overall σ instead. A site whose model was calibrated against a
different split gets the element's overall σ too, since its match radius
cannot be measured. `models evaluate` adds the table to a model trained before
it existed.

## Temperature grids

Each stored grid has three levels, which models can be trained on and the
explorer can list:

| Level | Points on v2.6 | Spacing |
|---|---|---|
| fine | 72 | every stored temperature |
| medium | 29 | consecutive ones at least ~10 % apart |
| coarse | 16 | at least ~28 % apart: 10, 20, 30, 40, 60, 80, 110, 150, 200, 273.15, 298.15, 390, 525, 675, 875, 1000 K |

Spacing is even in ln T, so the low end, where RPFR changes fastest, keeps its
points. 273.15 K, 298.15 K and both ends are always kept. Levels are derived
from the file's own grid, so older files get their own, smaller levels.

`models train --grid coarse` fits only the coarse temperatures. The model
carries its predictions to every other stored temperature by a monotone cubic
(PCHIP) in 1/T. It is scored, and its σ measured, on all 72, interpolated ones
included. Interpolation in 1/T is accurate: carrying the stored DFT values
themselves from the coarse level back to the full grid gives an RMS error of
0.025 ‰ (C) and 0.20 ‰ (H) over the 1% subsample (0.004 / 0.03 ‰ from medium).
Interpolating in ln T instead is ten times worse.

On full v2.6 the coarse bond-additivity and cluster-mean models score within
0.003 ‰ (C) and 0.008 ‰ (H) of the fine ones at the temperatures the coarse
grid skips (100, 250, 500, 750 K). For those two models the grid saves
little time. For the MPNN, which trains one network per temperature, it is the
difference between 72 networks and 16: at about 16 minutes per network from
scratch on an M1 Pro, roughly 4 h instead of 19 h. A coarse MPNN has not been trained on the full file yet.

## What a model does not provide

- **Clumping and mass-law.** Models predict RPFR only. Under a model, the Derived
  panel shows the RPFR curve and says the other two are not predicted. It does not
  show the dataset's values next to predicted RPFR.
- **Molecules without descriptors.** A molecule that lacks `bond_order` or
  `local_smiles` (a handful, where RDKit failed) gets no prediction. Its sites
  show as missing values rather than as a guess.
- **Another temperature grid.** A model trained on the 72-point v2.6 grid refuses
  a 15-point schema 2.2 file rather than attaching its columns to the wrong
  temperatures. (A medium or coarse model is different: it was trained on a
  subset of its own file's grid, and interpolates to the rest of it.)
- **A per-prediction posterior.** σ is a general estimate for sites of an
  element and match radius, not a statement about this one site. Two sites in
  the same cell get the same σ.

The CSV download has an `rpfr_source` column (`dft` or
`model:<name>`), so a model export can always be told apart from a dataset
export.

## File format

A model is a single `.npz` file: numeric arrays plus a JSON header (`__meta__`).
The header records the kind, the temperature grid it was fitted on
(`temperatures`) and, for a medium or coarse model, the grid it predicts on
(`output_temperatures`), the split fingerprint, the chosen hyperparameters, the
validation and test scores, and the uncertainty table (`uncertainty`: σ and
bias per element and match radius, per temperature).

`environments.npz`, beside `split.json`, holds the training environments as
sorted 64-bit digests of each R1–R5 `local_smiles`, with the split fingerprint
they belong to. A model's match radii are only looked up against the
environments of the split it was calibrated on; otherwise σ falls back to the
element's overall value. Strings are packed
into byte arrays, so a model file loads with `allow_pickle=False` and cannot run
code.

An MPNN file stores each network's weights as one float32 array per parameter,
and the architecture of each network in the header. It is rebuilt from these on load, so it
needs no pickle either.

To add a model kind, subclass `EmpiricalModel` and decorate it with
`@register`. Subclass `SiteTableModel` if the model only needs the per-site
descriptors, or `GraphTableModel` if it reads whole molecular graphs. A kind
that needs an optional package names it in `requires`. See
`rpfr_visualizer/empirical/`.
