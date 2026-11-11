# Empirical models

The explorer can show β predicted by a model trained on the dataset, in place of
the DFT values stored in the file. Pick the source from **β from** in the
header. That control appears once at least one model has been trained.

Every model predicts `1000 ln β` (in ‰) for each site at each of the 15 stored
temperatures. The models are separate for each element (H, C, N, O).

## The protocol

All models are trained against **one shared split**, made by molecule and not
by site, so a molecule never contributes sites to both training and test:

| Split | Molecules | Used for |
|-------|-----------|----------|
| train | 100,000 | fitting |
| validation | the rest (about 4,000 of QM9s) | choosing hyperparameters |
| test | 24,000 | the reported score, used once |

The test set is cut first. Changing `--n-train` therefore never moves a molecule
into or out of the test set. Only molecules that pass the pipeline QC and have
`bond_order` and `local_smiles` are split. The others are listed as excluded,
with the reason for each.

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
model's test scores and writes `data/models/<kind>.npz` next to `split.json`.
The explorer looks for models in `<data dir>/models`.

To try the workflow on the 1% subsample, scale the split down:

```bash
rpfr-visualizer models split --data data/raw/qm9s_v2.6_1pt.h5 --n-train 1000 --n-test 240
```

## Models

### Bond additivity (`bond_additivity`)

A site's `1000 ln β` is an element baseline plus one increment for each bond
path leaving the site, fitted by ridge regression:

    1000 ln β(site, T) = b_e(T) + Σ_p n_p · w_p(T)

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
predicts `1000 ln β` at that network's temperature.

Each temperature's network is trained, stopped early and selected on the
validation molecules independently of the others. All of them are stored in
one `mpnn.npz`, which appears once in the **β from** menu; a prediction stacks
their outputs into one value per temperature. With `--joint`, a single network
predicts every temperature at once instead.

The target is standardised for each element and temperature on the training
sites, so H sites and C sites count equally in the loss. Each run stops early
on the validation molecules. Validation then picks the hidden size, the number
of rounds and the learning rate from a grid (by default 64 or 128, 3 or 4, and
1e-3 or 3e-4). It compares runs by validation MAE in each element's standard
deviations, averaged over the elements. On the full file, train with a grid of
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
models. An `mpnn.npz` file is then left out of the **β from** menu, and
`models list` says why. Training uses CUDA or Apple's MPS when available and
the CPU otherwise. `models train` takes options for the grid and the run:
`--hidden`, `--layers`, `--lr`, `--max-epochs`, `--patience`, `--batch-size`
`--device`, `--joint`, `--warm-start` and `--temperature-range`. On the 1% subsample the network is small enough that
`--device cpu` is about twice as fast as MPS.

### Planned

An OrbNet-Equi model will use the same split and file format, behind the same
switch. It is not implemented yet.

## Scores

Scores are reported for each element, because the elements live on different
scales: an H-site error of 20 ‰ is ordinary, and a C-site error of 20 ‰ is not.
For each element there is a mean absolute error and a root-mean-square error at
every temperature, and MAE, RMSE and R² at 298.15 K. These are stored in the
model file and shown by `models list`.

Trained on full QM9s v2.6 (100,000 train / 5,366 validation / 24,000 test
molecules, 432,230 test sites), test MAE in 1000 ln β (‰):

| Model | Element | 10 K | 100 K | 298 K | 500 K | 1000 K | R² at 298 K |
|---|---|---|---|---|---|---|---|
| bond additivity | C | 115.9 | 10.1 | 2.43 | 1.11 | 0.32 | 0.932 |
| | H | 1067 | 100.3 | 26.6 | 12.3 | 4.12 | 0.830 |
| | N | 93.0 | 8.33 | 2.24 | 1.08 | 0.34 | 0.923 |
| | O | 136.1 | 10.6 | 2.41 | 1.12 | 0.34 | 0.892 |
| cluster mean | C | 37.9 | 3.42 | 0.96 | 0.46 | 0.14 | 0.978 |
| | H | 495.3 | 47.6 | 13.7 | 7.18 | 2.79 | 0.946 |
| | N | 33.3 | 2.90 | 0.80 | 0.39 | 0.12 | 0.983 |
| | O | 51.3 | 4.03 | 0.99 | 0.46 | 0.14 | 0.974 |

On the 1% v2.2 subsample (1,000 / 54 / 240 molecules), the default MPNN grid
gave test MAEs at 298 K of 0.95 / 10.8 / 1.08 / 1.22 ‰ (C / H / N / O), against
2.12 / 21.6 / 2.58 / 1.96 ‰ for cluster mean on the same split.

Validation chose depth 3 for bond additivity and `R_max = 5`,
`min_count = 1` for cluster mean, for every element. With 100k training
molecules, most test environments have an exact R5 match in training. The
cluster-mean file is about 300 MB and takes a second or two to load the first
time it is chosen.

## What a model does not provide

- **Clumping and mass-law.** Models predict β only. Under a model, the Derived
  panel shows the β curve and says the other two are not predicted. It does not
  show the dataset's values next to predicted β.
- **Molecules without descriptors.** A molecule that lacks `bond_order` or
  `local_smiles` (a handful, where RDKit failed) gets no prediction. Its sites
  show as missing values rather than as a guess.
- **Another temperature grid.** A model trained on the 15-point grid refuses a
  13-point schema 2.0 file rather than attaching its columns to the wrong
  temperatures.

The CSV download has a `beta_source` column (`dft` or
`model:<name>`), so a model export can always be told apart from a dataset
export.

## File format

A model is a single `.npz` file: numeric arrays plus a JSON header (`__meta__`).
The header records the kind, the temperature grid, the split fingerprint, the
chosen hyperparameters, and the validation and test scores. Strings are packed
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
