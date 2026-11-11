"""Command-line interface for rpfr-visualizer.

Open the explorer::

    rpfr-visualizer gui

Or, with no data at all, on a synthetic five-molecule dataset::

    rpfr-visualizer gui --demo

Get the data::

    rpfr-visualizer data list
    rpfr-visualizer data fetch --tier qm9s-1pct --dest data

Manage the search index::

    rpfr-visualizer index build --raw data/raw --out data/cache/qm9s_rpfr_index.sqlite
    rpfr-visualizer index info  data/cache/qm9s_rpfr_index.sqlite
    rpfr-visualizer index verify data/cache/qm9s_rpfr_index.sqlite --raw data/raw

Train empirical models (100k train / 24k test / the rest for validation)::

    rpfr-visualizer models split --data qm9s_rpfr_v2.6.h5 --out data/models/split.json
    rpfr-visualizer models train bond_additivity cluster_mean mpnn \\
        --data qm9s_rpfr_v2.6.h5 --split data/models/split.json --out data/models
    rpfr-visualizer models list --dir data/models
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Any

from rpfr_visualizer.io.search import INDEX_FILENAME, default_index_path
from rpfr_visualizer.io.temperature_grids import DEFAULT_GRID, GRID_LEVELS


def _catalog_from_args(args: argparse.Namespace):
    """Build a dataset catalog from --raw or --drive."""
    from rpfr_visualizer.io.molecule_index import register_drive_catalog, register_subsample_catalog

    if args.drive:
        return register_drive_catalog(args.drive)
    catalog = register_subsample_catalog(Path(args.raw))
    if not catalog.datasets:
        raise SystemExit(
            f"No HDF5 datasets found under {args.raw}. Pass --raw <dir> or --drive <root>."
        )
    return catalog


def _cmd_index_build(args: argparse.Namespace) -> int:
    from rpfr_visualizer.io.search import build_index

    catalog = _catalog_from_args(args)
    out = Path(args.out) if args.out else default_index_path(args.raw)
    datasets = tuple(args.datasets) if args.datasets else None
    unknown = [name for name in datasets or () if name not in catalog.datasets]
    if unknown:
        raise SystemExit(
            f"No dataset {', '.join(map(repr, unknown))} here. "
            f"Available: {', '.join(catalog.datasets)}"
        )
    report = build_index(
        catalog,
        out,
        datasets=datasets,
        with_functional_groups=not args.no_functional_groups,
        progress=not args.quiet,
    )
    if args.quiet:
        print(report.summary())
    return 0


def _cmd_index_info(args: argparse.Namespace) -> int:
    from rpfr_visualizer.io.search import SqliteSearchBackend

    backend = SqliteSearchBackend(args.path, check_version=False)
    meta = backend.meta()
    print(f"index:   {args.path}")
    print(f"size:    {Path(args.path).stat().st_size / 1e6:.1f} MB")
    for key in sorted(meta):
        if key == "source_signature":
            continue
        print(f"{key + ':':16s} {meta[key]}")
    print(f"{'molecules:':16s} {backend.count()}")
    print("datasets:")
    for dataset, source_file, count in backend.source_signature():
        print(f"  {dataset:20s} {count:>8} molecules   ({source_file})")
    return 0


def _cmd_index_verify(args: argparse.Namespace) -> int:
    from rpfr_visualizer.io.search import SqliteSearchBackend

    problems: list[str] = []

    with sqlite3.connect(args.path) as conn:
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok":
        problems.append(f"integrity_check: {integrity}")
    else:
        print("integrity_check: ok")

    try:
        backend = SqliteSearchBackend(args.path)
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"index_version:   ok ({backend.meta().get('index_version')})")
    print(f"molecules:       {backend.count()}")

    stored_rdkit = backend.rdkit_version()
    try:
        import rdkit

        if stored_rdkit and stored_rdkit != rdkit.__version__:
            problems.append(
                f"built with RDKit {stored_rdkit}, running {rdkit.__version__} — "
                "canonical SMILES and fingerprints may differ; rebuild if lookups miss"
            )
        else:
            print(f"rdkit_version:   ok ({stored_rdkit})")
    except ImportError:
        print("rdkit_version:   skipped (RDKit not installed)")

    if args.raw or args.drive:
        catalog = _catalog_from_args(args)
        stored = {row[0]: (row[1], row[2]) for row in backend.source_signature()}
        for name in catalog.datasets:
            provider = catalog.get_provider(name)
            if name not in stored:
                problems.append(f"dataset {name!r} is not in the index")
                continue
            source_file, count = stored[name]
            actual = len(provider.list_keys())
            if actual != count:
                problems.append(f"dataset {name!r}: index has {count} molecules, file has {actual}")
            elif provider.path.name != source_file:
                # Renaming is fine; the index is path-independent by design.
                print(f"note: {name!r} built from {source_file}, now {provider.path.name}")
        missing = set(stored) - set(catalog.datasets)
        if missing:
            print(f"note: index also covers {', '.join(sorted(missing))} (not in catalog)")

    if problems:
        print("\nProblems:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("\nOK")
    return 0


def _cmd_models_split(args: argparse.Namespace) -> int:
    from rpfr_visualizer.empirical import split_hdf5

    try:
        split = split_hdf5(args.data, n_train=args.n_train, n_test=args.n_test, seed=args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    path = split.save(args.out)
    sizes = split.sizes
    print(
        f"{sizes['train']:,} train, {sizes['val']:,} validation, {sizes['test']:,} test "
        f"molecules (seed {split.seed}); {len(split.excluded):,} excluded"
    )
    print(f"wrote {path}  (fingerprint {split.fingerprint})")
    return 0


def _cmd_models_train(args: argparse.Namespace) -> int:
    from tqdm import tqdm

    from rpfr_visualizer.empirical import DatasetSplit, train_all

    split = DatasetSplit.load(args.split)
    out = Path(args.out) if args.out else Path(args.split).parent

    def progress(keys):
        return tqdm(keys, desc="reading molecules", unit="mol", disable=args.quiet)

    mpnn: dict[str, Any] = {
        name: value
        for name, value in (
            ("hidden", args.hidden),
            ("layers", args.layers),
            ("lr", args.lr),
            ("max_epochs", args.max_epochs),
            ("patience", args.patience),
            ("min_delta", args.min_delta),
            ("batch_size", args.batch_size),
            ("device", args.device),
        )
        if value is not None
    }
    if args.joint:
        mpnn["per_temperature"] = False
    if args.temperature_range is not None:
        mpnn["temperature_range"] = tuple(args.temperature_range)
    if args.warm_start is not None:
        mpnn["warm_start"] = True
        mpnn["anchors"] = args.warm_start

    def log(message: str) -> None:
        # Flushed, so a run logged to a file can be followed while it trains.
        print(message, flush=True)

    try:
        train_all(
            args.kinds,
            args.data,
            split,
            out,
            progress=progress,
            log=log,
            options={"mpnn": mpnn},
            grid=args.grid,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


def _cmd_models_evaluate(args: argparse.Namespace) -> int:
    from tqdm import tqdm

    from rpfr_visualizer.empirical.train import evaluate_saved

    def progress(keys):
        return tqdm(keys, desc="reading molecules", unit="mol", disable=args.quiet)

    try:
        saved = evaluate_saved(
            args.data,
            args.dir,
            args.names or None,
            progress=progress,
            log=lambda message: print(message, flush=True),
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    return 0 if saved else 1


def _cmd_models_list(args: argparse.Namespace) -> int:
    from rpfr_visualizer.empirical import ModelStore, format_scores
    from rpfr_visualizer.empirical.train import format_uncertainty

    store = ModelStore(args.dir)
    infos = store.infos()
    unavailable = store.unavailable()
    for name, reason in unavailable.items():
        print(f"{name}  (cannot be loaded: {reason})")
    if not infos:
        if not unavailable:
            print(f"No models in {args.dir}. Train some with `rpfr-visualizer models train`.")
        return 1
    split = store.split
    for name, info in infos.items():
        trained_on = (info.meta.get("split") or {}).get("fingerprint")
        note = "" if split and trained_on == split.fingerprint else "  (split not found here)"
        print(f"{name}  [{info.kind}]  {info.path.name}{note}")
        print(format_scores(info.meta))
        uncertainty = format_uncertainty(info.meta)
        if uncertainty:
            print(uncertainty)
        print()
    return 0


def demo_data_dir() -> Path:
    """Where ``--demo`` keeps its generated dataset.

    Beside the remembered GUI settings, so the demo lives with the rest of
    this tool's state rather than wherever the shell happened to be.
    """
    from rpfr_visualizer.gui.config import config_path

    return config_path().parent / "demo"


def _cmd_data_list(args: argparse.Namespace) -> int:
    from rpfr_visualizer.fetch import human_bytes, load_manifest

    for tier in load_manifest().values():
        print(f"{tier.key}  ({human_bytes(tier.total_bytes)}, {len(tier.artifacts)} files)")
        if tier.description:
            print(f"    {tier.description}")
        print(f"    from {tier.base_url}")
    return 0


def _cmd_data_fetch(args: argparse.Namespace) -> int:
    from rpfr_visualizer.fetch import FetchError, fetch_tier, human_bytes, load_manifest, verify

    tiers = load_manifest()
    tier = tiers.get(args.tier)
    if tier is None:
        raise SystemExit(f"Unknown tier {args.tier!r}. Available: {', '.join(sorted(tiers))}")

    root = Path(args.dest)

    if args.verify_only:
        bad = [a.name for a in tier.artifacts if not verify(a, root)]
        if bad:
            print(f"Missing or damaged under {root}:")
            for name in bad:
                print(f"  {name}")
            return 1
        print(f"All {len(tier.artifacts)} files present and verified under {root}.")
        return 0

    print(
        f"Fetching tier {tier.key!r}: {len(tier.artifacts)} files, "
        f"{human_bytes(tier.total_bytes)} into {root}"
    )
    try:
        for artifact, status in fetch_tier(tier, root, force=args.force):
            mark = "have" if status == "present" else "got "
            print(f"  {mark} {artifact.name}  ({human_bytes(artifact.size_bytes)})")
    except FetchError as exc:
        raise SystemExit(str(exc)) from exc

    print(f"\nDone. Open it with:\n  rpfr-visualizer gui --data {root}")
    return 0


def _cmd_gui(args: argparse.Namespace) -> int:
    # Imported here so `rpfr-visualizer index build` never loads RDKit or the server.
    from rpfr_visualizer.gui.server import launch

    data_dir = args.data
    index_path = args.index
    if args.demo:
        if args.data or args.drive:
            raise SystemExit(
                "--demo generates its own dataset; it cannot be combined with --data or --drive."
            )
        from rpfr_visualizer.demo import ensure_demo_data

        target = demo_data_dir()
        print(f"Building the demo dataset in {target} ...", flush=True)
        demo = ensure_demo_data(target)
        data_dir = str(demo.root)
        index_path = str(demo.index_path)
        print(
            "\nThis is a SYNTHETIC demo. Its five molecules and every beta value\n"
            "in them are invented, and say nothing about real isotope chemistry.\n"
            "It exists so the interface can be tried without a download.\n",
            flush=True,
        )

    return launch(
        data_dir=data_dir,
        index_path=index_path,
        drive_root=args.drive,
        dataset=args.dataset,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        max_stats_molecules=args.max_stats_molecules,
        reset_config=args.reset_config,
        verbose=args.verbose,
        dev=args.dev,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rpfr-visualizer", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    gui = sub.add_parser("gui", help="open the RPFR visualizer in a browser")
    # Default None, not "data": a hardcoded relative path resolves against the
    # process working directory, which is the bug this whole layer avoids.
    gui.add_argument(
        "--data",
        default=None,
        help="a .h5 file, a data directory, or a drive root (default: auto-discover)",
    )
    gui.add_argument("--index", default=None, help="path to a .sqlite search index")
    gui.add_argument(
        "--demo",
        action="store_true",
        help="run on a generated five-molecule dataset; needs no data files",
    )
    gui.add_argument(
        "--drive", default=None, help="folder holding qm9s/qm9s_rpfr_v*.h5 (newest is opened)"
    )
    gui.add_argument(
        "--dataset", default=None, help="dataset to open (default: the newest qm9s_vX.Y)"
    )
    gui.add_argument("--host", default="127.0.0.1", help="loopback address to bind")
    gui.add_argument("--port", type=int, default=8765, help="port (0 picks any free one)")
    gui.add_argument("--no-browser", action="store_true", help="do not open a browser")
    gui.add_argument(
        "--max-stats-molecules",
        type=int,
        default=None,
        help="molecules sampled for the colour-scale ranges (default 200)",
    )
    gui.add_argument("--reset-config", action="store_true", help="forget remembered settings")
    gui.add_argument("-v", "--verbose", action="store_true", help="log every request")
    gui.add_argument(
        "--dev",
        action="store_true",
        help="report browser-side errors to this terminal (implies --verbose)",
    )
    gui.set_defaults(func=_cmd_gui)

    data = sub.add_parser("data", help="download published data tiers")
    data_sub = data.add_subparsers(dest="data_command", required=True)

    data_list = data_sub.add_parser("list", help="show the tiers this version knows about")
    data_list.set_defaults(func=_cmd_data_list)

    fetch = data_sub.add_parser("fetch", help="download a tier and verify its checksums")
    fetch.add_argument(
        "--tier", default="qm9s-1pct", help="which tier to fetch (default: qm9s-1pct)"
    )
    fetch.add_argument("--dest", default="data", help="destination root (default: data)")
    fetch.add_argument("--force", action="store_true", help="re-download files that already verify")
    fetch.add_argument(
        "--verify-only",
        action="store_true",
        help="check what is already on disk and download nothing",
    )
    fetch.set_defaults(func=_cmd_data_fetch)

    index = sub.add_parser("index", help="manage the molecule search index")
    index_sub = index.add_subparsers(dest="index_command", required=True)

    build = index_sub.add_parser("build", help="build an index from HDF5 datasets")
    build.add_argument("--raw", default="data/raw", help="directory of HDF5 subsamples")
    build.add_argument(
        "--drive", default=None, help="folder holding qm9s/qm9s_rpfr_v*.h5 (newest is used)"
    )
    build.add_argument(
        "--out", default=None, help=f"output path (default data/cache/{INDEX_FILENAME})"
    )
    build.add_argument("--datasets", nargs="*", default=None, help="limit to these datasets")
    build.add_argument(
        "--no-functional-groups",
        action="store_true",
        help="skip precomputing functional-group membership",
    )
    build.add_argument("-q", "--quiet", action="store_true", help="only print the summary")
    build.set_defaults(func=_cmd_index_build)

    info = index_sub.add_parser("info", help="show what an index contains")
    info.add_argument("path", help="path to the .sqlite index")
    info.set_defaults(func=_cmd_index_info)

    verify = index_sub.add_parser("verify", help="check an index for damage or drift")
    verify.add_argument("path", help="path to the .sqlite index")
    verify.add_argument("--raw", default=None, help="cross-check against HDF5 files here")
    verify.add_argument("--drive", default=None, help="cross-check against the drive root")
    verify.set_defaults(func=_cmd_index_verify)

    models = sub.add_parser("models", help="train and inspect empirical beta models")
    models_sub = models.add_subparsers(dest="models_command", required=True)

    split = models_sub.add_parser("split", help="write the train/validation/test split")
    split.add_argument("--data", required=True, help="the full QM9s-RPFR .h5 file")
    split.add_argument("--out", default="data/models/split.json", help="where to write it")
    split.add_argument("--n-train", type=int, default=100_000, help="training molecules")
    split.add_argument("--n-test", type=int, default=24_000, help="test molecules")
    split.add_argument("--seed", type=int, default=0, help="shuffle seed")
    split.set_defaults(func=_cmd_models_split)

    train = models_sub.add_parser("train", help="fit, tune on validation, score on test")
    train.add_argument(
        "kinds", nargs="+", help="model kinds to train: bond_additivity, cluster_mean, mpnn"
    )
    train.add_argument("--data", required=True, help="the .h5 file the split was made from")
    train.add_argument("--split", default="data/models/split.json", help="split file")
    train.add_argument("--out", default=None, help="output directory (default: beside --split)")
    train.add_argument(
        "--grid",
        choices=GRID_LEVELS,
        default=DEFAULT_GRID,
        help="temperatures to fit: every stored one (fine), 29 of 72 (medium) or 16 (coarse); "
        "the rest are interpolated in 1/T and the model is saved as <kind>_<grid>",
    )
    train.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    mpnn = train.add_argument_group(
        "mpnn",
        "the grid validation searches and the training run. One network is trained per "
        "temperature; an interrupted run resumes from <out>/mpnn.checkpoint when re-run",
    )
    mpnn.add_argument("--hidden", type=int, nargs="+", help="hidden sizes (default: 64 128)")
    mpnn.add_argument("--layers", type=int, nargs="+", help="message-passing rounds (default: 3 4)")
    mpnn.add_argument("--lr", type=float, nargs="+", help="learning rates (default: 1e-3 3e-4)")
    mpnn.add_argument("--max-epochs", type=int, help="epoch limit per run (default: 200)")
    mpnn.add_argument("--patience", type=int, help="epochs without improvement (default: 20)")
    mpnn.add_argument(
        "--min-delta",
        type=float,
        help="relative validation improvement that resets --patience (default: 0, any)",
    )
    mpnn.add_argument("--batch-size", type=int, help="molecules per step (default: 64)")
    mpnn.add_argument("--device", help="cpu, mps or cuda (default: the best available)")
    mpnn.add_argument(
        "--joint",
        action="store_true",
        help="one network for every temperature, instead of one per temperature",
    )
    mpnn.add_argument(
        "--temperature-range",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help="train only the grid temperatures in [LO, HI] K; run more workers with other "
        "ranges and the same --out to train in parallel",
    )
    mpnn.add_argument(
        "--warm-start",
        type=float,
        nargs="*",
        metavar="K",
        help="train these temperatures from scratch (default: the lowest), then start every "
        "other one from its trained grid neighbour's weights",
    )
    train.set_defaults(func=_cmd_models_train)

    evaluate = models_sub.add_parser(
        "evaluate",
        help="re-score saved models and measure their uncertainty, without refitting",
    )
    evaluate.add_argument("names", nargs="*", help="models to evaluate (default: all)")
    evaluate.add_argument("--data", required=True, help="the HDF5 file the models were trained on")
    evaluate.add_argument("--dir", default="data/models", help="model directory (with split.json)")
    evaluate.add_argument("-q", "--quiet", action="store_true", help="no progress bar")
    evaluate.set_defaults(func=_cmd_models_evaluate)

    listing = models_sub.add_parser("list", help="show trained models and their test scores")
    listing.add_argument("--dir", default="data/models", help="model directory")
    listing.set_defaults(func=_cmd_models_list)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
