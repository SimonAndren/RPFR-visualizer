"""The command line: argument parsing, dispatch, and the --demo guard.

cli.py is the package's only entry point and had no test at all, so a typo in a
flag name or a broken dispatch would have reached a user before it reached CI.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rpfr_visualizer.cli import _cmd_gui, build_parser, demo_data_dir


def parse(argv: list[str]):
    return build_parser().parse_args(argv)


# --- dispatch ---------------------------------------------------------------


def test_every_subcommand_binds_a_handler() -> None:
    for argv in (
        ["gui"],
        ["index", "build"],
        ["index", "info", "x.sqlite"],
        ["index", "verify", "x.sqlite"],
        ["models", "split", "--data", "x.h5"],
        ["models", "train", "cluster_mean", "--data", "x.h5"],
        ["models", "list"],
    ):
        assert callable(parse(argv).func), argv


def test_a_bare_invocation_is_an_error() -> None:
    """A subcommand is required, so `rpfr-visualizer` alone must not silently do
    nothing."""
    with pytest.raises(SystemExit):
        parse([])


def test_an_unknown_subcommand_is_an_error() -> None:
    with pytest.raises(SystemExit):
        parse(["explore"])


# --- gui --------------------------------------------------------------------


def test_gui_defaults_discover_rather_than_guess() -> None:
    """--data defaults to None, never to a relative path: a hardcoded relative
    default resolves against the process working directory."""
    args = parse(["gui"])
    assert args.data is None
    assert args.index is None
    assert args.drive is None
    assert args.dataset is None
    assert args.demo is False
    assert args.host == "127.0.0.1"
    assert args.port == 8765
    assert args.no_browser is False
    assert args.dev is False


def test_gui_binds_loopback_by_default() -> None:
    """The app has no authentication, so the default bind must not be routable."""
    assert parse(["gui"]).host == "127.0.0.1"


def test_gui_flags_round_trip() -> None:
    args = parse(
        ["gui", "--data", "d", "--index", "i", "--dataset", "qm9s", "--port", "0", "--no-browser"]
    )
    assert (args.data, args.index, args.dataset, args.port) == ("d", "i", "qm9s", 0)
    assert args.no_browser is True


def test_demo_is_off_unless_asked() -> None:
    assert parse(["gui"]).demo is False
    assert parse(["gui", "--demo"]).demo is True


@pytest.mark.parametrize("conflicting", [["--data", "somewhere"], ["--drive", "somewhere"]])
def test_demo_refuses_to_combine_with_a_data_source(conflicting: list[str]) -> None:
    """--demo generates its own dataset. Silently ignoring --data would open
    something other than what the user named."""
    args = parse(["gui", "--demo", *conflicting])
    with pytest.raises(SystemExit) as excinfo:
        _cmd_gui(args)
    assert "--demo" in str(excinfo.value)


def test_demo_data_dir_sits_beside_the_remembered_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("RPFR_VISUALIZER_GUI_CONFIG", str(tmp_path / "gui.json"))
    assert demo_data_dir() == tmp_path / "demo"


# --- index ------------------------------------------------------------------


def test_index_build_defaults_to_the_repo_layout() -> None:
    args = parse(["index", "build"])
    assert args.raw == "data/raw"
    assert args.drive is None
    assert args.out is None
    assert args.no_functional_groups is False


def test_index_build_accepts_a_dataset_subset() -> None:
    args = parse(["index", "build", "--datasets", "qm9s_v2.2", "qm9s_skip"])
    assert args.datasets == ["qm9s_v2.2", "qm9s_skip"]


def test_index_build_names_the_datasets_it_has(synthetic_h5_path, tmp_path) -> None:
    """A wrong --datasets name is a message listing the right ones, not a traceback."""
    import shutil

    from rpfr_visualizer.cli import main

    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(synthetic_h5_path, raw / "qm9s_v2.6_1pt.h5")
    with pytest.raises(SystemExit, match=r"No dataset 'nope'.*Available: "):
        main(["index", "build", "--raw", str(raw), "--datasets", "nope"])


def test_index_info_and_verify_take_a_path() -> None:
    assert parse(["index", "info", "a.sqlite"]).path == "a.sqlite"
    verify = parse(["index", "verify", "b.sqlite", "--raw", "data/raw"])
    assert (verify.path, verify.raw) == ("b.sqlite", "data/raw")


def test_index_requires_a_subcommand() -> None:
    with pytest.raises(SystemExit):
        parse(["index"])


# --- data -------------------------------------------------------------------


def test_data_requires_a_subcommand() -> None:
    with pytest.raises(SystemExit):
        parse(["data"])


def test_data_list_binds_a_handler() -> None:
    assert callable(parse(["data", "list"]).func)


def test_data_fetch_defaults_to_the_small_tier_and_the_repo_layout() -> None:
    args = parse(["data", "fetch"])
    assert args.tier == "qm9s-1pct"
    assert args.dest == "data"
    assert args.force is False
    assert args.verify_only is False


def test_data_fetch_flags_round_trip() -> None:
    args = parse(["data", "fetch", "--tier", "full", "--dest", "/tmp/x", "--force"])
    assert (args.tier, args.dest, args.force) == ("full", "/tmp/x", True)


def test_data_fetch_rejects_an_unknown_tier() -> None:
    """Naming a tier that does not exist must say which do, not 404 mid-download."""
    from rpfr_visualizer.cli import _cmd_data_fetch

    with pytest.raises(SystemExit) as excinfo:
        _cmd_data_fetch(parse(["data", "fetch", "--tier", "nonesuch"]))
    assert "nonesuch" in str(excinfo.value)
    assert "qm9s-1pct" in str(excinfo.value)


def test_verify_only_reports_missing_files_without_downloading(tmp_path: Path) -> None:
    from rpfr_visualizer.cli import _cmd_data_fetch

    code = _cmd_data_fetch(parse(["data", "fetch", "--verify-only", "--dest", str(tmp_path)]))

    assert code == 1


# --- models -----------------------------------------------------------------


def test_models_split_defaults_to_the_100k_24k_protocol() -> None:
    args = parse(["models", "split", "--data", "x.h5"])
    assert (args.n_train, args.n_test, args.seed) == (100_000, 24_000, 0)


def test_models_split_train_list_round_trip(synthetic_h5_path, tmp_path, capsys) -> None:
    from rpfr_visualizer.cli import main

    split = tmp_path / "split.json"
    data = str(synthetic_h5_path)
    assert (
        main(
            [
                "models",
                "split",
                "--data",
                data,
                "--n-train",
                "1",
                "--n-test",
                "1",
                "--out",
                str(split),
            ]
        )
        == 0
    )
    assert (
        main(["models", "train", "cluster_mean", "--data", data, "--split", str(split), "-q"]) == 0
    )
    assert (tmp_path / "cluster_mean.npz").is_file()
    capsys.readouterr()
    assert main(["models", "list", "--dir", str(tmp_path)]) == 0
    assert "Cluster mean" in capsys.readouterr().out


def test_models_evaluate_rescores_and_list_shows_uncertainty(
    synthetic_h5_path, tmp_path, capsys
) -> None:
    from rpfr_visualizer.cli import main

    data, split_path = str(synthetic_h5_path), str(tmp_path / "split.json")
    args = ["--n-train", "1", "--n-test", "1"]
    assert main(["models", "split", "--data", data, "--out", split_path, *args]) == 0
    assert main(["models", "train", "cluster_mean", "--data", data, "--split", split_path]) == 0
    (tmp_path / "environments.npz").unlink()
    capsys.readouterr()

    assert main(["models", "evaluate", "--data", data, "--dir", str(tmp_path), "-q"]) == 0
    assert (tmp_path / "environments.npz").exists()
    assert "σ" in capsys.readouterr().out

    assert main(["models", "list", "--dir", str(tmp_path)]) == 0
    assert "match radius" in capsys.readouterr().out


def test_models_split_explains_a_file_too_small_for_the_protocol(synthetic_h5_path) -> None:
    from rpfr_visualizer.cli import main

    with pytest.raises(SystemExit, match="--n-train"):
        main(["models", "split", "--data", str(synthetic_h5_path), "--out", "/dev/null"])


def test_models_list_with_nothing_trained_says_how(tmp_path, capsys) -> None:
    from rpfr_visualizer.cli import main

    assert main(["models", "list", "--dir", str(tmp_path)]) == 1
    assert "models train" in capsys.readouterr().out
