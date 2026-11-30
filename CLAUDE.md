# CLAUDE.md — Project Instructions for Claude Code

## Workspace and AI rules

This repo lives in `~/RPFR/RPFR-visualizer` (old path `~/RPFR-visualizer` is a link). Start sessions in `~/RPFR`; the AI rules per repo are in `~/RPFR/CLAUDE.md`, "Three repos", and override this file where they differ. For this repo (Simon, 2026-11-30):

- The repo is **public**. Claude attribution lines in commits are fine.
- Claude commits on feature branches without asking (cadence below); asks before any push, PR or merge.
- Before every commit: tests, lint and format (below); no personal data (home paths such as `/Users/...`, email addresses); notebooks committed without outputs (`test_no_outputs_are_committed`).
- `.claude/` is excluded in `.git/info/exclude`; `data/` is gitignored and stays local.
- RPFR everywhere, to match the papers: labels, CSV columns, API keys and code names (`rpfr_at`, ...); old β names exist only as deprecated aliases (`_deprecated.py`). The one-site mass-law quantity is ¹⁷/¹⁸κ.
- Name the repo in git commands run from `~/RPFR`: `git -C RPFR-visualizer ...`.

## Project Overview

**RPFR-visualizer** (package `rpfr-visualizer`, module `rpfr_visualizer`) is a browser explorer and Python package for the QM9s-RPFR isotope effects database. It provides HDF5 loading (schema 2.6, `docs/schema.md`), QC validation, search, per-site fingerprint
visualization, and a standalone browser explorer (`rpfr-visualizer gui`).

## Architecture

```
src/rpfr_visualizer/
├── io/                   # Loader, schema, validation, search
│   ├── loader.py         # QM9sDataset — primary data access
│   ├── schema.py         # HDF5 field definitions (SCHEMA_VERSION there is older than docs/schema.md)
│   ├── validate.py       # QC pass derivation
│   ├── molecule_index.py # Molecule index for search
│   ├── providers.py, temperature_grids.py
│   └── search/           # Query grammar and search index
├── qc/                   # Structured QC engine
├── analysis/             # Fractionation, temperature fits, clumping, mass law, stats
├── empirical/            # Empirical models (docs/models.md)
├── viz/                  # Fingerprint rendering; viz/explorer/ is state/controller/view
├── gui/                  # Standalone local web app over ExplorerController
├── cli.py, fetch.py, demo.py
└── data/
```

Local data (`data/`, never committed): `data/raw` holds 1 % subsamples of v2.2 and v2.6. The papers use `qm9s_rpfr_v2.8.h5` on the T7 disk.

## Commands

```bash
# Install all dependencies (including dev tools)
uv sync --all-extras

# Run all tests
uv run pytest tests/ -v

# Run tests with coverage
uv run pytest tests/ --cov=rpfr_visualizer --cov-report=term-missing

# Lint
uv run ruff check src/ tests/

# Auto-fix lint issues
uv run ruff check src/ tests/ --fix

# Format code
uv run ruff format src/ tests/

# Type check
uv run mypy src/rpfr_visualizer --ignore-missing-imports
```

## Working on the GUI

```bash
# Start it. Never opens a browser; --fixture builds a five-molecule dataset once.
uv run python scripts/dev_gui.py --fixture --port 8765 \
    --log /tmp/gui.log --pid-file /tmp/gui.pid
until curl -sf http://127.0.0.1:8765/healthz >/dev/null; do sleep 0.2; done

# Drive it.
curl -s -XPOST localhost:8765/api/search -H 'Content-Type: application/json' -d '{"query":"C"}'

# What did the browser complain about? (--dev is implied by dev_gui.py)
curl -s localhost:8765/api/_client_error | python -m json.tool
tail -40 /tmp/gui.log

kill "$(cat /tmp/gui.pid)"
```

Tests, cheapest first — run in this order and most cycles never start a browser:

```bash
uv run pytest tests/unit/gui --no-cov -q             # ~1 s, incl. static contracts
uv run pytest tests/e2e --no-cov -q -x --lf          # ~4 s, real browser
uv run pytest tests/e2e -k gallery --gallery --no-cov  # writes tests/e2e/_screens/*.png
```

- **A front-end edit needs no restart.** The static assets are re-read per
  request and served `no-store`, so reloading the browser is enough. Protect
  that property. A Python edit needs `dev_gui.py` restarted (~1 s, fixture cached).
- Always `--no-cov` in the loop: `addopts` forces coverage and writes
  `coverage.xml` on every run.
- The `e2e` extra drives the Chrome already installed (`channel="chrome"`), so
  there is no `playwright install` step. `tests/e2e` skips itself when the extra
  is missing.
- To watch it drive: add `--headed --slowmo 400`.

## Git & Branching Strategy

- **`main`**: Stable, release-ready code. **Never commit directly.**
- **`develop`**: Integration branch. Feature branches merge here first. **Never commit directly.**
- **`feature/<name>`**: For new features. Always branch from `develop`.
- **`fix/<name>`**: For bug fixes. Always branch from `develop` (or `main` for hotfixes).

### Workflow — MANDATORY

**Before writing ANY code changes**, you MUST:

1. Ensure the `develop` branch exists. If not, create it from `main`.
2. Create a new `feature/<name>` or `fix/<name>` branch from `develop`.
3. Only then start making changes on that branch.

**Rules:**

- **Never commit directly to `main` or `develop`** — always use feature/fix branches.
- **One branch per logical change** — do not mix unrelated features or fixes in one branch.
- **Commit often** — do not wait for the user to ask. After each logical milestone, commit immediately.
- **Work incrementally** — small, focused commits. Do not batch an entire feature into one commit at the end of a session.
- **Run the full test suite + lint before every commit** (`uv run pytest tests/ -v && uv run ruff check src/ tests/ && uv run ruff format --check src/ tests/`).
- **Ask the user before**: pushing to any remote branch, creating pull requests, or merging branches.
- **Ask the user before merging** any branch into `develop` or `main`.

### Commit cadence — MANDATORY for agents

Commit proactively during implementation. **Do not leave large uncommitted diffs** at the end of a task.

**Commit after each of these (whichever comes first):**

1. A working, tested slice (e.g. one module, one check category, one bug fix + test)
2. Docs or config that stand alone (README, schema, CI tweak)
3. Before switching to a unrelated subtask
4. Before a long-running command (notebook QC scan, full-dataset validation)

**Typical split on a feature branch:**

```
feat: add QC models and thresholds
feat: add frequency and structure checks
feat: wire QC engine and loader integration
test: add QC engine and export tests
docs: add dataset QC examples notebook
```

**Do not** accumulate code + tests + docs + refactors across hours and commit once. **Do** push commits to the feature branch often (local only until the user approves `git push`).

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add QC summary panel to viz module
fix: correct rpfr_at for off-grid temperatures
docs: update schema.md with v2.1 attrs
test: add loader edge case for missing coordinates
refactor: extract HDF5 decode helpers
chore: update CI workflow versions
```

## Code Style

- **Line length**: 100 characters
- **Formatter**: Ruff (also handles import sorting)
- **Type hints**: Required on all public API functions
- **Docstrings**: Google style
- **Python**: 3.10+ (use modern syntax — `X | Y` unions, etc.)

## Testing

- Tests live in `tests/unit/` and `tests/integration/`
- Shared fixtures in `tests/conftest.py`
- Always run the full test suite before committing
- Coverage is tracked via Codecov

## Key Documentation

- `docs/schema.md` — HDF5 field reference
- `docs/ARCHITECTURE.md` — package layer overview
- `docs/quickstart.ipynb` — minimal working example
- `docs/explorer_tutorial.ipynb` — tour of the Python API behind the app
- `docs/gui.md` — the standalone explorer
- `docs/models.md`, `docs/search.md`, `docs/qc.md` — empirical models, search, QC

## Scope

This repository is the QM9s visualizer only. Do not add reaction-network, KIE/EIE,
or other-dataset (green, solvation, qme14s) code, and do not commit internal
working notes or design documents.
