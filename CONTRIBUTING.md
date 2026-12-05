# Contributing

Set up a development checkout:

```bash
git clone https://github.com/tomoking2004/train4all.git
cd train4all
pip install -e ".[dev]"
```

| Command | Purpose |
| :-- | :-- |
| `pytest` | Run the suite. |
| `pytest --cov` | Run it under coverage, which fails below 80% — the gate before a release. |
| `ruff check` | Lint. |
| `mypy` | Type-check the package and the suite. Configured in `pyproject.toml`, so it needs no arguments. |

Coverage is a property of the *whole* suite, so its floor is enforced only when the whole suite runs — `pytest tests/test_phase.py` stays a fast, focused loop rather than a failure that says nothing about the code under test.

`ruff check`, `mypy`, and `pytest --cov` run in CI on every push and pull request, on Ubuntu and on Windows, for each Python version this package claims to support. That matrix is not a second list to keep in step by hand: `tests/test_docs.py` holds it equal to pyproject's classifiers, so a version promised in the metadata cannot go untested.

The suite also holds the documentation to the code: every exported name, constructor argument, class constant, and dashboard setting must appear in `README.md` or under `docs/`, or `tests/test_public_api.py` fails. The reference cannot quietly fall behind the thing it describes. `tests/test_docs.py` does the same for the pages themselves — every link between them resolves, and `README.ja.md` carries the same code, the same sections, and the same links as `README.md`.

## Scripts

`scripts/` holds what the README and the guides under `docs/` are made from. The images in `assets/` are not drawn by hand — a script shoots them from the code — and the Quick Start is run from `README.md` rather than from a copy of it, so neither can fall behind what it shows. The extra packages these scripts need are not in `pyproject.toml`, which lists only what train4all itself and its checks depend on.

| Command | Purpose |
| :-- | :-- |
| `python scripts/shoot.py` | Rewrite all four images in `assets/`. The dashboard shots are a staged run played into a real browser; the console shot is the [Quick Start](README.md#quick-start), read out of `README.md` and run on MNIST. Takes about two minutes. |
| `python scripts/demo_dashboard.py` | Open the dashboard on that same staged run and hold it there — the way to look at a change to the dashboard before shooting it. |
| `python scripts/quickstart.py` | Run the [Quick Start](README.md#quick-start) as printed — the code is read out of `README.md`, not kept as a copy. Runs from the repository root and deletes `run/` first, so it is always a first run. Needs only `torchvision`. |

`shoot.py` needs `pip install playwright pillow torchvision`, and drives the installed Microsoft Edge, so there is no browser to download. Its runs live in temp folders, so the images are the only tracked files it touches. `demo_dashboard.py` needs nothing beyond train4all itself.
