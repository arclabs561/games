# Build, test and reproduce

The [front page](../README.md) is for readers. This page is for running the studies and rebuilding the book.

The repository is a [uv](https://docs.astral.sh/uv/) project and needs Python 3.12 or later.

```bash
uv sync --locked --all-groups --no-group codenames-gpu --no-group hanabi-jax   # every game's packages, plus pytest, ruff and ty (the two groups left out are CUDA builds, for GPU jobs)
uv run pytest
uv run ruff check
TY_UV=scripts uv run ty check    # also checks each Erase script in its own environment
just ci                          # lint, formatting, types, tests and notebook replay
```

## Build the offline readers

For offline reading, `just reader` builds two files. In `dist/questions.html`, open the hint, the answer or a passage from the study. In `dist/notebooks.html`, follow the calculations with saved figures, formulas and code you can expand.

For HTML papers, `just paper-html pokemon` builds one paper. `just paper-site`
builds the full library at `dist/papers/index.html`, with the phone and print
PDFs that `just papers` last built. The [book guide](../book/README.md) describes the
shared catalog and edition commands.

To compare revisions at phone and desktop sizes, [review the rendered pages](review.md). The reviewer saves the strongest version it has seen for each reader task.

## Replay the original records

Run `just evidence-check` to see the six archive checks and their inputs.
With the relevant dependency groups installed, `just evidence-check p11 p14`
requires both Pokémon checks to run without skips. Use `all` for all six.

The FreeCell and Hanabi checks need records outside a checkout of main. The ordinary test suite skips them when their inputs are unset. Run `just evidence` to require both. It checks the FreeCell survey against the archived solver records and repeats the Hanabi deductions from the original games.

Fetch the [three FreeCell compute commits](../freecell/README.md#data) or point `FREECELL_SURVEY_REPO` at a clone that has them. Follow the [Hanabi download instructions](../hanabi/results/matched.md#reproduce) or set `AH2AC2` to the folder holding the four files. The defaults are this checkout and `data/ah2ac2`.

The [Pokémon replay guide](../pokemon/README.md#replay-an-emerald-battle-from-a-checkout)
uses `just frontier-setup DEPS` to fetch and build pinned external dependencies,
then `just frontier-check DEPS` to replay recorded battles and run the tests.
It also explains which checks need separate historical archives.

## Run a study

The [experiment index](../experiments/README.md) links plans and results across
games. For Pokémon, the [Frontier study index](../pokemon/results/frontier-studies.md)
tracks the later team, player and tournament experiments.

Each game except Erase is a Python package. Run a module from the repository root:

```bash
uv run python -m drive_ya_nuts.solver
uv run python -m hanabi.information
uv run python -m peggle.peggle
uv run python -m pokemon.graph   # writes display/graph.json, then serves the page on port 8000
uv run python -m tenzi.tenzi
```

A game's third-party packages are the dependency group named after its folder (`uv run --group tenzi ...`). The Erase scripts stay standalone, as the paper describes: most need only the standard library, and the z3 checks list their packages in an inline header (PEP 723) that `uv run` reads:

```bash
python3 erase/erase.py 4 4 6 9 5 8 5 --center 7 5 1 8
uv run erase/smt/z3_lemmas.py
```

The five puzzles and their answers come from [QUESTIONS.md](../QUESTIONS.md). Run `just papers` to rebuild both booklets and all the papers. Run `just book` to include both bound editions and the independent link checks.

The PDFs are not in Git. The links on the front page download the newest [release](https://github.com/arclabs561/games/releases/latest), and pushing a tag named `papers-` and the date publishes a new one. CI builds and checks every PDF on each push and keeps them with the run for 14 days.

Each paper has a Typst source in its game's folder. `uv run tools/typst_vendor.py peggle/peggle.typ` builds one, even when the Typst package registry is unreachable. It uses only Typst's own fonts and any committed beside the paper, and the PDFs record no build date, so a rebuild gives the same bytes.

To build just the notebook collection without Jupyter, run `uv run --group tools python tools/read_notebooks.py`. To execute a notebook, use its folder's dependency group:

```bash
uv run --group boggle --with jupyter jupyter lab boggle/boggle.ipynb
```

Run `just notebooks` to replay the saved text and figures. CI uses [nbval](https://github.com/computationalmodelling/nbval) with a [pixel comparison](../tests/nbval_figures.py) for plots. To refresh one notebook, run `uv run jupyter execute --inplace` on its file. Use `just execute` for all seven.

The [six study skills](../AGENTS.md#skills) cover proofs, experiments, notebooks and writing. Run `just plugin` to package them from the current commit.

Before revising a study, [check whether its question fits the game](review.md#would-a-player-ask-this). Run `just review-relevance --out .state/questions` to preview the evidence locally.

## Diagrams and proofs

Look at the seven hexagons at the top of the [Drive Ya Nuts solver](../drive_ya_nuts/solver.py). Fix the middle nut. At each outer position only one number can face the center, so a piece fits there in at most one orientation. [The twenty-solution puzzle](../drive_ya_nuts/README.md#twenty-solutions-yet-one-nut-cannot-be-the-center) asks the reverse question. Can a piece be shut out of the center in every solution?
