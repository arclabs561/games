# Lint, type-check and test contract for the games repo. See README.md for per-game usage.

export TY_UV := "scripts"

default:
    just --list

# Lint all Python, notebooks included.
check:
    uv run ruff check

# Format all Python in place.
fmt:
    uv run ruff format

# Check formatting without writing.
fmt-check:
    uv run ruff format --check

# Type-check the project and each PEP 723 script in its own environment.
typecheck:
    uv run ty check

# Run the tests.
test:
    uv run pytest

# Test the Gen 3 OU player with torch and its built engine. A skipped test fails: it checked nothing.
player-test:
    #!/usr/bin/env bash
    set -uo pipefail
    PYTHONPATH=. uv run -q --no-project --python 3.12 --with torch==2.9.1 --with numpy --with pytest \
        python -m pytest -q -rs -p no:cacheprovider tests/test_pokemon_ou_player.py tests/test_pokemon_ou.py tests/test_pokemon_ou_rivals.py tests/test_pokemon_ou_setup.py | tee /dev/stderr | grep SKIPPED >/dev/null
    ran=("${PIPESTATUS[@]}")
    [ "${ran[0]}" = 0 ] && [ "${ran[2]}" = 1 ]

# The belief programs that forecast how strong new teams are. NumPyro is not in the project's own environment.
belief-test:
    PYTHONPATH=. uv run -q --no-project --python 3.12 --with numpyro --with jax --with pytest \
        python -m pytest -q -rs -p no:cacheprovider tests/test_pokemon_beliefs.py

# Replay the published counts from the original survey records. Require both inputs.
evidence:
    FREECELL_SURVEY_REPO="${FREECELL_SURVEY_REPO:-.}" AH2AC2="${AH2AC2:-data/ah2ac2}" uv run pytest tests/test_freecell.py::test_recover_coverage_from_local_compute_commits tests/test_hanabi_deductions.py::test_all_recorded_turns

# Rerun every notebook and compare its text and figures with the committed ones.
notebooks:
    uv run pytest -p tests.nbval_figures --nbval --nbval-current-env --nbval-sanitize-with tests/nbval_sanitize.cfg $(git ls-files '*.ipynb')

# Build the puzzles and the saved notebooks as separate offline editions.
reader:
    uv run --group tools python -m tools.read_questions
    uv run --group tools python tools/read_notebooks.py

# Export the committed skills without client settings or local files.
plugin:
    mkdir -p dist
    git archive --format=zip --prefix=game-studies/ --output=dist/game-studies.zip HEAD:.claude plugin.json skills

# Rerun every notebook and save its new outputs.
execute:
    for nb in $(git ls-files '*.ipynb'); do uv run jupyter execute --inplace "$nb"; done

# Build one game’s print, phone and HTML paper editions from its catalog slug.
[positional-arguments]
paper slug:
    uv run --no-project book/catalog.py paper "$1"

# Rebuild the individual print, phone and HTML editions from the catalog.
papers:
    uv run --no-project book/catalog.py papers

# Build HTML alone for one catalog entry.
[positional-arguments]
paper-html slug:
    uv run --no-project -m book.paper_site --slug "$1"

# Build the offline HTML library with the standalone PDFs that `just papers` last built.
paper-site:
    uv run --no-project -m book.paper_site

# Publish the built library to a registered private Pokémon gallery.
[positional-arguments]
publish-papers folder: paper-site
    uv run --locked -m pokemon.paper_publish "$1"

# Build both books and check their saved pages against the individual papers.
book: papers
    uv run --locked book/build.py
    uv run --locked book/verify.py --self-test

# Build a chapter alone, with paired desktop pages and a single-column phone edition.
[positional-arguments]
chapter slug out="dist/chapters":
    uv run --locked book/build.py --chapter "$1" --out "$2"

# Replay the checks cited in the book. Verify selected finite claims independently.
book-check:
    uv run --no-project book/catalog.py examples
    uv run --locked tools/prove_book.py
    uv run --locked erase/smt/z3_lemmas.py
    uv run --locked book/verify.py --self-test

# Everything CI runs, except the script lock and z3 checks and the PDF build.
ci: check fmt-check typecheck test notebooks

# Review every PDF page with independent math, typography and layout reviewers.
[positional-arguments]
review-pages +args:
    uv run --locked --group tools python -m tools.review_pages "$@"

# Sample independent readings of the same pages and check their findings together.
[positional-arguments]
review-samples +args:
    uv run --locked --group tools python -m tools.review_samples "$@"

# Rebuild distributions and the dashboard from a saved report without model calls.
[positional-arguments]
review-distribution +args:
    uv run --locked --group tools python -m tools.review_distribution "$@"

# Render the blinded Boggle trial. Add --live to run and score the sampler.
[positional-arguments]
review-benchmark +args:
    uv run --locked --group tools python -m tools.review_samples --benchmark "$@"

# Record a rejection and the reason without changing the manuscript.
[positional-arguments]
review-reject +args:
    uv run --locked --group tools python -m tools.review_dispositions "$@"

# Freeze goals and compare candidate pages against the retained best.
[positional-arguments]
review-pass +args:
    uv run --locked --group tools python -m tools.review_pass "$@"

# Track one document across revisions and retain the best version of each era.
[positional-arguments]
review-history +args:
    uv run --locked --group tools python -m tools.review_history "$@"

# Preview source evidence for each game. Add --live for cached relevance judgments.
[positional-arguments]
review-relevance +args:
    uv run --locked --group tools python -m tools.review_relevance "$@"

# Fetch and build pinned public battle dependencies in an external folder.
[positional-arguments]
frontier-setup deps:
    uv run --locked --group pokemon python -m pokemon.frontier_setup "$1"

# Serve the local level-50 Tower against the pinned trainer scripts.
[positional-arguments]
frontier-play deps:
    uv run --locked --group pokemon python -m pokemon.tower_play --deps "$1" --port 17435

# Verify the recorded battles and run the integration tests against those sources.
[positional-arguments]
frontier-check deps:
    uv run --locked --group pokemon python -m pokemon.tower_story --sim "$1/showdown/dist/sim"
    uv run --locked --group pokemon python -m pokemon.submission pokemon/submissions/emerald.json --deps "$1" > /dev/null
    POKEEMERALD_SOURCE="$1/pokeemerald" SHOWDOWN_SIM="$1/showdown/dist/sim" uv run --locked --group pokemon python -m pytest -q -rs tests/test_pokemon*.py

# Render the portable study pages and link them to the game papers.
[positional-arguments]
frontier-site deps: (frontier-editions deps)

# Rebuild all Pokémon editions and recorded plots; omit folder for the portable site.
[positional-arguments]
frontier-editions deps folder="":
    uv run --locked --group pokemon --group tools python -m pokemon.edition_build "$1" "$2"

# List archived checks, or require the named checks to execute without skips.
[positional-arguments]
evidence-check *names:
    uv run --locked --inexact python -m tools.evidence "$@"

# Download the default ten retail-game source reconstructions outside the checkout.
[positional-arguments]
frontier-sources folder:
    uv run --locked --group pokemon python -m pokemon.game_sources --root "$1"

# One seed through all seven Emerald facility models.
[positional-arguments]
frontier-island deps out seed="1":
    uv run --locked --group pokemon python -m pokemon.frontier_island --deps "$1" --out "$2" --seed "$3"

# Run the P82 batch worker. Feed newline-delimited Tower requests on stdin.
[positional-arguments]
frontier-batch deps:
    node --max-semi-space-size=32 pokemon/emerald_worker.js "$1/showdown/dist/sim" "$1/pokeemerald"

# Replay the whole P42 panel, updating counters on the registered private gallery.
[positional-arguments]
frontier-live deps out:
    uv run --locked --group pokemon python -m pokemon.replay_board --deps "$1" --out "$2"
