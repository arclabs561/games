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

# Rebuild the Typst PDFs; CI fails if they differ from the committed ones.
papers:
    uv run tools/typst_vendor.py hanabi/figures/last-draw.typ --svg
    uv run tools/typst_vendor.py cannonballs/cannonballs.typ --all
    uv run tools/typst_vendor.py docs/notebooks.typ --all
    uv run tools/typst_vendor.py docs/puzzles.typ --all
    uv run tools/typst_vendor.py drive_ya_nuts/drive_ya_nuts.typ --all
    uv run tools/typst_vendor.py egyptian_ratscrew/egyptian_ratscrew.typ --all
    uv run tools/typst_vendor.py erase/paper/erase.typ --all
    uv run tools/typst_vendor.py peggle/peggle.typ --all
    uv run tools/typst_vendor.py tenzi/tenzi.typ --all

# Everything CI runs, except the script lock and z3 checks and the PDF rebuild.
ci: check fmt-check typecheck test notebooks

# Review every PDF page with independent math, typography and layout reviewers.
[positional-arguments]
review-pages +args:
    uv run --locked --group tools python -m tools.review_pages "$@"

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
