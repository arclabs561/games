"""Keep third-party art, games, model weights and local files out of the public repository."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# Pictures need a license that allows copies. maps/README.md credits these.
PICTURES = "maps/data/spines/"
PICTURE = re.compile(r"\.(png|jpe?g|webp|gif|avif|bmp|ico)$", re.I)
NEVER = re.compile(
    r"\.(gba|gbc?|nds|sav|srm|pt|pth|ckpt|safetensors|onnx|pkl|pem|p12|sqlite3?|db|log|DS_Store)$"
    r"|(^|/)(\.env(\..*)?|\.venv|node_modules|__pycache__|dist)(/|$)|settings\.local\.json$",
    re.I,
)
LARGEST = 10_000_000


def problem(name, size):
    if NEVER.search(name):
        return "never belongs in the repository"
    if PICTURE.search(name) and not name.startswith(PICTURES):
        return "picture without a recorded license"
    if size > LARGEST:
        return "larger than 10 MB"
    return None


def test_only_files_that_belong_are_tracked():
    try:
        out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("Needs a Git checkout")
    names = [n for n in out.split("\0") if n and (ROOT / n).is_file()]
    assert len(names) > 1000
    found = {n: why for n in names if (why := problem(n, (ROOT / n).stat().st_size))}
    assert not found


@pytest.mark.parametrize(
    "name",
    ["pokemon/tower-reference.png", "a/Emerald.gba", "x/model.safetensors", ".env", "a/b.log"],
)
def test_unwanted_files_are_caught(name):
    assert problem(name, 1)


def test_licensed_pictures_and_plain_files_pass():
    assert problem("maps/data/spines/581.webp", 1) is None
    assert problem("book/build.py", 1) is None
    assert problem("pokemon/results/huge.json", LARGEST + 1)
