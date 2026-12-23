"""Build pinned public dependencies for the Frontier studies in a chosen folder."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from pokemon.emerald_pool import PRET_COMMIT
from pokemon.sources import SHOWDOWN_COMMIT


def run(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def checkout(path, url, commit):
    """Fetch a fresh checkout or verify an existing clean pinned checkout."""
    if not path.exists():
        if not url:
            raise ValueError(f"Missing dependency {path}. Run just frontier-setup first.")
        run("git", "clone", "--no-checkout", url, str(path))
        run("git", "checkout", "--detach", commit, cwd=path)
    top = Path(run("git", "rev-parse", "--show-toplevel", cwd=path)).resolve()
    if top != path.resolve():
        raise ValueError(f"Dependency must be a checkout root: {path}")
    flags = run("git", "ls-files", "-v", cwd=path).splitlines()
    if any(line[0].islower() or line.startswith("S ") for line in flags):
        raise ValueError(f"Hidden index flags in {path}")
    if run("git", "rev-parse", "HEAD", cwd=path) != commit:
        raise ValueError(f"Wrong revision in {path}")
    if run("git", "status", "--porcelain", "--untracked-files=all", cwd=path):
        raise ValueError(f"Dependency edits or untracked files in {path}")


def verify_engine(sim):
    """Match the compiled simulator, data, config and library to the recorded run."""
    from pokemon.emerald_probe import identity

    recorded = json.loads((Path(__file__).parent / "results/p15-rematch.json").read_bytes())
    actual = identity(sim)["compiled"]
    if actual != recorded["source"]["compiled"]:
        raise ValueError("Compiled Showdown differs from the recorded rematch")
    return actual


def verified_inputs(deps):
    """Return the checked Emerald tree, simulator directory and compiled fingerprint."""
    root, engine = deps.resolve() / "pokeemerald", deps.resolve() / "showdown"
    checkout(root, "", PRET_COMMIT)
    checkout(engine, "", SHOWDOWN_COMMIT)
    sim = engine / "dist/sim"
    return root, sim, verify_engine(sim)


def setup(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    showdown, emerald = root / "showdown", root / "pokeemerald"
    checkout(showdown, "https://github.com/smogon/pokemon-showdown.git", SHOWDOWN_COMMIT)
    checkout(emerald, "https://github.com/pret/pokeemerald.git", PRET_COMMIT)
    lock = hashlib.sha256((showdown / "package-lock.json").read_bytes()).hexdigest()
    run("npm", "ci", "--ignore-scripts", "--include=dev", "--include=optional", cwd=showdown)
    run("node", "build", cwd=showdown)
    checkout(showdown, "", SHOWDOWN_COMMIT)
    sim = showdown / "dist/sim"
    run(
        "node",
        "-e",
        "const s=require(process.argv[1]); if(!s.Battle || !s.TeamValidator) process.exit(1)",
        str(sim),
    )
    receipt = dict(
        showdown=SHOWDOWN_COMMIT,
        emerald=PRET_COMMIT,
        package_lock_sha256=lock,
        compiled=verify_engine(sim),
        node=run("node", "--version"),
        npm=run("npm", "--version"),
        simulator=str(sim),
        emerald_source=str(emerald),
    )
    (root / "setup.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Dependency folder outside the source checkout")
    args = parser.parse_args()
    print(json.dumps(setup(args.root), indent=2))


if __name__ == "__main__":
    main()
