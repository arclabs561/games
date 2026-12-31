# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["huggingface_hub>=1.0", "numpy", "torch==2.9.1"]
# ///
"""Train on a rented GPU with Hugging Face Jobs, saving progress to a private dataset.

Needs an image with Rust, git and uv, because the battle engine is built here. The README has the
command. Upload pokemon/ou and teams.json to your dataset under ou/INPUT first. An engine.tar.gz there is
built in place of the public engine; it needs the same src/rust_env, data and column table.

    environment: DATASET (a private one of yours, NAME/DATASET), INPUT, RUN, MINUTES, HF_TOKEN (secret)
    arguments:   settings for pokemon.ou.train, e.g. battles=2048 threads=12

Always give threads: the machine reports the whole server's processors, not the ones rented.

Everything the run writes goes to runs/ou/RUN every few minutes. A job started again with the same
RUN continues from there. A RUN with nothing to continue from is refused unless NEW is set, so that a
mistyped name does not pay for training from nothing.
"""

import importlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

SOURCE = "https://github.com/JGoodlad/gen3ai"
EVERY = 600  # seconds between uploads


def main() -> int:
    # Taken out of the environment so the engine's build and the training never see it.
    token, dataset = os.environ.pop("HF_TOKEN"), os.environ["DATASET"]
    where, kept = f"ou/{os.environ['INPUT']}", f"runs/ou/{os.environ['RUN']}"
    files = [f"{where}/**", f"{kept}/*.pt", f"{kept}/*.json*"]  # with past, old saves are opponents
    got = Path(snapshot_download(dataset, repo_type="dataset", token=token, allow_patterns=files))
    work, run, engine = Path("/tmp/games"), Path("/tmp/run"), Path("/tmp/gen3ai")
    shutil.copytree(got / where, work)
    if (got / kept).exists():
        shutil.copytree(got / kept, run)
    if not (run / "latest.pt").exists() and "NEW" not in os.environ:
        sys.exit(f"nothing to continue in {kept}; set NEW=1 to train from nothing")
    run.mkdir(exist_ok=True)
    sys.path.insert(0, str(work))
    commit = importlib.import_module("pokemon.ou.engine").COMMIT

    def sh(*command: str, cwd: Path = engine) -> None:
        subprocess.run(command, cwd=cwd, check=True)

    engine.mkdir()
    if (own := work / "engine.tar.gz").exists():
        sh("tar", "-xzf", str(own))
    else:
        sh("git", "init", "-q")
        sh("git", "fetch", "-q", "--depth", "1", SOURCE, commit)
        sh("git", "checkout", "-q", "FETCH_HEAD")
    start = time.time()
    rust = engine / "src/rust_env"
    # The folder engine.py looks in, whatever the repository's own cargo settings say.
    sh("cargo", "build", "--release", "--locked", "-q", "--target-dir", "target", cwd=rust)
    print(f"engine built in {time.time() - start:.0f} s", flush=True)
    sh("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")

    # With this memory allocator the engine took 2.2 s of a round in place of 3.4 (RTX 5090, 26 threads).
    fast = sorted(Path("/usr/lib").glob("*/libmimalloc.so.2"))
    print("allocator:", *(fast or ["the system's; install libmimalloc2.0 for faster rounds"]))
    module = [sys.executable, "-u", "-m", "pokemon.ou.train"]
    training = subprocess.Popen(
        [*module, str(run), str(work / "teams.json"), os.environ["MINUTES"], *sys.argv[1:]],
        cwd=work,
        env=os.environ
        | dict(PYTHONPATH=str(work), GEN3AI_DIR=str(engine), LD_PRELOAD=" ".join(map(str, fast))),
    )

    def upload() -> None:
        HfApi(token=token).upload_folder(
            folder_path=str(run),
            path_in_repo=kept,
            repo_id=dataset,
            repo_type="dataset",
            ignore_patterns=["*.tmp"],
            commit_message=kept,
        )
        log = run / "log.jsonl"
        if log.exists():
            print(log.read_text().splitlines()[-1], flush=True)

    last = time.time()
    while training.poll() is None:
        time.sleep(5)
        if time.time() - last > EVERY:
            try:
                upload()
            except Exception as error:  # a failed upload must not end a paid run
                print("upload failed:", error, flush=True)
            last = time.time()
    for wait in (15, 60, 180, 300, 0):  # the last save is what the run was paid for
        try:
            upload()
            break
        except Exception as error:
            print("last upload failed:", error, flush=True)
            if not wait:
                raise
            time.sleep(wait)
    return training.returncode


if __name__ == "__main__":
    sys.exit(main())
