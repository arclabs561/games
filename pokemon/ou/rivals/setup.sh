#!/usr/bin/env bash
# setup.sh PART...   Fetches and builds what the rivals need, each at a fixed version. Run again, it does what is missing.
#   engine    gen3ai's Rust port of Showdown and Showdown itself, in GEN3AI_DIR
#   metamon   Metamon, its libraries and a Python for them, in KAKUNA_HOME (weights come with the first match)
#   foulplay  Foul Play and its search engine, in KAKUNA_HOME
# Needs git, curl, uv, node 22 or newer and, for the first and last, cargo.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
home=${KAKUNA_HOME:?a folder for the rivals, outside the repository} gen3ai=${GEN3AI_DIR:?a folder for the engine}
mkdir -p "$home"
at() { # FOLDER REPOSITORY COMMIT
  [ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" = "$3" ] && return
  [ -e "$1/.git" ] && { echo "$1 is at another version than $3" >&2; exit 1; }
  git init -q "$1"
  git -C "$1" fetch -q --depth 1 "https://github.com/$2" "$3"
  git -C "$1" checkout -q FETCH_HEAD
}
for part; do
  case $part in
  engine)
    at "$gen3ai" JGoodlad/gen3ai "$(sed -n 's/^COMMIT = "\(.*\)"/\1/p' "$here/../engine.py")"
    (cd "$gen3ai/src/rust_env" && cargo build --release --locked -q --target-dir target)
    (cd "$gen3ai/src/rust_sim" && cargo build --release --locked -q --target-dir target --bin live_reader)
    showdown=$gen3ai/deps/pokemon-showdown
    at "$showdown" smogon/pokemon-showdown e0551883ff8c676937a39ae8f4d6c0caf9de1613
    [ -e "$showdown/dist/sim/index.js" ] ||
      (cd "$showdown" && npm install --ignore-scripts --no-audit --no-fund --silent && node build >/dev/null) ;;
  metamon)
    code=$home/metamon-code python=$home/metamon-env/bin/python
    mkdir -p "$code" "$home/cache" "$home/kakuna-run/a/b"
    at "$code/amago" UT-Austin-RPL/amago 0974781a9096ff43df1b708312256f96fc2ab127
    at "$code/metamon" UT-Austin-RPL/metamon 0a00a759c9a4382a2877088d828302ec294a05a5
    at "$code/poke-env" UT-Austin-RPL/poke-env e1268d270c3f2bd32c7ff5713e01062302020579
    [ -e "$home/metamon-env/ready" ] || {
      uv venv -q --python 3.11 "$home/metamon-env"
      [ "$(uname)" = Linux ] && from="--index https://download.pytorch.org/whl/cpu" || from=
      # shellcheck disable=SC2086
      uv pip install -q -p "$python" $from torch==2.9.1
      uv pip install -q -p "$python" -r "$here/metamon-requirements.txt"
      uv pip install -q -p "$python" --no-deps "$code/poke-env" -e "$code/amago" -e "$code/metamon"
      touch "$home/metamon-env/ready"
    } ;;
  foulplay)
    at "$home/foul-play" pmariglia/foul-play 8f541f80f91f960603673796559f796b10ccf0fb
    [ -e "$home/foulplay-env/ready" ] || {
      uv venv -q --python 3.12 "$home/foulplay-env"
      uv pip install -q -p "$home/foulplay-env/bin/python" requests==2.33.0 websockets==14.1 python-dateutil==2.8.0 \
        poke-engine==0.0.48 --config-settings "build-args=--features poke-engine/gen3 --no-default-features"
      touch "$home/foulplay-env/ready"
    } ;;
  *) echo "Unknown part: $part" >&2; exit 2 ;;
  esac
  echo "$part ready"
done
