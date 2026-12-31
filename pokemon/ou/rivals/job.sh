#!/usr/bin/env bash
# job.sh CODE TEAMS.json NET.pt|RIVAL BLOCKS PAIRS WORKERS RIVAL...   Everything from an empty Debian machine with Rust to the results on standard output.
# CODE is the folder that launch.py uploaded: tracked files of one commit and nothing else.
set -eo pipefail
export GEN3AI_DIR=/tmp/gen3ai KAKUNA_HOME=/tmp/rivals KAKUNA_THREADS=4 PYTHONUNBUFFERED=1
cp -R "$1" /tmp/code
chmod -R u+w /tmp/code
shift
cd /tmp/code
curl -fsSL https://nodejs.org/dist/v22.23.5/node-v22.23.5-linux-x64.tar.gz | tar -xz -C /usr/local --strip-components=1
apt-get -qq update && apt-get -qq install -y python3-pip libeigen3-dev >/dev/null 2>&1
pip install -q --break-system-packages --root-user-action=ignore uv
torch() { PYTHONPATH=. uv run -q --no-project --python 3.12 --index https://download.pytorch.org/whl/cpu --with torch==2.9.1 --with numpy python "$@"; }
parts=$(torch -c "import sys; from pokemon.ou.rivals import names, part; print(*sorted({'engine', *(part(x) for x in sys.argv[1:] if x in names())}))" "$2" "${@:6}")
# shellcheck disable=SC2086
bash pokemon/ou/rivals/setup.sh $parts
torch -m pokemon.ou.rivals.play "$@" || {
  tail -n 60 /tmp/hub-*/log /tmp/outside-*/log 2>/dev/null | cut -c1-400
  exit 1
}
