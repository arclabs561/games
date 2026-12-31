#!/usr/bin/env bash
# quickstart.sh FOLDER [MINUTES]   From a fresh copy of this repository to a network you trained yourself and its first matches.
#
# Needs git, curl, uv, node 22 or newer, npm, cargo and a C compiler. No account, key or file from us. Everything it fetches or makes goes
# to FOLDER, outside the repository. Run again, it goes on where it stopped: more MINUTES (2 by default) train the same network further.
# Two minutes on a processor teach it next to nothing. They show that every part works.
set -euo pipefail
mkdir -p "${1:?a folder outside the repository}"
folder=$(cd "$1" && pwd) minutes=${2:-2}
cd "$(dirname "$0")/../.."
export GEN3AI_DIR=$folder/gen3ai KAKUNA_HOME=$folder/rivals PYTHONPATH=.
command -v nvidia-smi >/dev/null || [ "$(uname)" = Darwin ] || export UV_INDEX=https://download.pytorch.org/whl/cpu
torchpy() { uv run -q --no-project --python 3.12 --with torch==2.9.1 --with numpy python "$@"; }

echo "1. The battle engine and Pokemon Showdown, a few minutes the first time"
bash pokemon/ou/rivals/setup.sh engine
echo "2. Teams that people published, collected by gen3ai: those legal in Gen 3 OU, one in eight set aside for testing"
[ -e "$folder/teams.json" ] || node pokemon/ou/teams.js "$GEN3AI_DIR/deps/pokemon-showdown" "$GEN3AI_DIR/data/teams" "$folder/teams.json"
echo "3. Training by self-play until it has had $minutes minutes"
torchpy -m pokemon.ou.train "$folder/first" "$folder/teams.json" "$minutes" battles=256 threads=4 save=1
echo "4. Matches in the engine against two of its rule-based players"
torchpy -m pokemon.ou.evaluate "$folder/teams.json" 50 "$folder/first/latest.pt" random heuristic2
echo "5. A match in Pokemon Showdown itself against a player written by hand"
torchpy -m pokemon.ou.rivals.play "$folder/teams.json" "$folder/first/latest.pt" 0 10 4 hand-even | grep -v '^{"against"'
echo "Your network is $folder/first/latest.pt. README.md says how to train a strong one, rivals/README.md how to meet the other players."
