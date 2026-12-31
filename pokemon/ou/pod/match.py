"""One match between two saves in swapped pairs of battles.

python -m pokemon.ou.pod.match FIELD.json PAIRS NET.pt RIVAL.pt SEED

Both draw their moves. `one` is the 95% interval for a single question, `four` the 98.75% interval for a rule with four of them.
"""

import json
import sys
from pathlib import Path

from pokemon.ou.evaluate import play
from pokemon.ou.net import load, torch


def main() -> None:
    teams, seed = json.loads(Path(sys.argv[1]).read_text())["test"], int(sys.argv[5])
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nets = [load(x, device) for x in sys.argv[3:5]]
    p = play(*nets, teams, int(sys.argv[2]), device, seed=seed, threads=6, slots=1024)
    p = p.reshape(-1, 2).mean(1)
    m, e = 100 * p.mean(), 100 * p.std(ddof=1) / len(p) ** 0.5
    names = [x.split("/")[-2:] for x in sys.argv[3:5]]
    wide = {
        k: [round(m - z * e, 2), round(m + z * e, 2)] for k, z in (("one", 1.96), ("four", 2.498))
    }
    print(
        json.dumps(
            dict(net=names[0], rival=names[1], seed=seed, pairs=len(p), score=round(m, 2), **wide)
        )
    )


if __name__ == "__main__":
    main()
