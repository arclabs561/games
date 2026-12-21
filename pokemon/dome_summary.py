"""Exploratory paired differences, resampling entire opposing trios."""

import json
import random
import sys
from pathlib import Path


def summary(data):
    last = data["history"][-1]
    a, b = (data["test"][last[arm]] for arm in ("evo", "random"))
    n = len(data["held"])
    assert len(a) == len(b) == 2 * n
    delta = [x - y for x, y in zip(a, b, strict=True)]
    clusters = [x + y for x, y in zip(delta[:n], delta[n:], strict=True)]
    rng = random.Random(0)
    samples = sorted(sum(rng.choices(clusters, k=n)) / (2 * n) for _ in range(10000))
    return dict(
        wins={k: sum(v) for k, v in data["test"].items()},
        battles=len(a),
        difference=sum(delta) / (2 * n),
        interval=[samples[249], samples[9749]],
        resamples=10000,
        seed=0,
        clusters=n,
    )


if __name__ == "__main__":
    print(json.dumps(summary(json.loads(Path(sys.argv[1]).read_text())), indent=2))
