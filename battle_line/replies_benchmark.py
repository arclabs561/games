"""BL3. Evaluate delayed-claim decisions on paired advanced deals."""

import argparse
import json

from .tournament import ROOT, run

DESIGN = (("planner", "advanced", 29100, 64), ("tactical", "advanced", 29200, 32))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    result = run(parser.parse_args().commit, DESIGN, "ts/advanced.ts")
    (ROOT / "results" / "replies.json").write_text(json.dumps(result, indent=2) + "\n")
