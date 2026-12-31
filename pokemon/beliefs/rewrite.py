"""A language model rewrites the belief programs, one a round, and battles decide what stays.

python -m pokemon.beliefs.rewrite DATA OUT_FOLDER ROUNDS MODEL RUN...

The runs are split in two halves. Each is forecast with a memory of the other, so a program is
rewarded for what holds from one run to the next. A change stays if the mean log loss falls by more than MARGIN. Starting
it again goes on after the last finished round. Everything asked, answered and scored is kept.
"""

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.beliefs.model import (
    HERE,
    Case,
    Fitter,
    World,
    chances,
    load,
    loss,
    pooled,
    program,
    programs,
)
from pokemon.beliefs.score import agreement, cases

# The same programs score up to about this much apart by the luck of the fit alone.
MARGIN = 0.0005


def answer(model: str, text: str) -> tuple[str, dict]:
    """One reply of a model without tools or settings, and what it used."""
    command = ["claude", "-p", "--model", model, "--tools", "", "--output-format", "json"]
    command += ["--strict-mcp-config", "--setting-sources", ""]
    command += ["--system-prompt", "You improve small probabilistic programs by careful experiments."]  # fmt: skip
    done = subprocess.run(command, input=text, capture_output=True, text=True, timeout=900, cwd="/")
    if done.returncode:
        raise RuntimeError((done.stderr or done.stdout)[-500:])
    reply = json.loads(done.stdout)
    used = {k: v for k, v in reply["usage"].items() if k.endswith("tokens")}
    return reply["result"], used | dict(list_price=reply["total_cost_usd"])


def plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def change(reply: str, now: dict[str, str], names: set[str]) -> tuple[dict[str, str], str]:
    """The programs after what a reply asks for, and its reason."""
    why = re.search(r"WHY:\s*(.+?)\n(?:FILE|REMOVE)", reply, re.S)
    reason = " ".join(why[1].split()) if why else ""
    if gone := re.search(r"^REMOVE:\s*`?(\w+)\.py", reply, re.M):
        if gone[1] not in now:
            raise ValueError(f"there is no {gone[1]}.py")
        return {k: v for k, v in now.items() if k != gone[1]}, reason
    file, code = re.search(r"^FILE:\s*`?(\w+)\.py", reply, re.M), re.search(r"```python\n(.*?)```", reply, re.S)  # fmt: skip
    if not file or not code:
        raise ValueError("the answer needs a FILE line and a python block")
    if file[1] == "harness":
        raise ValueError("that name is taken")
    program(code[1])
    # Its own idea of what is strong would come from people, and the battles are to tell. A program
    # can only reach a name of the game as a string, so words such as `return` do no harm.
    texts = {x.value for x in ast.walk(ast.parse(code[1])) if isinstance(x, ast.Constant) and isinstance(x.value, str)}  # fmt: skip
    if named := {n for n in names if plain(n) in map(plain, texts)}:
        raise ValueError(f"names of the game may not occur: {', '.join(sorted(named))}")
    return now | {file[1]: code[1]}, reason


class Bench:
    def __init__(self, data: Path, names: list[str]):
        facts = json.loads((data / "facts.json").read_text())
        everyone = sorted(p.stem for p in data.glob("*.json") if p.stem != "facts")
        self.world = World(load(data, everyone), facts)
        runs = load(data, names)
        halves = runs[: len(runs) // 2], runs[len(runs) // 2 :]
        self.past = [pooled(self.world, x) for x in halves]
        self.asked = [[(r, cases(self.world, r)) for r in x] for x in halves[::-1]]
        self.after = [c["after"] for c in runs[0]["cuts"]]

    def score(self, sources: dict[str, str]) -> dict:
        points, ranks, left = [], [], []
        for past, asked in zip(self.past, self.asked, strict=True):
            fitter = Fitter(sources, Fitter(sources).remember(past))
            for _, some in asked:
                said = [chances(c, fitter.run(c)) for c in some]
                points.append([loss(p, c.came) for p, c in zip(said, some, strict=True)])
                ranks.append([agreement(c, p) for p, c in zip(said, some, strict=True)])
                left += [(c, k, p) for k, (p, c) in enumerate(zip(said, some, strict=True))]
        by_point = lambda x: np.mean(x, 0).round(4).tolist()  # noqa: E731
        return dict(
            loss=float(np.mean(points)), points=by_point(points), ranks=by_point(ranks),
            runs=np.mean(points, 1).tolist(), off=self.off(left),
        )  # fmt: skip

    def off(self, left: list[tuple[Case, int, np.ndarray]]) -> str:
        """Where the forecasts of new teams are off, in words a model can use."""
        lines, had = [], {}
        for k, after in enumerate(self.after):
            some = [(p.mean(), c.came.mean()) for c, at, p in left if at == k]
            said, came = np.mean(some, 0)
            lines.append(
                f"after generation {after}: said {said:.3f}, came {came:.3f} of battles won"
            )
        for c, _, p in left:
            for i in np.unique(c.ask_who):
                own = c.ask_who == i
                miss = float((c.came[own] - p[own]).mean())
                for part in ("species", "move", "item", "ability", "nature", "pair"):
                    for x in set(np.ravel(getattr(c.t, part)[i]).tolist()):
                        had.setdefault((part, c.t.names[part][x]), []).append(miss)
                had.setdefault(("spread of team", ""), []).append(miss)
        wide = {k: (np.mean(v), np.mean(v) / (np.std(v) / len(v) ** 0.5 + 1e-9), len(v)) for k, v in had.items() if len(v) >= 25}  # fmt: skip
        order = sorted((k for k in wide if k[1]), key=lambda k: -abs(wide[k][1]))[:14]
        lines.append("new teams that have it won more (+) or fewer (-) of 100 battles than said, with the number of teams:")  # fmt: skip
        lines += [f"  {part} {name}: {100 * wide[part, name][0]:+.1f} ({wide[part, name][2]})" for part, name in order]  # fmt: skip
        teams = had["spread of team", ""]
        # Even a perfect forecast misses by the luck of 16 battles.
        luck = [float((p[c.ask_who == i] * (1 - p[c.ask_who == i])).sum() / (c.ask_who == i).sum() ** 2) for c, _, p in left for i in np.unique(c.ask_who)]  # fmt: skip
        lines.append(f"typical miss for one team: {100 * np.std(teams):.1f} of 100 battles; luck alone would give {100 * np.mean(luck) ** 0.5:.1f}")  # fmt: skip
        return "\n".join(lines)


def question(now: dict[str, str], best: dict, tried: list[dict]) -> str:
    parts = [(HERE / "ask.md").read_text(), "# Programs now"]
    parts += [f"## {k}.py\n```python\n{v}```" for k, v in now.items()]
    parts.append(f"# Scores now, on runs not used to learn the memory\nlog loss a battle, lower is better: {best['loss']:.4f}; after generations 8, 20, 40, 80: {best['points']}; rank agreement over new teams: {best['ranks']}")  # fmt: skip
    parts.append(f"# Where forecasts are off\n{best['off']}")
    if tried:
        parts.append("# Tried before\n" + "\n".join(f"- {t['what']}: {t['why']} -> {t['result']}" for t in tried))  # fmt: skip
    return "\n\n".join(parts)


def main(data: Path, out: Path, rounds: int, model: str, names: list[str]) -> None:
    bench = Bench(data, names)
    words = {x for k in ("species", "move", "item", "ability") for x in bench.world.names[k]}
    # Toxic and Protect are also the names of what they do, and those a program may ask for.
    words = {w for w in words if plain(w) and plain(w) not in map(plain, bench.world.effects)}
    state = out / "state.json"
    kept: dict[str, Any]
    if state.exists():
        kept = json.loads(state.read_text())
    else:
        first = programs()
        kept = dict(now=first, best=bench.score(first), tried=[], used=[])
        print("start", round(kept["best"]["loss"], 4), kept["best"]["points"], flush=True)
    for n in range(len(kept["tried"]), rounds):
        folder = out / f"round-{n + 1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        text = question(kept["now"], kept["best"], kept["tried"])
        (folder / "asked.md").write_text(text)
        what = why = "?"
        for _ in range(2):  # a program that does not run may be mended once
            reply, used = answer(model, text)
            kept["used"].append(used)
            with (folder / "answered.md").open("a") as f:
                f.write(reply + "\n\n---\n\n")
            try:
                then, why = change(reply, kept["now"], words)
                what = next((f"{k}.py" for k in then if then[k] != kept["now"].get(k)), "removed " + "".join(kept["now"].keys() - then.keys()))  # fmt: skip
                got = bench.score(then)
                if not np.isfinite(got["loss"]):
                    raise ValueError("the forecast is not a number")
            except Exception as error:  # noqa: BLE001  whatever a written program does wrong
                problem = f"{type(error).__name__}: {error}"[:600]
                text += f"\n\n# Your last answer did not run\n{reply}\n\n{problem}\nMend it."
                got = None
                continue
            break
        if got is None:
            result = f"did not run ({problem[:160]})"
        else:
            better = got["loss"] < kept["best"]["loss"] - MARGIN
            result = f"{1000 * (got['loss'] - kept['best']['loss']):+.1f} thousandths, points {got['points']}, {'kept' if better else 'dropped'}"  # fmt: skip
            (folder / "score.json").write_text(json.dumps(got, indent=1))
            for k, v in then.items():
                (folder / f"{k}.py.txt").write_text(v)
            if better:
                kept |= dict(now=then, best=got)
        kept["tried"].append(dict(what=what, why=why, result=result))
        state.write_text(json.dumps(kept, indent=1))
        print(n + 1, what, "|", result, "|", why[:200], flush=True)
    final = out / "programs"
    shutil.rmtree(final, ignore_errors=True)
    final.mkdir(parents=True)
    for k, v in kept["now"].items():
        (final / f"{k}.py").write_text(v)
    spent = sum(u["list_price"] for u in kept["used"])
    print("end", round(kept["best"]["loss"], 4), f"list price of the answers ${spent:.2f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5:])
