"""Teach the network Gen 3 OU by playing itself: PPO with win or loss as the only reward.

PYTHONPATH=. nice -n 19 TORCH_PYTHON -m pokemon.ou.train RUN TEAMS.json MINUTES [setting=value ...]

Both seats of every battle are the current network, but for a share `past` in which an older save, or
one of the networks `foe`, has one of them. Each choice of the current network is learned from once.
Running the command again continues from RUN/latest.pt until MINUTES of training in all.
"""

import copy
import json
import sys
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pokemon.ou.engine import ACTIONS, Engine
from pokemon.ou.net import SIZE, Coach, Net, cut_into, load, torch

SETTINGS: dict[str, Any] = dict(
    battles=1024,
    threads=8,
    pools=1,  # groups the battles are split into; with 2, one plays while the network answers the other
    steps=64,  # engine steps in a round; a round holds about 1.6 choices per battle and step
    minibatch=2048,
    lr=3e-4,
    lam=0.8,  # how far back a result counts; 0.8 beat 0.95 in one run here and in gen3ai
    clip=0.2,
    value=0.5,
    entropy=0.01,
    grad=0.5,
    anchor=0.0,  # how strongly to stay near a given network's choices; rehearse.py uses it
    magnet=0.0,  # how strongly to stay near the averaged weights' choices (EMAgnet, arXiv 2606.23995)
    coach=0,  # width of a second network that sees both sides and judges choices in training; 0 for none
    each=0,  # 1 lets that network rate every action there was instead of the position (VRPO)
    tries=0.0,  # share of choices given to a legal move that the network plays less than RARE
    keep=1.0,  # share of a round's choices to learn from, those whose result surprised most
    past=0.0,  # share of battles in which one seat is played by an older save of this run
    age=20.0,  # and how many minutes of training ago that save was made, at least
    foe="",  # saved networks to have that seat instead, A.pt,B.pt, one each round. With past=1 the run only learns to beat them
    average=0.999,  # decay of the averaged weights, which are the ones to play with
    save=10.0,  # minutes between saved versions
    width=128,
    heads=4,
    layers=4,
    sums=0,  # 1 tells the network what each move would take and who is faster
    seed=1,
)
RARE = 0.01  # a move played less often than this counts as dismissed
FLOOR = 1e-5  # and below this, a bad result no longer pushes it down
PAD = 256  # the GPU recompiles for every new batch size, so batches come in multiples of this


def half(device):
    """16-bit arithmetic on an NVIDIA card. It did not help on Apple's."""
    return torch.autocast("cuda", torch.bfloat16, enabled=str(device).startswith("cuda"))


def gains(need, values, done, results, after, lam: float, tried=None, took=None) -> np.ndarray:
    """GAE for both seats, undiscounted, with the result as the only reward.

    `need`, `values` are [step, seat]; `done`, `results` are [step, seat] and say which battles
    ended right after that step. `after` is the value of each seat's next choice, once the round
    is over, or NaN for a seat that has none yet. `tried` marks experiments: what one of them wins
    or loses is not credited to the choices before it. `took` is the value after the action that was
    chosen, from a coach that rates each one. Without it that is the value before the choice.
    """
    out = np.zeros_like(values)
    took = values if took is None else took
    later_value, later_gain = after.copy(), np.zeros_like(after)
    for t in range(len(need) - 1, -1, -1):
        later_value = np.where(done[t], results[t], later_value)
        later_gain = np.where(done[t], 0, later_gain)
        now = need[t]
        # Without a next value there is nothing to compare with, so the choice counts as neutral.
        delta = np.where(np.isnan(later_value), 0, later_value - took[t])
        gain = delta + lam * later_gain
        out[t] = np.where(now, took[t] - values[t] + gain, 0)
        later_value = np.where(now, values[t], later_value)
        later_gain = np.where(
            now, gain if tried is None else np.where(tried[t], 0, gain), later_gain
        )
    return out


def padded(rows: np.ndarray, size: int) -> np.ndarray:
    if len(rows) == size:
        return rows
    return np.concatenate([rows, np.zeros((size - len(rows), *rows.shape[1:]), rows.dtype)])


@torch.inference_mode()
def answer(
    net, x, mask: np.ndarray, device, greedy: bool = False, noise=None, tries=0.0, whole=False
):
    """Actions, their log-probabilities and the chance of winning, for any number of rows.

    `x` is an array, or a tensor that is on the device already.

    `noise` gives the uniform numbers to draw with, one per action, in place of torch's own.
    In a share `tries` of the rows, a legal action under RARE is drawn evenly if there is one. Its
    log-probability is still the network's own, so that `learn` takes it at full weight: corrected
    for how it was drawn, it would count for almost nothing and stay dismissed. With `whole`, the
    chances of all actions come last.
    """
    n, size = len(x), len(x) if device == "cpu" else -(-len(x) // PAD) * PAD
    mask = padded(mask, size)
    mask[n:, 0] = 1  # padding rows need something legal
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).to(device)
    if size > n:
        x = torch.nn.functional.pad(x, (0, 0, 0, size - n))
    with half(device):
        logp, value = net(x.float(), torch.from_numpy(mask).to(device))
    if greedy:
        act = logp.argmax(1, keepdim=True)
    else:
        if noise is None:
            luck = torch.rand_like(logp)
        else:
            luck = torch.from_numpy(padded(noise.astype(np.float32), size)).to(device)
        gumbel = -torch.log(-torch.log(luck.clamp(1e-20, 1 - 1e-7)))
        act = (logp + gumbel).masked_fill(logp < -1e8, -1e9).argmax(1, keepdim=True)
        if tries:
            rare = (logp > -1e8) & (logp < np.log(RARE))
            other = torch.rand_like(logp).masked_fill(~rare, -1).argmax(1, keepdim=True)
            now = (torch.rand_like(logp[:, :1]) < tries) & rare.any(1, keepdim=True)
            act = torch.where(now, other, act)
    chosen = logp.gather(1, act)[:, 0]
    out = torch.stack([act[:, 0].float(), chosen, torch.sigmoid(value.float())]).cpu().numpy()
    told = out[0, :n].astype(np.int32), out[1, :n], out[2, :n]
    return (*told, logp[:n].float().exp().cpu().numpy()) if whole else told


def elders(run: Path, minutes: float, age: float) -> list[Path]:
    """The saves to play against: `age` minutes old or more, from the later half of the run so far.

    Anything earlier is beaten nearly always and teaches little.
    """
    made = {int(p.stem[4:]): p for p in run.glob("net-*.pt")}
    return [made[m] for m in sorted(made) if minutes / 2 <= m <= minutes - age]


class Actor:
    """Plays a group of battles. In a `share` of them, `old`, if there is one, has one of the seats:
    the second in every other battle and the first in the rest. Its choices are not learned from."""

    def __init__(
        self,
        engine: Engine,
        net,
        teams: int,
        s: dict,
        device,
        seed: int,
        coach=None,
        old=None,
        share: float = 1.0,
    ):
        self.engine, self.net, self.teams, self.s, self.coach = engine, net, teams, s, coach
        battle, seat = np.divmod(np.arange(2 * engine.n), 2)
        self.old, self.mine = old, (battle % 2 == seat) | (battle >= round(share * engine.n))
        self.device, self.rng = device, np.random.default_rng(seed)
        self.clock = dict(engine=0.0, network=0.0)
        self.stage(np.arange(engine.n))
        engine.reset()
        self.stage(np.arange(engine.n))
        self.length = np.zeros(engine.n)
        # Rows go to the graphics card once, from memory that it can read by itself, and stay there
        # until they have been learned from. Copying them about took longer than the network.
        fixed = str(device).startswith("cuda")
        self.cut = torch.empty((2 * engine.n, SIZE), dtype=torch.float16, pin_memory=fixed)
        # The engine leaves Python free while it plays, so the network can answer another group.
        self.hand = ThreadPoolExecutor(1)

    def stage(self, i: np.ndarray) -> None:
        first = self.rng.integers(self.teams, size=len(i))
        second = (first + self.rng.integers(1, self.teams, size=len(i))) % self.teams
        seeds = self.rng.integers(65536, size=(len(i), 4))
        self.engine.stage(i, np.stack([first, second], 1), seeds)

    def rows(self, seats: np.ndarray):
        """What some seats see now, as the network reads it, on the device."""
        cut_into(self.cut, torch.from_numpy(self.engine.obs.reshape(2 * self.engine.n, -1)))
        return self.cut.to(self.device)[torch.from_numpy(seats).to(self.device)]

    def look(self):
        """The rows of every seat that must choose now."""
        need = self.engine.need.reshape(-1) == 1
        return need, self.rows(np.flatnonzero(need)), self.engine.mask.reshape(-1, ACTIONS)[need]

    def ask(self, need, x, mask):
        each = bool(self.coach and self.coach.each)
        if self.old is None:
            return answer(self.net, x, mask.copy(), self.device, tries=self.s["tries"], whole=each)
        mine = self.mine[need]
        out = [np.zeros(len(x), t) for t in (np.int32, np.float32, np.float32)]
        for net, some, tries in ((self.net, mine, self.s["tries"]), (self.old, ~mine, 0.0)):
            if some.any():
                told = answer(net, x[some], mask[some], self.device, tries=tries)
                for to, part in zip(out, told, strict=True):
                    to[some] = part
        return out

    def collect(self) -> tuple[dict, dict]:
        return collect([self])

    def play(self) -> Iterator[tuple[dict, dict] | None]:
        """One round. Stops while the engine plays each step, and gives the round's lists at the end."""
        seats, steps = 2 * self.engine.n, self.s["steps"]
        need = np.zeros((steps, seats), bool)
        values = np.zeros((steps, seats), np.float32)
        tried = np.zeros_like(need) if self.s["tries"] else None
        done, results = np.zeros_like(need), np.zeros_like(values)
        rows, masks, acts, logps, chances = [], [], [], [], []
        # The number of the last row of each seat, counted over `more` and then `rows`. A side that is
        # waiting keeps the row of its last choice, which may be from before this round.
        more, others, latest, count = [], [], np.arange(seats), seats
        if self.coach:
            more.append(self.rows(np.arange(seats)))
        seen = dict(games=0, draws=0.0, first=0.0, steps=0.0, met=0, beat=0.0)
        for t in range(steps):
            t0 = time.perf_counter()
            need[t], x, mask = self.look()
            if self.coach:
                latest[need[t]] = np.arange(count, count + len(x))
                count += len(x)
                others.append(latest[np.flatnonzero(need[t]) ^ 1])
            act, logp, value, *chance = self.ask(need[t], x, mask)
            chances += chance
            values[t, need[t]] = value
            if tried is not None:
                tried[t, need[t]] = logp < np.log(RARE)
            actions = np.full(seats, -1, np.int32)
            actions[need[t]] = act
            rows.append(x), masks.append(mask), acts.append(act), logps.append(logp)
            self.clock["network"] += time.perf_counter() - t0
            playing = self.hand.submit(self.engine.step, actions.reshape(-1, 2))
            yield None
            t1 = time.perf_counter()
            over, result = playing.result()
            self.length += 1
            done[t] = np.repeat(over, 2)
            results[t] = np.stack([result, 1 - result], 1).reshape(-1)
            i = np.flatnonzero(over)
            if len(i):
                self.stage(i)
                seen["games"] += len(i)
                seen["draws"] += (result[i] == 0.5).sum()
                seen["first"] += result[i].sum()
                seen["steps"] += self.length[i].sum()
                self.length[i] = 0
                if self.old is not None:
                    i = i[~self.mine.reshape(-1, 2)[i].all(1)]
                    seen["met"] += len(i)
                    seen["beat"] += np.where(i % 2 == 0, result[i], 1 - result[i]).sum()
            self.clock["engine"] += time.perf_counter() - t1
        after = np.full(seats, np.nan, np.float32)
        waiting, x, mask = self.look()
        took = None
        if self.coach:
            latest[waiting] = np.arange(count, count + len(x))
            others.append(latest[np.flatnonzero(waiting) ^ 1])
            win = judge(self.coach, torch.cat([*more, *rows, x]), seats, others, self.device)
            if self.coach.each:
                took, picked = np.zeros_like(values), np.concatenate(acts)
                took[need] = win[np.arange(len(picked)), picked]
                win = (win * np.concatenate([*chances, self.ask(waiting, x, mask)[3]])).sum(1)
            values[need], after[waiting] = win[: -len(x)], win[-len(x) :]
        else:
            after[waiting] = self.ask(waiting, x, mask)[2]
        gain = gains(need, values, done, results, after, self.s["lam"], tried, took)
        data = dict(x=rows, mask=masks, act=acts, logp=logps)
        if self.coach:
            data |= dict(more=more, other=others[:-1])
        data |= dict(value=[values[need]], gain=[gain[need]], seat=[np.nonzero(need)[1]])
        if self.old is not None:
            whole = [self.mine[np.nonzero(need)[1]]]
            each = [self.mine[n] for n in need]
            for k, v in data.items():
                data[k] = [
                    part[m] for part, m in zip(v, whole if len(v) == 1 else each, strict=True)
                ]
        yield data, seen


@torch.inference_mode()
def judge(coach, pool, skip: int, others: list[np.ndarray], device) -> np.ndarray:
    """The coach's chance of winning for each row after the first `skip`, given the other side's row.

    One that rates each action gives a chance for each of them.
    """
    own, other = torch.arange(skip, len(pool)), torch.from_numpy(np.concatenate(others))
    with half(device):
        out = [
            coach(pool[i.to(device)].float(), pool[j.to(device)].float())
            for i, j in zip(own.split(8192), other.split(8192), strict=True)
        ]
    return torch.sigmoid(torch.cat(out)).cpu().numpy()


def joined(parts: list):
    return torch.cat(parts) if isinstance(parts[0], torch.Tensor) else np.concatenate(parts)


def collect(actors: Sequence[Actor]) -> tuple[dict, dict]:
    """A round from every group of battles, asked in turn so that one plays while another is answered."""
    turns, ends = [a.play() for a in actors], []
    while len(ends) < len(actors):
        ends += [end for turn in turns if (end := next(turn)) is not None]
    data = {k: joined([part for d, _ in ends for part in d[k]]) for k in ends[0][0]}
    data["act"] = data["act"].astype(np.int64)
    if "other" in data:
        # From numbers within a group's `more` and `x` to numbers within all of `x` and then all of `more`.
        at, choices, spare = 0, 0, 0
        for d, _ in ends:
            k, own = len(d["more"][0]), sum(map(len, d["x"]))
            i = data["other"][at : at + own]
            i[:] = np.where(i < k, len(data["x"]) + spare + i, choices + i - k)
            at, choices, spare = at + own, choices + own, spare + k
    return data, {k: sum(seen[k] for _, seen in ends) for k in ends[0][1]}


def learn(net, average, optimizer, data: dict, s: dict, device, anchor=None, coach=None) -> dict:
    """One pass of PPO over a round. `coach` is a network that sees both sides, and its optimizer."""
    size = s["minibatch"]
    spread = float(data["gain"].std()) + 1e-8
    middle = float(data["gain"].mean())
    order = np.random.permutation(len(data["act"]))
    if s["keep"] < 1:
        # Most choices of a decided battle change nothing (Generals.io, arXiv 2606.23348, section V-E).
        surprise = np.abs(data["gain"] - middle)[order]
        order = order[surprise >= np.quantile(surprise, 1 - s["keep"])]
    batches = order[: len(order) // size * size].reshape(-1, size)
    seen = []
    # The rows are there already. A round of them is about 2 GB, and picking some there is fast.
    there = {
        k: v if isinstance(v, torch.Tensor) else torch.from_numpy(v).to(device)
        for k, v in data.items()
        if k != "seat"
    }
    pool = torch.cat([there["x"], there.pop("more")]) if coach else there["x"]
    for i in torch.from_numpy(batches).to(device):
        b = {k: v[i] for k, v in there.items()}
        with half(device):
            logp, odds = net(b["x"].float(), b["mask"])
        step = logp.gather(1, b["act"][:, None])[:, 0] - b["logp"]
        g = (b["gain"] - middle) / spread
        ratio = step.exp()
        policy = -torch.min(ratio * g, ratio.clamp(1 - s["clip"], 1 + s["clip"]) * g)
        if s["tries"]:
            # An experiment moves only its own action against the plain average of the legal ones, as in
            # Neural Replicator Dynamics (arXiv 1906.00190). Through the softmax, each failed one would
            # praise the usual choice, and a good dismissed move would never get past it.
            legal = b["mask"] > 0
            mean = logp.masked_fill(~legal, 0).sum(1) / legal.sum(1)
            own = logp.gather(1, b["act"][:, None])[:, 0]
            alone = -g * (own - mean) * ((g > 0) | (own.detach() > np.log(FLOOR)))
            policy = torch.where(b["logp"] < np.log(RARE), alone, policy)
        policy = policy.mean()
        target = (b["gain"] + b["value"]).clamp(0, 1)
        wrong = torch.nn.functional.binary_cross_entropy_with_logits(odds.float(), target)
        entropy = -(logp.exp() * logp.clamp(min=-50)).sum(1).mean()
        loss = policy + s["value"] * wrong - s["entropy"] * entropy
        if anchor is not None:
            with torch.no_grad(), half(device):
                was = anchor(b["x"].float(), b["mask"])[0]
            apart = logp.clamp(min=-50) - was.clamp(min=-50)
            loss = loss + s["anchor"] * (logp.exp() * apart).sum(1).mean()
        if s["magnet"]:
            with torch.no_grad(), half(device):
                was = average(b["x"].float(), b["mask"])[0]
            apart = was.clamp(min=-50) - logp.clamp(min=-50)
            loss = loss + s["magnet"] * (was.exp() * apart).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), s["grad"])
        optimizer.step()
        if coach:
            with half(device):
                odds = coach[0](b["x"].float(), pool[b["other"]].float())
            if coach[0].each:
                odds = odds.gather(1, b["act"][:, None])[:, 0]
            missed = torch.nn.functional.binary_cross_entropy_with_logits(odds, target)
            coach[1].zero_grad(set_to_none=True)
            missed.backward()
            torch.nn.utils.clip_grad_norm_(coach[0].parameters(), s["grad"])
            coach[1].step()
        with torch.no_grad():
            for a, p in zip(average.parameters(), net.parameters(), strict=True):
                a.lerp_(p, 1 - s["average"])
            parts = [policy, wrong, entropy, (ratio - 1 - step).mean(), norm]
            parts.append(((ratio - 1).abs() > s["clip"]).float().mean())
            if coach:
                parts.append(missed)
            seen.append(torch.stack([p.detach().float() for p in parts]))
    names = ("policy", "value", "entropy", "kl", "grad", "clipped", *(("coach",) if coach else ()))
    out = dict(zip(names, torch.stack(seen).mean(0).tolist(), strict=True))
    target = data["gain"] + data["value"]
    out["explained"] = float(1 - data["gain"].var() / target.var())
    return out


def main(run: Path, teams_file: Path, minutes: float, given: list[str]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    kept = run / "settings.json"
    s = SETTINGS | (json.loads(kept.read_text()) if kept.exists() else {})
    for pair in given:
        key, value = pair.split("=")
        s[key] = type(SETTINGS[key])(value)
    kept.write_text(json.dumps(s, indent=1) + "\n")
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    at = run / "latest.pt"
    saved = torch.load(at, weights_only=True, map_location=device) if at.exists() else None
    done = saved["done"] if saved else dict(rounds=0, games=0, choices=0, minutes=0.0)
    torch.manual_seed(s["seed"])
    net = Net(s["width"], s["heads"], s["layers"], s["sums"]).to(device)
    average = Net(s["width"], s["heads"], s["layers"], s["sums"]).to(device).requires_grad_(False)
    average.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=s["lr"], eps=1e-5)
    coach = None
    if s["coach"]:
        judging = Coach(s["coach"], s["heads"], s["layers"], s["sums"], s["each"]).to(device)
        coach = judging, torch.optim.Adam(judging.parameters(), lr=s["lr"], eps=1e-5)
        if saved:  # a run cannot take up a coach halfway
            for part, state in zip(coach, saved["coach"], strict=True):
                part.load_state_dict(state)
            for group in coach[1].param_groups:
                group["lr"] = s["lr"]
    if saved:
        net.load_state_dict(saved["net"])
        average.load_state_dict(saved["average"])
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = s["lr"]  # the saved state holds the old one
    seed = s["seed"] + 1000 * done["rounds"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    teams = json.loads(teams_file.read_text())["train"]
    if s["past"] and s["coach"]:
        sys.exit("a coach needs both sides' rows, so it does not work with past")
    if s["battles"] % s["pools"]:
        sys.exit(f"{s['battles']} battles do not split into {s['pools']} equal groups")
    if s["foe"] and not s["past"]:
        sys.exit("past has to say in what share of battles it meets a foe")
    foes = [load(f, device) for f in s["foe"].split(",") if f]
    engines = [Engine(s["battles"] // s["pools"], s["threads"], teams) for _ in range(s["pools"])]
    # `seed` rises by 1000 a round, so the groups' own seeds stay apart.
    actors = [
        Actor(e, net, len(teams), s, device, seed + k, coach and coach[0], share=s["past"])
        for k, e in enumerate(engines)
    ]
    print(
        f"{sum(p.numel() for p in net.parameters()):,} weights on {device}, {len(teams)} teams, {SIZE} inputs",
        flush=True,
    )

    def save() -> None:
        state = dict(average=average.state_dict(), settings=s, done=done)
        torch.save(state, run / f"net-{round(done['minutes']):05}.pt")
        full = state | dict(net=net.state_dict(), optimizer=optimizer.state_dict())
        if coach:
            full["coach"] = [part.state_dict() for part in coach]
        torch.save(full, run / "latest.tmp")
        (run / "latest.tmp").replace(at)

    if not saved:
        save()
    last, next_save = time.perf_counter(), done["minutes"] + s["save"]
    while done["minutes"] < minutes:
        before = [dict(a.clock) for a in actors]
        for a in actors if foes else ():
            a.old = foes[a.rng.integers(len(foes))]
        if s["past"] and not foes and (saves := elders(run, done["minutes"], s["age"])):
            for a in actors:
                a.old = a.old or copy.deepcopy(average)
                pick = saves[a.rng.integers(len(saves))]
                kept = torch.load(pick, weights_only=True, map_location=device)
                a.old.load_state_dict(kept["average"])
        data, seen = collect(actors)
        t0 = time.perf_counter()
        losses = learn(net, average, optimizer, data, s, device, coach=coach)
        now = time.perf_counter()
        games = max(seen["games"], 1)
        done["rounds"] += 1
        done["games"] += seen["games"]
        done["choices"] += len(data["act"])
        done["minutes"] += (now - last) / 60
        row = done | dict(
            seconds=now - last,
            engine_s=sum(
                a.clock["engine"] - b["engine"] for a, b in zip(actors, before, strict=True)
            ),
            network_s=sum(
                a.clock["network"] - b["network"] for a, b in zip(actors, before, strict=True)
            ),
            learn_s=now - t0,
            draws=seen["draws"] / games,
            first=seen["first"] / games,
            steps=seen["steps"] / games,
        )
        if seen["met"]:
            # How often it wins against older saves or a foe.
            row["beat"] = seen["beat"] / seen["met"]
        row |= losses
        last = now
        if not all(np.isfinite(list(losses.values()))):
            sys.exit(f"stopped: a loss is not finite: {losses}")
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps({k: round(float(v), 5) for k, v in row.items()}) + "\n")
        if done["minutes"] >= next_save or done["minutes"] >= minutes:
            save()
            next_save += s["save"]
    for e in engines:
        e.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4:])
