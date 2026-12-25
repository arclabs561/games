"""Recount P101 decisions and costs from immutable input and match records."""

import hashlib
import json
import random
import subprocess
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from pokemon.archive_sources import verify_sources
from pokemon.emerald_eligibility import validate
from pokemon.emerald_probe import schedule
from pokemon.emerald_streak import Streak
from pokemon.evolution_trace import battle_key, lineup
from pokemon.frontier_setup import verified_inputs
from pokemon.overnight import HERE, ask, dump
from pokemon.p55 import digest
from pokemon.p69_analysis import identity, verify_team
from pokemon.p69_pool import Pool
from pokemon.p71_builds import friendship
from pokemon.p98 import restrict_routes
from pokemon.p98_ops import facts, move_weights
from pokemon.p98_report import stats
from pokemon.p101 import SCRIPTS
from pokemon.p101_ops import attacks
from pokemon.scale_audit import verify

ARMS = ("random", "standard", "refined")
RUNS, WIDTH, ROUNDS, SIZE = 8, 16, 4, 61


def hashed(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def outcomes(records, limit):
    """Validate every recorded boundary, including a victory beyond the turn cap."""
    verify(isinstance(records, list) and 0 < len(records) <= limit, "Incomplete match")
    wins = 0
    for i, r in enumerate(records):
        verify(set(r) == {"winner", "turns", "capped", "fallbacks"}, "Unexpected outcome fields")
        verify(r["winner"] in ("p1", "p2", "") and type(r["capped"]) is bool, "Invalid result")
        verify(type(r["turns"]) is int and 0 <= r["turns"] <= 1001, "Invalid turns")
        verify(r["turns"] <= 1000 or r["capped"], "Uncounted turn cap")
        verify(
            isinstance(r["fallbacks"], list)
            and len(r["fallbacks"]) == 2
            and all(type(n) is int and n >= 0 for n in r["fallbacks"]),
            "Invalid fallbacks",
        )
        failure = r["capped"] or r["winner"] != "p1"
        if failure:
            verify(i == len(records) - 1, "Played after failure")
        else:
            wins += 1
    verify(
        len(records) == limit or records[-1]["capped"] or records[-1]["winner"] != "p1",
        "Unfinished winning attempt",
    )
    return wins


class Ledger:
    """Associate each requested evaluation with its exact input and count it once."""

    def __init__(self, folder, code, previous=None):
        self.folder, self.code = Path(folder), code
        self.previous = previous
        self.jobs = {}
        self.requested = 0
        self.totals = Counter()

    def read(self, team, panel, player):
        verify(player in ("p70", "search") and len(panel) in (1, 70), "Invalid job kind")
        key = hashed([self.code, team, panel, player])
        self.requested += 1
        if key not in self.jobs:
            path = self.folder / (key + ".json")
            saved = json.loads(path.read_bytes())
            verify(
                saved["job"] == key and saved["sha256"] == hashed(saved["records"]), "Match digest"
            )
            records = saved["records"]
            outcomes(records, len(panel))
            if self.previous:
                old = self.previous
                prior_key = hashed([old.code, team, panel, player])
                if (old.folder / (prior_key + ".json")).exists():
                    verify(old.read(team, panel, player) == records, "Replayed outcomes changed")
            self.jobs[key] = records
            self.totals.update(
                games=len(records),
                caps=sum(r["capped"] for r in records),
                fallbacks=sum(sum(r["fallbacks"]) for r in records),
            )
        return self.jobs[key]

    def score(self, team, panels):
        return [outcomes(self.read(team, p, "p70"), len(p)) for p in panels]


def ranking(ids, scores, seed):
    verify(ids and len(ids) == len(set(ids)), "Duplicate candidate")
    lengths = {len(scores[str(i)]) for i in ids}
    verify(len(lengths) == 1 and next(iter(lengths)) > 0, "Unequal score counts")
    order = list(ids)
    random.Random(seed).shuffle(order)
    return sorted(order, key=lambda i: -sum(scores[str(i)]))


def nominees(rounds):
    chosen = list(dict.fromkeys(r["winner"] for r in rounds))
    for rank in range(WIDTH):
        for r in reversed(rounds):
            if len(chosen) == 4:
                return chosen
            i = r["ranked"][rank]
            if i not in chosen:
                chosen.append(i)
    verify(len(chosen) == 4, "Nomination count")
    return chosen


def replay_round(row, generation, panels, ledger):
    builds, recorded = row["candidates"], row["rounds"][generation]
    ids = (
        list(range(WIDTH))
        if generation == 0
        else [
            row["rounds"][generation - 1]["winner"],
            *range(WIDTH + 15 * (generation - 1), WIDTH + 15 * generation),
        ]
    )
    verify(recorded["ids"] == ids, "Population or retained winner")
    scores = {str(i): ledger.score(builds[i]["team"], panels[:2]) for i in ids}
    tag = f"P101-{row['run']}-round-{generation}"
    ordered = ranking(ids, scores, tag + "-initial")
    expected: dict = dict(ids=ids, scores=scores, ranked=ordered, stages=[])
    cumulative = {k: v.copy() for k, v in scores.items()}
    entrants = ordered[:4]
    settings = ((0, 1), (1, 2)) if row["arm"] == "refined" else ((0, 2),)
    for offset, count in settings:
        values = {
            str(i): ledger.score(builds[i]["team"], panels[2 + offset : 2 + offset + count])
            for i in entrants
        }
        for k, v in values.items():
            cumulative[k].extend(v)
        ranked = ranking(entrants, cumulative, f"{tag}-retest-{offset}")
        expected["stages"].append(
            dict(ids=entrants.copy(), scores=values, ranked=ranked, offset=offset, count=count)
        )
        entrants = ranked[:2]
    expected["winner"] = ranked[0]
    verify(recorded == expected, "Retest or round winner mismatch")


def check_edits(builds, details, root):
    """Trace edits to the inherited move or training block, before the edit."""
    moves, types = facts(str(root.resolve()))
    context = SimpleNamespace(
        p98_moves=moves,
        p98_types=types,
        stats=lambda team: [stats(m, details, m["evs"]) for m in team],
    )
    for b in builds[WIDTH:]:
        op = b["op"]
        if op not in ("ev_local", "move", "moveset"):
            verify(not b.get("repair"), "Unexpected repair")
            continue
        slot = b["slot"]
        child = b["team"][slot]
        source = b["inherited"][slot][3 if op == "ev_local" else 1]
        original = builds[b["parents"][source]]["team"][b["second_slots"][slot] if source else slot]
        verify(child["species"] == original["species"], "Edited a different species")
        repair = b.get("repair")
        if op == "ev_local":
            before = stats(child, details, original["evs"])
            now = b["stats"][slot]
            verify(before != now, "Stat-neutral local edit")
            if repair:
                target = repair["stat"]
                verify(
                    repair["kind"] == "ev_threshold"
                    and before[target] < now[target]
                    and all(now[k] == v for k, v in before.items() if k != target),
                    "Training repair changed another stat",
                )
            continue
        eligible = attacks(context, original)
        if not eligible or op == "move":
            verify(not repair and (not eligible or attacks(context, child)), "Lost last attack")
            continue
        weights = move_weights(context, child, eligible)
        anchor = eligible[weights.index(max(weights))]
        verify(
            anchor in child["moves"]
            and b["preserved_attack"] == anchor
            and (not repair or repair == dict(kind="preserve_attack", move=anchor)),
            "Missing inherited attack",
        )


def genomes(row, details, pool):
    builds = row["candidates"]
    verify(
        len(builds) == SIZE and len({identity(b["team"]) for b in builds}) == SIZE, "Setup budget"
    )
    verify(len(row["rounds"]) == ROUNDS, "Round budget")
    for b in builds:
        verify_team(b["team"], b["stats"])
        validate(b["team"])
        verify(b["program"] is None and pool.valid(b["team"]), "Player or teaching route")
        for m, values in zip(b["team"], b["stats"], strict=True):
            verify(
                m["happiness"] == friendship(m["moves"]) and min(m["ivs"].values()) < 31, "Specimen"
            )
            verify(values == stats(m, details, m["evs"]), "Computed stats")
    if row["arm"] == "refined":
        verify(len({battle_key(b) for b in builds}) == SIZE, "Repeated effective setup")
    for g in range(1, ROUNDS):
        ids = row["rounds"][g]["ids"]
        past = row["rounds"][g - 1]
        if row["arm"] == "refined":
            verify(max(Counter(lineup(builds[i]) for i in ids).values()) <= 3, "Lineup quota")
        seen_lineups = {lineup(b) for b in builds[: WIDTH + 15 * (g - 1)]}
        for slot, i in enumerate(ids[1:], 1):
            b = builds[i]
            if row["arm"] == "refined" and (slot <= 4 or b.get("fallback")):
                verify(
                    b.get("p101_origin") == ("immigrant" if slot <= 4 else "fallback"),
                    "Immigrant origin",
                )
                verify(lineup(b) not in seen_lineups, "Immigrant repeats a lineup")
            elif row["arm"] != "random":
                available = set(past["ids"])
                verify(len(b["parents"]) == len(b["draws"]) == 2, "Parent records")
                for parent, drawn in zip(b["parents"], b["draws"], strict=True):
                    verify(
                        len(drawn) == len(set(drawn)) == 3 and set(drawn) <= available,
                        "Parent draw",
                    )
                    verify(
                        parent in drawn
                        and sum(past["scores"][str(parent)])
                        == max(sum(past["scores"][str(j)]) for j in drawn),
                        "Parent score",
                    )
                    available.remove(parent)
            seen_lineups.add(lineup(b))


def audit(folder, root, interrupted=None):
    """Verify a complete P101 archive without replaying its battle simulations."""
    folder, root = Path(folder), Path(root)
    try:
        return _audit(folder, root, interrupted)
    except (KeyError, IndexError, TypeError, OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Incomplete or invalid P101 archive: {error}") from error


def _audit(folder, root, interrupted):
    def read(name):
        return json.loads((folder / name).read_bytes())

    raw, manifest, status = read("raw.json"), read("manifest.json"), read("status.json")
    verify(
        status["stage"] == "complete" and 0 <= status["seconds"] < 7200, "Incomplete or expired run"
    )
    verify(type(status["workers"]) is int and 1 <= status["workers"] <= 14, "Worker budget")
    verify(all(raw[k] == v for k, v in manifest.items()), "Manifest mismatch")
    verify(set(manifest["files"]) == set(SCRIPTS), "Missing source fingerprint")
    verify_sources(manifest["files"], manifest["revision"])
    _, sim, engine = verified_inputs(root.parent)
    verify(engine == manifest["engine"], "Engine mismatch")
    verify(
        digest(folder / "frozen.json") == raw["frozen"]
        and digest(folder / "schedules.json") == raw["schedules"],
        "Frozen inputs changed",
    )
    tower = Streak(root)

    def panel(label, n):
        return [schedule(tower, f"P101-{label}-{j}", 70, True) for j in range(n)]

    prior = [m for p in panel("prior", 4) for game in p for m in game["rival"]]
    prior_hash = hashlib.sha256(
        json.dumps(prior, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    verify(prior_hash == raw["prior_sha256"], "Public prior mismatch")
    schedules = dict(practice={}, nominate={}, spots={}, test={})
    for g in range(ROUNDS):
        schedules["practice"][str(g)] = {
            str(i): panel(f"{i}-round-{g}", 5) for i in range(1, RUNS + 1)
        }
    for i in range(1, RUNS + 1):
        schedules["nominate"][str(i)] = panel(f"{i}-nominate", 6)
        schedules["test"][str(i)] = panel(f"{i}-test", 2)
        schedules["spots"][str(i)] = []
        for j, p in enumerate(panel(f"{i}-look", 2)):
            pos = 15 + 7 * j + random.Random(f"P101-{i}-position-{j}").randrange(7)
            schedules["spots"][str(i)].append(dict(position=pos, spot=p[pos - 1]))
    verify(read("schedules.json") == schedules, "Seeded schedules changed")
    previous = None
    if interrupted is not None:
        old = Path(interrupted)
        before = json.loads((old / "manifest.json").read_bytes())
        verify(before["engine"] == engine and set(before["files"]) == set(SCRIPTS), "Old inputs")
        changes = {k for k, v in before["files"].items() if v != manifest["files"][k]}
        verify(changes == {"search_player.js"}, "Unexpected code changes")
        verify(digest(old / "frozen.json") == raw["frozen"], "Changed frozen teams")
        previous = Ledger(old / "matches", hashed([before["files"], engine, prior_hash]))
    ledger = Ledger(folder / "matches", hashed([manifest["files"], engine, prior_hash]), previous)
    frozen, shortlist = read("frozen.json"), read("shortlist.json")
    verify(len(frozen) == len(shortlist) == RUNS * len(ARMS), "Row count")
    details = json.loads((HERE / "results/width.json").read_bytes())["details"]
    pool = Pool(root, sorted(details))
    restrict_routes(pool)
    expected_tests = []
    unique_teams = {}
    for index, row in enumerate(frozen):
        run = index // 3 + 1
        verify(row["run"] == run and row["arm"] == ARMS[index % 3], "Run order")
        if index % 3:
            verify(
                row["candidates"][:WIDTH] == frozen[index - index % 3]["candidates"][:WIDTH],
                "Unpaired starts",
            )
        verify(
            len({lineup(b) for b in row["candidates"][:WIDTH]}) == WIDTH, "Founder lineup repeats"
        )
        genomes(row, details, pool)
        if row["arm"] == "refined":
            check_edits(row["candidates"], details, root)
        for b in row["candidates"]:
            unique_teams[dump(b["team"])] = b["team"]
        for g in range(ROUNDS):
            replay_round(row, g, schedules["practice"][str(g)][str(run)], ledger)
        builds = row["candidates"]
        ids = nominees(row["rounds"])
        scores = {
            str(i): ledger.score(builds[i]["team"], schedules["nominate"][str(run)]) for i in ids
        }
        top = ranking(ids, scores, f"P101-{run}-nominate-tie")[:2]
        selection = dict(ids=ids, scores=scores, top=top)
        verify(shortlist[index] == dict(row, selection=selection), "Shortlist changed")
        spots = schedules["spots"][str(run)]
        records = [
            [ledger.read(builds[i]["team"], [p["spot"]], "search")[0] for p in spots] for i in top
        ]
        wins = [sum(b["winner"] == "p1" and not b["capped"] for b in r) for r in records]
        chosen = int(wins[1] > wins[0])
        selection.update(
            battles=records,
            chosen=chosen,
            positions=[p["position"] for p in spots],
            winner=top[chosen],
        )
        verify(row["selection"] == selection, "Look-ahead selection changed")
        expected_tests.append(
            {
                player: [
                    ledger.read(builds[top[chosen]]["team"], p, player)
                    for p in schedules["test"][str(run)]
                ]
                for player in ("p70", "search")
            }
        )
    verify(raw["tests"] == expected_tests, "Final results mismatch")
    for g in range(ROUNDS):
        expected = [
            {
                k: v[: WIDTH + 15 * g]
                if k == "candidates"
                else v[: g + 1]
                if k == "rounds"
                else v[:g]
                if k == "proposals"
                else v
                for k, v in r.items()
                if k != "selection"
            }
            for r in frozen
        ]
        if not g:
            expected = [{k: v for k, v in r.items() if k != "proposals"} for r in expected]
        verify(read(f"round-{g + 1}.json") == expected, "Historical candidates changed")
    with subprocess.Popen(
        ["node", str(HERE / "p18_validate.js"), str(sim)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        try:
            teams = list(unique_teams.values())
            for offset in range(0, len(teams), 128):
                batch = teams[offset : offset + 128]
                validity = ask(proc, dict(teams=batch, level=50))
                verify(validity == [True] * len(batch), "Invalid simulator team")
        finally:
            assert proc.stdin
            proc.stdin.close()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=15)
    verify(raw["requested"] == ledger.requested == 4608, "Requested budget")
    verify(
        raw["jobs"] == sorted(ledger.jobs) and raw["unique"] == len(ledger.jobs),
        "Deduplication accounting",
    )
    verify(
        {p.stem for p in (folder / "matches").glob("*.json")} == set(ledger.jobs),
        "Unexpected cached jobs",
    )
    verify(ledger.totals["games"] <= 315936, "Battle budget")
    if previous:
        keys = {p.stem for p in previous.folder.glob("*.json")}
        verify(keys and keys == set(previous.jobs), "Incomplete replay comparison")
        print(f"Identical frozen teams and {len(keys):,} previously completed tasks")
    return dict(ledger.totals, requested=ledger.requested, unique=len(ledger.jobs))
