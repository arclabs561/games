"""Recover P18 ancestry without resimulating. Reject any divergence from the journal."""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from pokemon.overnight import atomic, dump
from pokemon.p18 import ARMS, race
from pokemon.p18_builds import Builds
from pokemon.p18_search import Search, names
from pokemon.scale_audit import verify


class Flow:
    def __init__(self):
        self.births = {}
        self.known = {}
        self.events = []
        self.origins = {}
        self.paired = Counter()
        self.operations = Counter()

    def proposal(self, child, op, parent, donor, edit):
        self.births[id(child)] = dict(
            op=op,
            parent=self.known[id(parent)] if parent else None,
            donor=self.known[id(donor)] if donor else None,
            edit=edit or None,
        )

    def record(self, search, gen, entries, order, scores, first, openings):
        groups = defaultdict(list)
        kept = {id(e) for e in search.retained}
        for i, entry in enumerate(entries):
            group, program = entry
            if gen == 1 or id(entry) in self.births:
                info = self.births.get(
                    id(entry), dict(op="founder", parent=None, donor=None, edit=None)
                )
                self.known[id(entry)] = len(self.events)
                self.events.append(
                    dict(
                        **info,
                        id=len(self.events),
                        gen=gen,
                        program=program,
                        team=names(entry),
                        retained=id(entry) in kept,
                        firstWins=sum(first[i]),
                        firstRank=order.index(i) + 1,
                        score=scores[i],
                    )
                )
                self.operations[info["op"]] += 1
                self.origins.setdefault(program, []).append(len(self.events) - 1)
            groups[tuple(map(search.box.key, group))].append(i)
        for indices in groups.values():
            for a, b in combinations(indices, 2):
                self.paired["pairs"] += 1
                self.paired["games"] += len(first[a])
                self.paired["openings"] += sum(
                    x != y for x, y in zip(openings[a], openings[b], strict=True)
                )
                self.paired["outcomes"] += sum(
                    x != y for x, y in zip(first[a], first[b], strict=True)
                )
        self.births.clear()
        return self.known[id(entries[order[0]])]

    def report(self, champion):
        lineage = []
        current = champion
        while current is not None:
            event = self.events[current]
            lineage.append(event)
            current = event["parent"]
        ids = self.origins[lineage[0]["program"]]
        return dict(
            lineage=lineage[::-1],
            firstAppearance=self.events[ids[0]],
            teamCount=len({self.events[i]["team"] for i in ids}),
            operations=dict(self.operations),
            matched={k: self.paired[k] for k in ("pairs", "games", "openings", "outcomes")},
        )


def replay(path, sim, out):
    results = json.loads((path / "results.json").read_bytes())
    report = []
    with (
        Builds(sim, 100) as box,
        gzip.open(path / "races.jsonl.gz", "rt") as stream,
        gzip.open(out / "births.jsonl.gz", "xt") as events,
    ):
        for s in range(1, 6):
            traces = {a: Flow() for a in ARMS}
            searches = {a: Search(box, s, a, observer=traces[a].proposal) for a in ARMS}
            founders = searches["random"].initial(s)
            champions = {}
            for gen in range(1, 9):
                for a, m in searches.items():
                    entries = founders if gen == 1 else m.next()
                    batches = [json.loads(next(stream)) for _ in range(4)]
                    panel = [e for b in batches for e in b["panel"]]
                    openings = {}

                    def play(
                        stage,
                        group,
                        cases,
                        batches=batches,
                        entries=entries,
                        openings=openings,
                        s=s,
                        a=a,
                        gen=gen,
                    ):
                        batch = batches[stage]
                        verify(
                            batch["label"] == [s, a, gen, stage] and batch["panel"] == cases,
                            "race labels",
                        )
                        verify(
                            json.loads(dump(group)) == batch["entries"],
                            f"proposal mismatch {s} {a} {gen}",
                        )
                        if stage == 0:
                            command = {
                                id(e): [v[1] for v in row]
                                for e, row in zip(group, batch["rows"], strict=True)
                            }
                            openings.update({i: command[id(e)] for i, e in enumerate(entries)})
                        return batch["rows"]

                    order, scores, first = race(
                        entries, panel, play, random.Random(f"P18-tie-{s}-{gen}")
                    )
                    m.update(entries, order, scores, first, panel[:8])
                    champion = traces[a].record(m, gen, entries, order, scores, first, openings)
                    assert m.best is not None
                    if m.best["generation"] == gen:
                        champions[a] = champion
            for a, m in searches.items():
                assert m.best is not None
                r = results["runs"][len(report)]
                verify(
                    all(json.loads(dump(v)) == r[k] for k, v in m.best.items()), "finalist mismatch"
                )
                record = traces[a].report(champions[a])
                print(dump(dict(seed=s, arm=a, events=traces[a].events)), file=events)
                report.append(dict(seed=s, arm=a, **record))
            print("verified seed", s, flush=True)
    atomic(out / "flow.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "sim", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    replay(args.folder, args.sim, args.out)
