"""Describe finalist similarities on aligned, held-out encounters."""

from itertools import combinations


def analyze(rows):
    """Compare paired traces without choosing players or claiming equivalence.

    All rows must use the same ordered encounter panel. Opening commands are
    decoded against each team's lead, so identical slot numbers alone do not
    imply identical behavior. Clusters require exact observed profiles.
    """
    if not rows:
        return dict(samples=0, members=[], pairs=[], clusters=[], alternatives=[])
    count = len(rows[0]["outcomes"])
    if not count:
        raise ValueError("Empty encounter panel")
    identities = [(r["seed"], r["arm"]) for r in rows]
    if len(set(identities)) != len(rows):
        raise ValueError("Duplicate finalist")
    profiles = []
    members = []
    for i, row in enumerate(rows):
        if any(len(row[k]) != count for k in ("outcomes", "base_outcomes", "openings")):
            raise ValueError("Unaligned encounter panel")
        if any(v not in (0, 1) for k in ("outcomes", "base_outcomes") for v in row[k]):
            raise ValueError("Outcomes must be binary")
        if len(row["team"]) != 3:
            raise ValueError("Expected three team members")
        actions = []
        for command in row["openings"]:
            if not isinstance(command, str):
                raise ValueError("Expected opening command")
            parts = command.split()
            if len(parts) == 2 and parts[0] in ("move", "switch") and parts[1].isdigit():
                slot = int(parts[1]) - 1
                choices = (
                    row["team"][0]["moves"]
                    if parts[0] == "move"
                    else [m["species"] for m in row["team"]]
                )
                if not 0 <= slot < len(choices):
                    raise ValueError("Opening slot outside roster")
                actions.append((parts[0], choices[slot]))
            else:
                raise ValueError("Unsupported opening command")
        profiles.append((tuple(row["outcomes"]), tuple(row["base_outcomes"]), tuple(actions)))
        members.append(
            dict(
                id=i,
                seed=row["seed"],
                arm=row["arm"],
                species=[m["species"] for m in row["team"]],
                wins=sum(row["outcomes"]),
                base_wins=sum(row["base_outcomes"]),
            )
        )
    pairs = []
    for a, b in combinations(range(len(rows)), 2):
        p, q = profiles[a], profiles[b]
        distances = [
            sum(x != y for x, y in zip(u, v, strict=True)) for u, v in zip(p, q, strict=True)
        ]
        pairs.append(
            dict(
                a=a,
                b=b,
                outcome_disagreements=distances[0],
                base_disagreements=distances[1],
                opening_disagreements=distances[2],
                both_win=sum(x and y for x, y in zip(p[0], q[0], strict=True)),
                a_only=sum(x and not y for x, y in zip(p[0], q[0], strict=True)),
                b_only=sum(y and not x for x, y in zip(p[0], q[0], strict=True)),
            )
        )
    groups = {}
    for i, profile in enumerate(profiles):
        groups.setdefault(profile, []).append(i)
    alternatives = []
    for i in range(len(rows)):
        eligible = [p for p in pairs if i in (p["a"], p["b"])]
        if eligible:
            best = min(
                eligible,
                key=lambda p: (
                    p["base_disagreements"],
                    p["outcome_disagreements"],
                    p["opening_disagreements"],
                    p["a"],
                    p["b"],
                ),
            )
            alternatives.append(
                dict(
                    id=i,
                    nearest=best["b"] if best["a"] == i else best["a"],
                    base_disagreements=best["base_disagreements"],
                    outcome_disagreements=best["outcome_disagreements"],
                    opening_disagreements=best["opening_disagreements"],
                )
            )
    return dict(
        samples=count,
        members=members,
        pairs=pairs,
        clusters=list(groups.values()),
        alternatives=alternatives,
        method="Counts on the same ordered encounters. Nearest ranks by fixed-player outcome disagreements, then selected-player disagreements, then decoded opening disagreements.",
        limitation="Descriptive held-out analysis only. Exact profile clusters establish agreement on this panel only. They do not prove equivalent builds, roles or strategies. No test result enters search or player selection.",
    )
