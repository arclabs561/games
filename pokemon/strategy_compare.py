"""Compare interventions only against their own matched controls."""

from math import isclose, isfinite

from pokemon.p53_report import read
from pokemon.scale_audit import verify

FILES = tuple(f"p{i}.json" for i in range(111, 119))


def edit_outcomes(transfer, source):
    """Separate changing IVs, changing the score and having room to change it."""
    cases = {r["i"]: r["result"] for r in source["cases"]}
    flat = better = worse = net = different = 0
    for row in transfer["rows"]:
        raw = cases[row["case"]]
        verify(len(raw) == 256 and not set(raw) - set("01CD"), "Incomplete IV outcomes")
        flat += all(len({v == "1" for v in raw[k : k + 64]}) == 1 for k in (128, 192))
        verify(len(row["trials"]) == transfer["starts"], "Missing paired start")
        for trial in row["trials"]:
            a, b = trial["shared"], trial["local"]
            different += a["selected"] != b["selected"]
            for arm in (a, b):
                m = arm["selected"]
                verify(
                    0 <= m < 64 and arm["test"] == [int(raw[k + m] == "1") for k in (128, 192)],
                    "Wrong held-out IV score",
                )
            delta = sum(a["test"]) - sum(b["test"])
            better += delta > 0
            worse += delta < 0
            net += delta
    n = transfer["n"] * transfer["starts"]
    verify(
        different == transfer["primary"]["different"]
        and isclose(net / (2 * n), transfer["primary"]["mean"]),
        "Unpaired IV decisions",
    )
    return dict(flat=flat, better=better, worse=worse, net=net, starts=n, different=different)


def panel(root):
    local, continuous, gp, soft, policy, archive, ranking, transfer = [
        read(root / name) for name in FILES
    ]
    rows = []

    def add(study, unit, method, control, value, baseline, effect, n, detail):
        factor = 100 if unit == "points" else 1
        verify(isclose(value - baseline, effect["mean"], abs_tol=1e-10), "Mismatched baseline")
        lo, hi = effect["interval"]
        verify(n > 1 and isfinite(lo) and isfinite(hi) and lo <= hi, "Incomplete estimate")
        groups = (
            [x["difference"] for x in gp["rows"]]
            if study == 113
            else effect.get("groups", effect.get("runs"))
        )
        verify(
            len(groups) == n and isclose(sum(groups) / n, effect["mean"], abs_tol=1e-10),
            "Group mismatch",
        )
        omitted = [factor * (sum(groups) - x) / (n - 1) for x in groups]
        rows.append(
            dict(
                study=study,
                unit=unit,
                method=method,
                control=control,
                value=value * factor,
                baseline=baseline * factor,
                n=n,
                change=effect["mean"] * factor,
                interval=[lo * factor, hi * factor],
                ahead=sum(x > 0 for x in groups),
                behind=sum(x < 0 for x in groups),
                omitted=[min(omitted), max(omitted)],
                detail=detail,
            )
        )

    add(
        111,
        "wins",
        "Local refinement",
        "Ordinary offspring",
        local["arms"]["memetic"],
        local["arms"]["ordinary"],
        local["primary"],
        local["runs"],
        "In each generation we spent two slots trying a lead swap or a training adjustment near a parent. The other method spent those slots on ordinary offspring. A proposal had to beat its parent on the same two practice lists. Each finalist played eight fresh streaks.",
    )
    for key, label, effect, rule in (
        (
            "cma",
            "CMA-ES",
            continuous["primary"],
            "It can learn which training allocations should change together.",
        ),
        (
            "snes",
            "Separable NES",
            continuous["secondary"]["snes_minus_iid"],
            "It adjusts the spread of each training coordinate separately. This was a secondary comparison.",
        ),
    ):
        add(
            112,
            "wins",
            label,
            "Fixed Gaussian draws",
            continuous["arms"][key],
            continuous["arms"]["iid"],
            effect,
            continuous["runs"],
            "We varied one Pokémon’s training while keeping its two teammates and all other traits fixed. "
            + rule
            + " Each method drew six spreads per round for three rounds and chose from the last six. The fixed sampler could not name its best earlier draw. Each choice got four fresh streaks.",
        )
    p = gp["primary"]
    add(
        113,
        "points",
        "Gaussian process",
        "Random offspring choice",
        gp["summary"]["gp"]["mean"],
        gp["summary"]["uniform"]["mean"],
        p,
        gp["n"],
        "Each method tried 16 of the 64 hypothetical IV combinations per split. The model valued both predicted wins and uncertainty. We reused the full IV experiment, scoring against the same trainer with different battle luck.",
    )
    add(
        114,
        "wins",
        "Gumbel-Softmax",
        "Uniform edits",
        soft["arms"]["relaxed"]["mean"],
        soft["arms"]["uniform"]["mean"],
        soft["primary"],
        soft["groups"],
        "A model fitted to earlier practice scores estimated the value of legal changes to moves, items or species. We differentiated that estimate to favor promising choices. Showdown evaluated real teams. Both methods tested four options from the same 24, with five draws per group and two fresh streaks per winner. This compares the whole guided procedure with uniform draws.",
    )
    counts = policy["counts"]
    add(
        115,
        "points",
        "Evolved player rules",
        "Original player",
        policy["arms"]["evolved"],
        policy["arms"]["fixed"],
        policy["primary"],
        policy["runs"],
        f"On each of {policy['runs']} fixed teams we evolved up to three rules. The original player stayed eligible and won selection in {policy['runs'] - counts['nonempty_winners']} runs. Across {counts['test_battles_per_arm']} paired tests, {counts['actions']['first_shared_p1_difference']} battles had a different decision before the two battles diverged. This tests unfamiliar opponents on the same teams.",
    )
    q = archive["arms"]
    n = archive["samples"]["paired_runs"]
    add(
        116,
        "cells",
        "MAP-Elites",
        "Top four overall",
        q["map_elites"]["qd"],
        q["global"]["qd"],
        archive["primary"],
        n,
        f"We kept one team per combination of recovery and boosting moves, or the four best teams overall. Average coverage was {q['map_elites']['coverage']:.2f} versus {q['global']['coverage']:.2f} of four categories. For each category we scored the practice leader on two fresh streaks and counted an empty category as zero. Moves in a set do not guarantee a player uses them.",
    )
    add(
        116,
        "wins",
        "MAP-Elites finalist",
        "Top-four finalist",
        q["map_elites"]["best"],
        q["global"]["best"],
        archive["secondary"]["best"],
        n,
        "From each archive we chose the single team with the best practice score before opening the test lists. This secondary comparison asks what happens when you can bring only one team. The separate four-category score rewards having options.",
    )
    direct = ranking["arms"]["direct"]["mean"]
    uniform = ranking["arms"]["uniform"]["mean"]
    relaxed = ranking["arms"]["relaxed"]["mean"]
    add(
        117,
        "wins",
        "Gumbel-Softmax",
        "Direct model ranking",
        relaxed,
        direct,
        ranking["primary"],
        ranking["groups"],
        f"Using the same 24 options per group, we replayed the earlier proposals against new trainers and added the four highest model scores. The uniform method averaged {uniform:.2f} wins on these new lists. We chose this follow-up after seeing the earlier result. It tests the same edit pools, so it cannot establish transfer to unfamiliar teams.",
    )
    p = transfer["primary"]
    counts = edit_outcomes(transfer, read(root / "p106.json"))
    add(
        118,
        "points",
        "Thompson sampling with past teams",
        "Learning on this matchup alone",
        transfer["arms"]["shared"],
        transfer["arms"]["local"],
        p,
        transfer["n"],
        f"Each method tried eight sets of IVs for one Pokémon. A step changed one stat between 3 and 31. Both sampled how often raising each stat might help or hurt, then tried the edit with the largest sampled gain. One method started with evidence from {len(transfer['training'])} earlier matchups. Each matchup contributes one average over {transfer['starts']} starts. Only battle luck changed at test time.",
    )
    rows[-1]["decisions"] = counts
    return rows
