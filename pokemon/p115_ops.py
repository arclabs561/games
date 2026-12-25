"""Finite rule-list genetic programming; programs remain interpreter data."""

import json
from copy import deepcopy

WHEN = "always opening hurt healthy finish faster sand slower unstatused poisoned unboosted substitute screened".split()
ACTION = "reflect lightscreen setup agility toxic substitute protect accuracy recovery leechseed damage reliable power coverage knockout stab physical special".split()


def key(program):
    return json.dumps(program, separators=(",", ":"))


def validate(program):
    if (
        not isinstance(program, list)
        or len(program) > 3
        or any(
            not isinstance(r, list) or len(r) != 2 or r[0] not in WHEN or r[1] not in ACTION
            for r in program
        )
    ):
        raise ValueError("Expected at most three known condition/action pairs")
    return program


def fresh(rng):
    return [[rng.choice(WHEN), rng.choice(ACTION)] for _ in range(rng.randint(1, 3))]


def mutate(program, rng):
    child = deepcopy(program)
    op = rng.choice(("insert", "delete", "replace", "swap"))
    rule = [rng.choice(WHEN), rng.choice(ACTION)]
    if not child or op == "insert" and len(child) < 3:
        child.insert(rng.randrange(len(child) + 1), rule)
    elif op == "delete":
        child.pop(rng.randrange(len(child)))
    elif op == "swap" and len(child) > 1:
        a, b = rng.sample(range(len(child)), 2)
        child[a], child[b] = child[b], child[a]
    else:
        child[rng.randrange(len(child))] = rule
    return validate(child), op


def dual(child, a, b):
    actual = {tuple(r) for r in child}
    left, right = {tuple(r) for r in a}, {tuple(r) for r in b}
    return bool(actual & (left - right)) and bool(actual & (right - left))


def breed(a, b, rng):
    merged = deepcopy(a[: rng.randint(1, len(a))] + b[rng.randrange(len(b)) :])[:3]
    child, op = mutate(merged, rng)
    return child, dict(mutation=op, dual=dual(child, a, b))


def ranking(programs, scores):
    return sorted(
        range(len(programs)), key=lambda i: (-scores[i], len(programs[i]), key(programs[i]))
    )


def advance(programs, scores, rng):
    ordered = ranking(programs, scores)
    nonempty = [i for i in ordered if programs[i]]
    selected = [[], deepcopy(programs[nonempty[0]])]
    seen = {key(p) for p in selected}
    births = []
    for _ in range(6):
        for attempt in range(100):
            draw = rng.sample(nonempty, min(3, len(nonempty)))
            a = min(draw, key=ordered.index)
            other = [i for i in nonempty if i != a]
            draw2 = rng.sample(other, min(3, len(other)))
            b = min(draw2, key=ordered.index)
            child, trace = breed(programs[a], programs[b], rng)
            if trace["dual"] and key(child) not in seen:
                births.append(
                    dict(
                        parents=[a, b],
                        draws=[draw, draw2],
                        attempts=attempt + 1,
                        origin="mating",
                        **trace,
                    )
                )
                break
        else:
            for _retry in range(1000):
                child = fresh(rng)
                if key(child) not in seen:
                    break
            else:
                raise ValueError("Fresh rule budget exhausted")
            births.append(dict(parents=[], attempts=100, origin="immigrant", dual=False))
        selected.append(child)
        seen.add(key(child))
    return selected, births
