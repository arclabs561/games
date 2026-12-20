#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["z3-solver>=5.4"]
# ///
"""Check selected book claims: uv run --locked tools/prove_book.py.

Trusted premises are the checked-in Boggle cubes, Gen 6 type chart, and nuts in
drive_ya_nuts/twenty.json.
Z3 checks independent encodings of the rules.
Every SAT witness is replayed with ordinary Python and exact rational arithmetic.
UNSAT relies on Z3. The checks cover only the named claims.
"""

import json
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import z3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boggle.board import CLASSIC_CUBES, CUBES  # ty: ignore[import-not-found]  # noqa: E402
from pokemon.pokemon_types import gen6  # ty: ignore[import-not-found]  # noqa: E402


def require(condition, message):
    """Keep checks enabled under python -O too."""
    if not condition:
        raise RuntimeError(message)


def solver():
    result = z3.Solver()
    result.set(timeout=30_000)
    return result


def expect(s, expected, name):
    result = s.check()
    require(result == expected, f"{name}: expected {expected}, got {result}")
    print(f"{name}: {result}")


def boggle():
    """A word's distinct cubes can occupy the start of a fixed neighboring snake."""
    word = "cupcake"
    snake = (0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12)
    for label, cubes, expected in (("New", CUBES, z3.unsat), ("classic", CLASSIC_CUBES, z3.sat)):
        require(len(cubes) == 16 and all(len(c) == 6 for c in cubes), "cube dimensions")
        s = solver()
        choice = [z3.Int(f"cube_{i}") for i in range(len(word))]
        s.add(z3.Distinct(choice))
        for variable, letter in zip(choice, word, strict=True):
            s.add(z3.Or([variable == i for i, cube in enumerate(cubes) if letter in cube]))
        expect(s, expected, f"Boggle {label} CUPCAKE")
        if expected == z3.sat:
            model = s.model()
            used = [model.eval(v).as_long() for v in choice]
            require(len(set(used)) == len(word), "reused cube")
            order = used + [i for i in range(16) if i not in used]
            board = [""] * 16
            for j, slot in enumerate(snake):
                board[slot] = word[j] if j < len(word) else cubes[order[j]][0]
                require(board[slot] in cubes[order[j]], "unavailable cube face")
            require(sorted(order) == list(range(16)), "not a physical cube permutation")
            for a, b in zip(snake, snake[1:], strict=False):
                require(max(abs(a // 4 - b // 4), abs(a % 4 - b % 4)) == 1, "nonadjacent path")
            print(
                "  witness rows:", " / ".join(" ".join(board[i : i + 4]) for i in range(0, 16, 4))
            )


def pokemon():
    """Super-effective means multiplier > 1; omit moves, abilities and species."""
    types = tuple(sorted(gen6))
    require(len(types) == 18, "expected Gen 6's 18 types")
    for row in gen6.values():
        require(set(row) <= set(types), "unknown defender")
        require(set(row.values()) <= {0, 0.5, 1, 2}, "unexpected multiplier")
    attacks = {a: z3.Bool(a) for a in types}
    s = solver()
    for defender in types:
        s.add(z3.Or([attacks[a] for a in types if gen6[a].get(defender, 1) > 1]))
    s.push()
    s.add(z3.PbLe([(v, 1) for v in attacks.values()], 6))
    expect(s, z3.unsat, "Pokemon single types: at most six attacks")
    s.pop()
    s.add(z3.PbEq([(v, 1) for v in attacks.values()], 7))
    covers = []
    while True:
        result = s.check()
        if result == z3.unsat:
            break
        require(result == z3.sat, f"cover enumeration: {result}")
        model = s.model()
        cover = tuple(a for a in types if z3.is_true(model.eval(attacks[a])))
        require(len(cover) == 7, "incorrect cover size")
        require(
            all(any(Fraction(gen6[a].get(d, 1)) > 1 for a in cover) for d in types), "invalid cover"
        )
        covers.append(cover)
        require(len(covers) <= 10, "more than ten covers")
        s.add(z3.Or([v != model.eval(v) for v in attacks.values()]))
    require(len(covers) == 10, "expected ten covers")
    require(
        set.intersection(*(set(c) for c in covers)) == {"fighting", "ground"},
        "forced types changed",
    )
    printed = tuple("dark electric fighting flying ground ice poison".split())
    require(printed in covers, "printed seven-type witness missing")
    require(
        all(
            Fraction(gen6[a].get("water", 1)) * Fraction(gen6[a].get("ground", 1)) <= 1
            for a in printed
        ),
        "Water/Ground counterexample changed",
    )
    print("Pokemon: exactly ten seven-type covers; intersection Fighting/Ground")
    print("Pokemon: printed cover verified; Water/Ground is not covered")


def dual_types(include_single=False):
    """All 153 unordered distinct pairs, regardless of whether a species has them."""
    types = tuple(sorted(gen6))
    defenders: list[tuple[str, ...]] = list(combinations(types, 2))
    require(len(defenders) == 153, "dual typing domain changed")
    if include_single:
        defenders += [(t,) for t in types]
    attacks = {a: z3.Bool(a) for a in types}
    s = solver()
    weaknesses = {
        pair: tuple(
            a
            for a in types
            if Fraction(gen6[a].get(pair[0], 1))
            * (Fraction(gen6[a].get(pair[1], 1)) if len(pair) == 2 else 1)
            > 1
        )
        for pair in defenders
    }
    require(all(weaknesses.values()), "a dual typing has no weakness")
    for options in weaknesses.values():
        s.add(z3.Or([attacks[a] for a in options]))
    bound = 10 if include_single else 9
    s.push()
    s.add(z3.PbLe([(v, 1) for v in attacks.values()], bound - 1))
    expect(s, z3.unsat, f"Pokemon all {len(defenders)} typings: at most {bound - 1} attacks")
    s.pop()
    s.add(z3.PbEq([(v, 1) for v in attacks.values()], bound))
    expect(s, z3.sat, f"Pokemon all {len(defenders)} typings: {bound} attacks")
    model = s.model()
    cover = tuple(a for a in types if z3.is_true(model.eval(attacks[a])))
    require(len(cover) == bound, "dual bound witness")
    for defender in defenders:
        best = Fraction(0)
        for attacker in cover:
            damage = Fraction(1)
            for kind in defender:
                damage *= Fraction(gen6[attacker].get(kind, 1))
            best = max(best, damage)
        require(best > 1, f"dual replay failed against {defender}")
    print("  witness:", ", ".join(cover))
    # The paper gives a particular witness, which may differ from the model's.
    example = json.loads(
        (Path(__file__).resolve().parents[1] / "pokemon/dual-cover.json").read_text()
    )
    printed = [attack.lower() for attack in example["attacks"]]
    require(len(set(printed)) == 9 and set(printed) <= set(types), "wrong witness attacks")
    if include_single:
        printed.append("fighting")
    require(len(printed) == bound, "wrong printed cover size")
    require(
        all(set(printed).intersection(options) for options in weaknesses.values()),
        "printed dual cover",
    )
    if not include_single:
        # Independently verify the disjoint-list argument given to readers.
        lists = []
        for a, b in example["witnesses"]:
            pair = tuple(sorted((a.lower(), b.lower())))
            require(pair in weaknesses, "unknown witness typing")
            lists.append(set(weaknesses[pair]))
        require(
            len(lists) == 9 and all(a.isdisjoint(b) for a, b in combinations(lists, 2)),
            "overlapping witness weaknesses",
        )
        require(
            {t for t in types if all(gen6[a].get(t, 1) <= 1 for a in printed)} == {"normal"},
            "missed single typing",
        )


def drive_ya_nuts():
    """Explicit six-direction geometry; pieces may each be reflected independently."""
    path = Path(__file__).resolve().parents[1] / "drive_ya_nuts/twenty.json"
    nuts = json.loads(path.read_text())["nuts"]
    require(len(nuts) == 7 and all(sorted(n) == list(range(1, 7)) for n in nuts), "nut domain")
    require(len({tuple(n) for n in nuts}) == 7, "expected seven distinct nut records")
    require(nuts[0] == list(range(1, 7)), "A is not 123456")
    s = solver()
    pieces = [z3.Int(f"piece_{i}") for i in range(7)]
    sides = [[z3.Int(f"side_{i}_{d}") for d in range(6)] for i in range(7)]
    s.add(z3.Distinct(pieces))
    for i in range(7):
        s.add(
            z3.Or(
                [
                    z3.And(
                        pieces[i] == p,
                        *[sides[i][d] == nut[(sign * d + rotation) % 6] for d in range(6)],
                    )
                    for p, nut in enumerate(nuts)
                    for sign in (-1, 1)
                    for rotation in range(6)
                ]
            )
        )
    for i in range(6):
        s.add(sides[0][i] == sides[i + 1][(i + 3) % 6])
        s.add(sides[i + 1][(i + 2) % 6] == sides[(i + 1) % 6 + 1][(i + 5) % 6])
    s.push()
    s.add(pieces[0] == 0)
    expect(s, z3.unsat, "Drive Ya Nuts: center A, all pieces reversible")
    s.pop()
    expect(s, z3.sat, "Drive Ya Nuts: free center, all pieces reversible")
    model = s.model()
    placement = [model.eval(p).as_long() for p in pieces]
    values = [[model.eval(v).as_long() for v in row] for row in sides]
    require(sorted(placement) == list(range(7)), "physical pieces must be used once")
    for p, row in zip(placement, values, strict=True):
        require(
            any(
                row == [nuts[p][(sign * d + r) % 6] for d in range(6)]
                for sign in (-1, 1)
                for r in range(6)
            ),
            "illegal orientation",
        )
    for i in range(6):
        require(values[0][i] == values[i + 1][(i + 3) % 6], "center mismatch")
        require(values[i + 1][(i + 2) % 6] == values[(i + 1) % 6 + 1][(i + 5) % 6], "rim mismatch")
    print("  witness center and rim:", " ".join("ABCDEFG"[p] for p in placement))


def cannonballs():
    """Check the step and descent for positive solutions, with no cutoff on pile size."""
    x, n = z3.Int("side"), z3.Int("multiple")
    u, v = 41 * x - 420 * n, 41 * n - 4 * x
    a, b = 41 * x + 420 * n, 4 * x + 41 * n

    def form(p, q):
        return p * p - 105 * q * q

    s = solver()
    s.add(
        z3.Or(
            form(a, b) != form(x, n),
            form(u, v) != form(x, n),
            41 * u + 420 * v != x,
            4 * u + 41 * v != n,
        )
    )
    expect(s, z3.unsat, "Cannonballs: inverse steps preserving the quadratic form")

    s = solver()
    s.add(x > 0, n > 0, form(x, n) == -20)
    s.add(z3.Or(x != 20, n != 2))
    s.add(z3.Or(u <= 0, v <= 0, v >= n))
    expect(s, z3.unsat, "Cannonballs: every noninitial solution descends")


def main():
    boggle()
    pokemon()
    dual_types()
    dual_types(include_single=True)
    drive_ya_nuts()
    cannonballs()
    print("All selected claims passed.")


if __name__ == "__main__":
    main()
