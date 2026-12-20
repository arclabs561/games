"""Six shelves of capacity 24: keep nearest choices within the same shelf.

Run python -m maps.dividers to enumerate fixed-order cuts and pack intact groups.
"""

import json
from functools import cache
from itertools import accumulate
from pathlib import Path

from maps import colors

OUT = Path(__file__).parent / "results" / "dividers.json"


def splits(total: int, count: int, capacity: int):
    """Every positive shelf-size composition, in lexicographic order."""
    if count == 1:
        if 1 <= total <= capacity:
            yield (total,)
        return
    for size in range(max(1, total - capacity * (count - 1)), min(capacity, total - count + 1) + 1):
        for tail in splits(total - size, count - 1, capacity):
            yield (size, *tail)


def shelves(order: list[str], sizes: tuple[int, ...]) -> list[list[str]]:
    ends = list(accumulate(sizes))
    return [order[start:end] for start, end in zip([0, *ends[:-1]], ends, strict=True)]


def kept(sections: list[list[str]], nearest: dict[str, str]) -> int:
    """Each directed choice counts once when its two books share a section."""
    location = {name: i for i, section in enumerate(sections) for name in section}
    return sum(location[name] == location[other] for name, other in nearest.items())


def fixed_order(order: list[str], nearest: dict[str, str], count=6, capacity=24) -> dict:
    """Exact extremes over all capacity-feasible cuts without changing the order."""
    options = [
        (kept(shelves(order, sizes), nearest), sizes)
        for sizes in splits(len(order), count, capacity)
    ]
    if not options:
        raise ValueError("books do not fit")

    def witness(option):
        score, sizes = option
        return {
            "kept": score,
            "sizes": list(sizes),
            "breaks_after": list(accumulate(sizes))[:-1],
            "sections": shelves(order, sizes),
        }

    return {
        "feasible_splits": len(options),
        "minimum": witness(min(options, key=lambda item: item[0])),
        "maximum": witness(max(options, key=lambda item: item[0])),
    }


def pack_groups(groups: list[list[str]], targets: tuple[int, ...]) -> list[list[int]]:
    """Find an exact packing of indivisible groups, largest first; return group indices."""
    order = sorted(range(len(groups)), key=lambda i: (-len(groups[i]), i))
    if sum(map(len, groups)) != sum(targets):
        raise ValueError("target sizes must sum to the number of books")

    @cache
    def search(at: int, remaining: tuple[int, ...]):
        if at == len(order):
            return () if not any(remaining) else None
        size = len(groups[order[at]])
        tried = set()
        for slot, space in enumerate(remaining):
            if space < size or space in tried:
                continue
            tried.add(space)
            next_remaining = list(remaining)
            next_remaining[slot] -= size
            tail = search(at + 1, tuple(next_remaining))
            if tail is not None:
                return (slot, *tail)
        return None

    assignment = search(0, targets)
    if assignment is None:
        raise ValueError("no intact-group packing fits those sizes")
    packed = [[] for _ in targets]
    for group, slot in zip(order, assignment, strict=True):
        packed[slot].append(group)
    return packed


def two_choices(palette: dict[str, str], orders: dict, sections: list[list[str]]) -> dict:
    """Keep the two nearest matches on the same shelf. Count each direction once."""
    names = list(palette)
    d = colors.distances(colors.oklab(list(palette.values())))
    links = {name: set() for name in names}
    seconds = {}
    for i, name in enumerate(names):
        first, second, third = sorted(
            (j for j in range(len(names)) if i != j), key=d[i].__getitem__
        )[:3]
        if not d[i, first] < d[i, second] < d[i, third]:
            raise ValueError(f"ambiguous nearest two for {name}")
        seconds[name] = names[second]
        for j in (first, second):
            links[name].add(names[j])
            links[names[j]].add(name)
    components = []
    unseen = set(names)
    while unseen:
        group = set()
        pending = {min(unseen)}
        while pending:
            v = pending.pop()
            group.add(v)
            pending.update(links[v] - group)
        unseen -= group
        components.append(sorted(group))
    return {
        "components": sorted(components, key=len, reverse=True),
        "second": seconds,
        "second_kept": {
            label: kept(row["maximum"]["sections"], seconds) for label, row in orders.items()
        }
        | {"reordered": kept(sections, seconds)},
    }


def results() -> dict:
    source = json.loads((OUT.parent / "neighbors.json").read_text())
    nearest = source["nearest"]
    groups = [group["members"] for group in source["groups"]]
    targets = (23, 23, 23, 23, 23, 24)
    packed = pack_groups(groups, targets)
    sections = [[name for i in indices for name in groups[i]] for indices in packed]
    reference = source["orders"]["shortest"]
    palette = dict(zip(reference["order"], reference["palette"], strict=True))
    orders = {
        label: fixed_order(source["orders"][label]["order"], nearest)
        for label in ("shortest", "constrained", "1D SOM")
    }
    return {
        "books": len(nearest),
        "shelves": 6,
        "capacity": 24,
        "objective": "One point per directed nearest choice whose two books share a shelf; adjacency is not required.",
        "fixed_orders": orders,
        "two_choices": two_choices(palette, orders, sections),
        "reordered": {
            "kept": kept(sections, nearest),
            "upper_bound": len(nearest),
            "group_count": len(groups),
            "group_indices": packed,
            "sizes": list(targets),
            "breaks_after": list(accumulate(targets))[:-1],
            "sections": sections,
            "order": [name for section in sections for name in section],
            "palette": [palette[name] for section in sections for name in section],
        },
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(results(), indent=2) + "\n")
    print(OUT)
