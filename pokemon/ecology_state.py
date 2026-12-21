"""JSON snapshots of an evolutionary population and its random stream."""

import random
from collections import deque

from pokemon.mating import Ecology, Traits


def _encode(value):
    if isinstance(value, Traits):
        return {"kind": "traits", "value": [value.preference, value.rate]}
    if isinstance(value, tuple):
        return {"kind": "tuple", "value": [_encode(v) for v in value]}
    if isinstance(value, dict):
        return {"kind": "dict", "value": [[_encode(k), _encode(v)] for k, v in value.items()]}
    if isinstance(value, list):
        return [_encode(v) for v in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError(f"Unsupported checkpoint value {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if set(value) != {"kind", "value"}:
        raise ValueError("Invalid state record")
    kind, data = value["kind"], value["value"]
    if kind == "traits":
        return Traits(*data)
    if kind == "tuple":
        return tuple(_decode(v) for v in data)
    if kind == "dict":
        pairs = [(_decode(k), _decode(v)) for k, v in data]
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate checkpoint key")
        return result
    raise ValueError("Unknown checkpoint type")


def snapshot(eco: Ecology, parents: list, history: deque) -> dict:
    """Capture all decision state. Derived memoization is rebuilt on restore."""
    fields = {name: getattr(eco, name) for name in ("traits", "age", "profile", "rewards")}
    if hasattr(eco, "births"):
        fields["births"] = eco.births
    return {
        "version": 1,
        "rng": _encode(eco.rng.getstate()),
        "parents": _encode(parents),
        "fields": _encode(fields),
        "archive": _encode(list(eco.archive)),
        "archive_maxlen": eco.archive.maxlen,
        "history": _encode(list(history)),
        "history_maxlen": history.maxlen,
    }


def restore(box, record: dict) -> tuple[Ecology, list, deque]:
    """Restore using the same specimen box and algorithm version as the snapshot."""
    expected = {
        "version",
        "rng",
        "parents",
        "fields",
        "archive",
        "archive_maxlen",
        "history",
        "history_maxlen",
    }
    if set(record) != expected or record["version"] != 1:
        raise ValueError("Unsupported checkpoint version or fields")
    parents = _decode(record["parents"])
    rng = random.Random()
    eco = Ecology(box, [], rng)
    rng.setstate(_decode(record["rng"]))
    fields = _decode(record["fields"])
    if set(fields) not in (
        {"traits", "age", "profile", "rewards"},
        {"traits", "age", "profile", "rewards", "births"},
    ):
        raise ValueError("Incomplete evolutionary state")
    for name, value in fields.items():
        setattr(eco, name, value)
    eco.archive = deque(_decode(record["archive"]), maxlen=record["archive_maxlen"])
    history = deque(_decode(record["history"]), maxlen=record["history_maxlen"])
    if not set(parents) <= eco.traits.keys() or not set(parents) <= eco.age.keys():
        raise ValueError("Missing parent traits or ages")
    return eco, parents, history
