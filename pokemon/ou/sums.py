"""What a hit would take and who is faster: the game's own arithmetic, worked out from a row.

The engine's rows give base stats, training, items and types, and leave the sums to the network.
`sums` does Gen 3's damage and speed sums on them, from either side's view, with Showdown's
rounding. `tests/test_pokemon_ou_player.py` compares it with Showdown's own numbers.

An opponent's training is hidden, so its Pokemon count as evenly trained: 85 effort points in each
stat, inborn values of 31 and a neutral nature. Its unrevealed ability is the commonest one. The
type of its Hidden Power is not shown either: the damage is averaged over the likeliest three.
Left out, and counted as no damage where they decide the power: weight, luck, damage taken earlier.
Left out altogether: critical hits, Substitute, Flash Fire's bonus, Endeavor and Beat Up.
"""

from functools import cache
from importlib import import_module
from typing import Any

torch: Any = import_module("torch")

MON, MOVES, MOVE = 122, 23, 11
CONTEXT, FIELD = 1464, 1584
ITEM, TYPES, ABILITY, STATUS, HP, SPREAD, SECRET, ACTIVE = 7, 10, 12, 16, 67, 71, 90, 121
REFLECT, LIGHT_SCREEN = 12, 14  # in the field: one number for our side, then one for theirs

NAMES = "normal fire water grass electric ice fighting poison ground flying psychic bug rock ghost dragon steel dark"
KIND: dict[str, int] = {name: 1 + k for k, name in enumerate(NAMES.split())}
# One line a defending type, one sign an attacking type in the order above: 0 none, - half, + double.
CHART = """
......+......0... .-+-.-..+..-+..-. .--++-.........-. .+---+.+-+.+.....
....-...+-.....-. .+...-+.....+..+. .........++--...- ...-..--+.+-.....
..++0+.-....-.... ...-++-.0..-+.... ......-...-+.+..+ .+.-..-.-+..+....
--++..+-+-.....+. 0.....0-...-.+..+ .----+........+.. -+.-.-+0+-------- ......+...0+.-..-
"""
# Items that add a tenth to attacks of one type, by the engine's item number.
BOOST = {
    251: "normal", 249: "fire", 243: "water", 239: "grass", 242: "electric", 246: "ice", 241: "fighting",
    245: "poison", 237: "ground", 244: "flying", 248: "psychic", 222: "bug", 238: "rock", 247: "ghost",
    250: "dragon", 233: "steel", 240: "dark",
}  # fmt: skip
CHOICE_BAND, THICK_CLUB, MAROWAK = 220, 258, 105
IMMUNE = {26: "ground", 10: "electric", 11: "water", 18: "fire"}  # Levitate and those that absorb
PURE_POWER, HUGE_POWER, GUTS, HUSTLE = 74, 37, 62, 55
MARVEL_SCALE, THICK_FAT, WONDER_GUARD = 63, 47, 25
PINCH = {65: "grass", 66: "fire", 67: "water", 68: "bug"}  # stronger below a third of its health
SWIFT_SWIM, CHLOROPHYLL, CLOUD_NINE, AIR_LOCK = 33, 34, 13, 76
FULL_POWER = (216, 218)  # Return and Frustration, as strong as they get
DESPERATE, FRESH = (175, 179), (284, 323)  # Flail, Reversal; Eruption, Water Spout
EXPLODE, TWICE, FACADE, SOLAR_BEAM = (120, 153), (24, 155), 263, 76
SURE = {69: 100, 101: 100, 82: 40, 49: 20}  # Seismic Toss, Night Shade, Dragon Rage, Sonic Boom
SUPER_FANG, HIDDEN_POWER = 162, 237
# How likely each type is for an opponent's Hidden Power stands at SECRET, in this order.
SECRETS = "bug dark dragon electric fighting fire flying ghost grass ground ice poison psychic rock steel water"
SPECIAL = "fire water grass electric ice psychic dragon dark"


def isin(x, values):
    out = x == values[0]
    for v in values[1:]:
        out = out | (x == v)
    return out


def table(pairs: dict[int, str], size: int):
    out = torch.zeros(size)
    for k, name in pairs.items():
        out[k] = KIND[name]
    return out


def chart():
    """How well attack type `a` does against type `d`, as powers of two, and whether it does nothing."""
    out = torch.zeros(20, 20)
    none = torch.zeros(20, 20, dtype=torch.bool)
    for d, line in enumerate(CHART.split()):
        for a, sign in enumerate(line):
            out[1 + d, 1 + a] = {"-": -1, "+": 1}.get(sign, 0)
            none[1 + d, 1 + a] = sign == "0"
    return out, none


@cache
def tables(device):
    """The tables that `hit` looks things up in, kept on the device that asks."""
    found = (*chart(), table(BOOST, 600), table(IMMUNE, 100), table(PINCH, 100))
    return [t.to(device) for t in found]


@cache
def secrets(device):
    """The type and the category (1 physical, 2 special) of each place at SECRET."""
    names = SECRETS.split()
    kinds = [[KIND[n], 1 + (n in SPECIAL.split())] for n in names]
    return torch.tensor(kinds, dtype=torch.float32, device=device).unbind(1)


def rounded(x, times: float):
    """Showdown's `modify`: whole numbers, with halves rounded down."""
    return torch.floor((x * int(times * 4096) + 2047) / 4096)


def staged(stat, stage):
    """A stat raised or lowered by some stages."""
    up, down = stage.clamp(min=0), (-stage).clamp(min=0)
    return torch.floor(torch.where(stage < 0, stat / ((2 + down) / 2), stat * (2 + up) / 2))


def stats(mon):
    """The six stats of every Pokemon in the rows: health, attack, defence, the special two, speed."""
    known = mon[..., SPREAD + 12 : SPREAD + 13] > 0
    ivs = torch.where(known, torch.round(mon[..., SPREAD : SPREAD + 6] * 31), 31)
    evs = torch.where(known, torch.round(mon[..., SPREAD + 6 : SPREAD + 12] * 252), 85)
    nature = torch.where(known, torch.round(mon[..., SPREAD + 13 : SPREAD + 18] * 10), 10)
    raw = 2 * torch.round(mon[..., 1:7] * 255) + ivs + torch.floor(evs / 4)
    return torch.cat([raw[..., :1] + 110, torch.floor((raw[..., 1:] + 5) * nature / 10)], -1)


def hit(a: dict, m: dict, d: dict, sky, screens):
    """The least and the most health a move takes, without a critical hit. All arguments broadcast.

    `sky` is the weather as (sun, rain), `screens` the defender's (Reflect, Light Screen).
    """
    powers, nothing, items, proof, pinch = tables(m["type"].device)
    kind, physical = m["type"], m["category"] == 1
    attack = torch.where(physical, a["atk"], a["spa"])
    defence = torch.where(physical, d["def"], d["spd"])
    pure = isin(a["ability"], (PURE_POWER, HUGE_POWER)) & physical
    attack = torch.where(pure, attack * 2, attack)
    hustle = (a["ability"] == HUSTLE) & physical
    attack = torch.where(hustle, rounded(attack, 1.5), attack)
    ill = a["status"] > 0
    guts = (a["ability"] == GUTS) & ill
    attack = torch.where(guts & physical, rounded(attack, 1.5), attack)
    attack = torch.where((a["item"] == CHOICE_BAND) & physical, rounded(attack, 1.5), attack)
    club = (a["item"] == THICK_CLUB) & isin(a["species"], (104, MAROWAK)) & physical
    attack = torch.where(club, attack * 2, attack)
    boosted = (items[a["item"].long()] == kind) & (kind > 0)
    attack = torch.where(boosted, rounded(attack, 1.1), attack)
    driven = (pinch[a["ability"].long()] == kind) & (kind > 0)
    driven = driven & (a["left"] <= torch.floor(a["hp"] / 3))
    warm = isin(kind, (KIND["fire"], KIND["ice"]))
    attack = torch.where((d["ability"] == THICK_FAT) & warm, rounded(attack, 0.5), attack)
    scale = (d["ability"] == MARVEL_SCALE) & (d["status"] > 0) & physical
    defence = torch.where(scale, rounded(defence, 1.5), defence)
    defence = torch.where(isin(m["id"], EXPLODE), torch.floor(defence / 2), defence).clamp(min=1)

    power, left = m["power"], a["share"]
    power = torch.where(isin(m["id"], FULL_POWER), 102, power)
    band = torch.floor(left * 48)
    weak = 20 + 20 * (band < 33) + 40 * (band < 17) + 20 * (band < 10) + 50 * (band < 5)
    power = torch.where(isin(m["id"], DESPERATE), weak + 50 * (band < 2), power)
    fresh = torch.floor(150 * left).clamp(min=1)
    power = torch.where(isin(m["id"], FRESH), fresh, power)
    power = torch.where((m["id"] == FACADE) & ill, power * 2, power)

    power = torch.where(driven, rounded(power, 1.5), power)

    out = torch.floor(torch.floor(42 * power * attack / defence) / 50)
    burnt = (a["status"] == 1) & physical & ~guts
    out = torch.where(burnt, rounded(out, 0.5), out)
    out = torch.where(torch.where(physical, screens[0], screens[1]) > 0, rounded(out, 0.5), out)
    fire, water = kind == KIND["fire"], kind == KIND["water"]
    out = torch.where((fire & sky[0]) | (water & sky[1]), rounded(out, 1.5), out)
    dim = (fire & sky[1]) | (water & sky[0]) | ((m["id"] == SOLAR_BEAM) & sky[1])
    out = torch.where(dim, rounded(out, 0.5), out)
    out = torch.where(physical, out.clamp(min=1), out) + 2
    own = ((a["first"] == kind) | (a["second"] == kind)) & (kind > 0)
    out = torch.where(own, rounded(out, 1.5), out)
    # A Pokemon of one type has 0 for the other, and nothing is strong or weak against 0.
    at, one, two = kind.long(), d["first"].long(), d["second"].long()
    effect = powers[one, at] + powers[two, at]
    out = torch.floor(out * torch.exp2(effect))
    twice = torch.where(isin(m["id"], TWICE), 2, 1)
    low = torch.floor(out * 85 / 100).clamp(min=1) * twice
    high = out.clamp(min=1) * twice

    for k, points in SURE.items():
        low, high = (torch.where(m["id"] == k, points, x) for x in (low, high))
    half = torch.floor(d["left"] / 2).clamp(min=1)
    low, high = (torch.where(m["id"] == SUPER_FANG, half, x) for x in (low, high))
    fails = nothing[one, at] | nothing[two, at]
    fails = fails | ((proof[d["ability"].long()] == kind) & (kind > 0))
    fails = fails | ((d["ability"] == WONDER_GUARD) & (effect <= 0))
    fixed = isin(m["id"], (*SURE, SUPER_FANG))
    fails = fails | (m["category"] == 0) | ((power <= 0) & ~fixed)
    return torch.where(fails, 0, low), torch.where(fails, 0, high)


def sums(x):
    """From whole or cut rows: what each move takes, what each Pokemon would lose, and its speed.

    `give` is [row, 12 Pokemon, 4 moves, 2], the least and the most a move would take from the
    opposing Pokemon in play, as a share of the health it has left. `take` is [row, 12, 2], the same
    for the strongest known move of the opposing Pokemon in play. `speed` is [row, 12].
    """
    n = len(x)
    x = x.float()
    mon = x[:, : 12 * MON].reshape(n, 2, 6, MON)
    field = x[:, FIELD : FIELD + 20]
    stage = x[:, CONTEXT:FIELD].reshape(n, 2, 60)[..., :14].reshape(n, 2, 7, 2)
    stage = torch.round(6 * (stage[..., 0] - stage[..., 1]))
    playing = mon[..., ACTIVE]
    body = stats(mon)
    changed = staged(body[..., 1:], stage[:, :, None, :5])
    body = torch.where(playing[..., None] > 0, torch.cat([body[..., :1], changed], -1), body)
    names = ("hp", "atk", "def", "spa", "spd", "spe")
    who = {name: body[..., k] for k, name in enumerate(names)}
    who |= dict(species=mon[..., 0], item=mon[..., ITEM] * (mon[..., ITEM + 2] == 0))
    who |= dict(first=mon[..., TYPES], second=mon[..., TYPES + 1], ability=mon[..., ABILITY])
    who["status"] = (mon[..., STATUS : STATUS + 7] * torch.arange(7, device=x.device)).sum(-1)
    who["share"] = mon[..., HP]
    # An opponent's health is shown in 48ths or so, and rows are kept in 16 bits, so this can be off.
    left = torch.round(who["hp"] * who["share"])
    who["left"] = torch.where(who["share"] > 0, left.clamp(min=1), 0)
    slots = mon[..., MOVES : MOVES + 4 * MOVE].reshape(n, 2, 6, 4, MOVE)
    moves = dict(id=slots[..., 0], power=torch.round(slots[..., 1] * 200))
    moves |= dict(type=slots[..., 4], category=slots[..., 5])

    one = {k: (v * playing).sum(2, keepdim=True) for k, v in who.items()}
    calm = isin(one["ability"], (CLOUD_NINE, AIR_LOCK)).any(1)  # [row, 1]
    sun, rain = ((field[:, k : k + 1] > 0) & ~calm for k in (1, 2))
    sky = [w[:, None, :, None] for w in (sun, rain)]
    # Screens as [row, side], and with the sides exchanged for the side that is hit.
    walls = [field[:, k : k + 2].flip(1)[:, :, None, None] for k in (REFLECT, LIGHT_SCREEN)]

    def wide(d, last: bool, turned: bool):
        """[row, side, Pokemon] with an axis for moves, and seen from the opposing side if `turned`."""
        return {k: (v.flip(1) if turned else v).unsqueeze(-1 if last else 2) for k, v in d.items()}

    there = (playing.sum(2, keepdim=True) > 0).flip(1)[..., None]
    enemy = wide(one, True, True)
    low, high = hit(wide(who, True, False), moves, enemy, sky, walls)
    give = torch.stack([low, high], -1) / enemy["left"].clamp(min=1)[..., None]
    give = give * (there & (enemy["left"] > 0))[..., None]

    used = {k: (v * playing[..., None]).sum(2)[..., None] for k, v in moves.items()}
    bench = {k: v.flip(1)[:, :, None] for k, v in who.items()}
    low, high = hit(wide(one, True, False), used, bench, sky, walls)  # [row, side, 4, 6]
    # An opponent's Hidden Power has no type in its row, and would count as a typeless physical move.
    chance = (mon[..., SECRET : SECRET + 16] * playing[..., None]).sum(2)
    chance, place = chance.topk(3)  # [row, side, 3]
    kind, category = (t[place][..., None] for t in secrets(x.device))
    guess = dict(id=torch.full_like(kind, HIDDEN_POWER), power=torch.full_like(kind, 70))
    guess |= dict(type=kind, category=category)
    share = (chance / chance.sum(-1, keepdim=True).clamp(min=1e-6))[..., None]
    untold = (used["id"] == HIDDEN_POWER) & (used["type"] == 0) & (chance[..., None, :1] > 0)
    mean = [
        (h * share).sum(2, keepdim=True)
        for h in hit(wide(one, True, False), guess, bench, sky, walls)
    ]
    low, high = (torch.where(untold, m, h) for m, h in zip(mean, (low, high), strict=True))
    take = torch.stack([low.amax(2), high.amax(2)], -1).flip(1)
    left = who["left"][..., None]
    take = take / left.clamp(min=1) * (left > 0)

    fast = who["spe"]
    fast = torch.where(who["status"] == 2, rounded(fast, 0.25), fast)
    swims = (who["ability"] == SWIFT_SWIM) & rain[:, None]
    grows = (who["ability"] == CHLOROPHYLL) & sun[:, None]
    fast = torch.where(swims | grows, fast * 2, fast)
    return give.reshape(n, 12, 4, 2), take.reshape(n, 12, 2), fast.reshape(n, 12)
