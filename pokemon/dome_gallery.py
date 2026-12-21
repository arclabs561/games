"""Render the exploratory Dome experiment as a self-contained HTML gallery."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path


def escape(value: object) -> str:
    return html.escape(str(value))


def render(data: dict) -> str:
    """Render recorded candidates, sets and evaluations without external assets."""
    candidates = data["candidates"]
    lookup = {row["id"]: row for row in candidates}
    tests = data.get("test", {})

    def score(key: str) -> str:
        row = lookup[key]
        return f"{row['wins']}/48"

    def held_out(key: str) -> str:
        values = tests.get(key)
        return f"{sum(values):g}/{len(values)}" if values is not None else "Unevaluated"

    rows = "".join(
        f"<tr><td>{escape(row['generation'])}</td>"
        f'<td><a href="#{escape(row["evo"])}">{escape(row["evo"])}</a></td>'
        f"<td>{score(row['evo'])}</td><td>{held_out(row['evo'])}</td>"
        f'<td><a href="#{escape(row["random"])}">{escape(row["random"])}</a></td>'
        f"<td>{score(row['random'])}</td><td>{held_out(row['random'])}</td></tr>"
        for row in data["history"]
    )
    cards = []
    for candidate in candidates:
        members = []
        for name in candidate["team"]:
            specimen = data["sets"][name]
            # A repeatable geometric emblem, deliberately separate from species artwork.
            symbol = sum(ord(letter) for letter in name)
            pixels = "".join(
                f'<rect x="{x * 4}" y="{y * 4}" width="4" height="4"/>'
                for y in range(5)
                for x in range(5)
                if (symbol >> ((min(x, 4 - x) + y * 3) % 12)) & 1
            )
            stats = " · ".join(
                f"{stat.upper()} {specimen['ivs'][stat]}/{specimen['evs'][stat]}"
                for stat in ("hp", "atk", "def", "spa", "spd", "spe")
            )
            members.append(
                f'<div class="member"><svg viewBox="0 0 20 20" aria-hidden="true">{pixels}</svg>'
                f"<h3>{escape(name)}</h3><p>Lv. {escape(specimen['level'])} · "
                f"{escape(specimen['nature'])}</p><p>{escape(specimen['ability'])} · "
                f"{escape(specimen['item'] or 'No item')}</p>"
                f'<p class="moves">{escape(" / ".join(specimen["moves"]))}</p>'
                f'<p class="stats">IV/EV · {escape(stats)}</p></div>'
            )
        parent = candidate.get("parent")
        ancestry = (
            f'Descended from <a href="#{escape(parent)}">{escape(parent)}</a>'
            if parent
            else "Independent random draw"
        )
        cards.append(
            f'<article id="{escape(candidate["id"])}"><header><div><p class="eyebrow">'
            f"{escape(candidate['arm'])} · Generation {escape(candidate['generation'])}</p>"
            f"<h2>{escape(candidate['id'])}</h2><p>{ancestry}</p></div>"
            f'<div class="badge">{score(candidate["id"])}<small>selection wins</small></div>'
            f'</header><p class="test">Fresh evaluation · {held_out(candidate["id"])}</p>'
            f'<div class="members">{"".join(members)}</div></article>'
        )
    return (
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Frontier field notes · Random teams to evolution</title>
<style>
:root{color-scheme:dark;--ink:#e7f4dc;--muted:#a3b9ac;--line:#40584c;--gold:#f2d176}
*{box-sizing:border-box}body{margin:0;background:#101e1b;color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:32px 24px 80px}h1{font-size:clamp(34px,5vw,62px);line-height:1.06;max-width:750px;letter-spacing:-.04em;margin:16px 0}h2{margin:0;font-size:26px}h3{font-size:17px;margin:4px 0}p{margin:6px 0}.eyebrow{text-transform:uppercase;letter-spacing:.16em;font:12px/1.5 monospace;color:var(--gold)}.intro{max-width:740px;color:var(--muted)}
.landscape{height:100px;margin:28px -24px 0;background:linear-gradient(0deg,#173a30 0 22%,transparent 22%),linear-gradient(135deg,transparent 55%,#315a46 55% 72%,transparent 72%),linear-gradient(45deg,#294d3e 40%,transparent 40%),#18352f;border-bottom:6px solid #80a36a;image-rendering:pixelated}
.panel{padding:24px 0 32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;border-bottom:1px solid var(--line);padding:12px 10px}th{font-size:12px;color:var(--muted);font-weight:500}a{color:var(--gold)}.scroll{overflow:auto}article{margin:24px 0;border:1px solid var(--line);border-top:4px solid #7fa876;background:#192b24;scroll-margin-top:12px}article header{display:flex;justify-content:space-between;gap:20px;padding:22px 24px}article header p{color:var(--muted);font-size:13px}.badge{font:26px monospace;color:var(--gold);text-align:right}.badge small{display:block;font:11px system-ui;color:var(--muted)}.test{padding:0 24px 18px;color:var(--muted);font-size:13px}.members{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line)}.member{padding:18px;border-right:1px solid var(--line);border-bottom:1px solid var(--line)}.member svg{width:36px;height:36px;float:right;fill:#94b783;shape-rendering:crispEdges}.member p{font-size:12px;color:var(--muted)}.member .moves{color:var(--ink);min-height:38px;margin-top:12px}.member .stats{font:11px/1.6 monospace}.note{color:var(--muted);font-size:13px;margin:18px 0}footer{border-top:1px solid var(--line);padding-top:20px;color:var(--muted);font-size:12px}@media(max-width:700px){.members{grid-template-columns:repeat(2,1fr)}main{padding:24px 16px}.landscape{margin-left:-16px;margin-right:-16px}}@media(max-width:420px){.members{grid-template-columns:1fr}}
</style><main><p class="eyebrow">Frontier field notes / exploratory pilot</p>
<h1>Random teams.<br>A few generations later.</h1>
<p class="intro">Six Pokémon form each roster. Selection uses recorded wins in Dome-style two-on-two battles. Follow the evolving champion alongside an equal-budget random-search comparison.</p>
<div class="landscape" aria-hidden="true"></div><section class="panel"><h2>Evolution and random search</h2>
<p class="note">Selection scores use 48 battles per candidate. Fresh evaluation scores show their actual sample size. Selection improvement alone does not establish generalization.</p>
<div class="scroll"><table><thead><tr><th>Generation</th><th>Evolution</th><th>Selection</th><th>Fresh evaluation</th><th>Random search</th><th>Selection</th><th>Fresh evaluation</th></tr></thead><tbody>"""
        + rows
        + """</tbody></table></div></section>
<h2>Roster gallery</h2><p class="note">Geometric emblems are decorative. Every set and score below comes from the experiment JSON. Acquisition costs are not evaluated in this pilot.</p>"""
        + "".join(cards)
        + """<footer>Exploratory simulation · Dome-inspired format · No cartridge-authenticity claim · Deterministic rendering from retained experiment data</footer></main></html>"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.input.read_text())), encoding="utf-8")


if __name__ == "__main__":
    main()
