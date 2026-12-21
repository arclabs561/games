"""Render a rolling Tower snapshot from completed trace lines without reading test scores."""

import argparse
import base64
import html
import json
import time
from pathlib import Path

from pokemon.tower_width import catalog


def snapshot(rows, data, art, status):
    def portrait(n):
        s = data["sets"][n]
        detail = data["details"][n]
        source = base64.b64encode((art / f"{detail['num']}.png").read_bytes()).decode()
        moves = " · ".join(s["moves"])
        return f"""<section><img alt="" src="data:image/png;base64,{source}">
<h2>{html.escape(n)}</h2>Lv. {s["level"]} · {s["nature"]} · {s["ability"]}
<p>{html.escape(moves)}</p></section>"""

    key, score = max(rows, key=lambda x: x[1])
    recent = rows[-1]
    refresh = '<meta http-equiv="refresh" content="5">' if status.startswith("running") else ""
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">{refresh}
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Tower selection</title>
<style>body{{background:#103d37;color:#f7f1ce;font:16px/1.5 system-ui;margin:6vw auto;padding:0 4vw;max-width:1040px}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr));gap:12px}}
h1,h2{{line-height:1.1}}h1{{font-size:clamp(26px,4vw,42px)}}header{{font:bold 14px monospace;letter-spacing:.1em;color:#83e3bc}}
section{{color:#123b36;background:#faf7df;text-align:center;padding-bottom:10px}}
img{{display:block;image-rendering:pixelated;width:100%;height:160px;object-fit:contain;padding:12px 0;background:repeating-linear-gradient(#9de8c7 0 5px,#8adfbb 5px 7px)}}
p{{padding:0 14px}}footer{{margin-top:20px}}</style>
<header>TOWER / LEVEL 50 &nbsp; • &nbsp; {html.escape(status.upper())}</header>
<h1>Best recorded selection score &nbsp; {score}/14</h1>
<p>{len(rows):,} distinct trio and player combinations · First logged at this score · {key[-1]} player</p>
<main>{"".join(portrait(n) for n in key[:3])}</main>
<footer>Last selection entry · {html.escape(" / ".join(recent[0]))} · {recent[1]}/14<br>
Selection uses a shared panel. Fresh evaluation stays hidden here.</footer></html>"""


def follow(run, out, data, art):
    rows = []
    with (run / "trace.jsonl").open() as f:
        while True:
            status = (run / "status").read_text()
            while True:
                offset = f.tell()
                line = f.readline()
                if not line.endswith("\n"):
                    f.seek(offset)
                    break
                split, key, games = json.loads(line)
                if split == "selection":
                    rows.append((key, sum(b["win"] for b in games)))
            if rows:
                tmp = out.with_suffix(".partial")
                with tmp.open("x") as stream:
                    stream.write(snapshot(rows, data, art, status))
                tmp.replace(out)
            if (
                status.startswith(("completed", "failed", "interrupted"))
                or time.time() - (run / "status").stat().st_mtime > 120
            ):
                return
            time.sleep(5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "out", "portraits", "root", "sim"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new snapshot path")
    follow(a.run, a.out, catalog(a.sim, a.root), a.portraits)
