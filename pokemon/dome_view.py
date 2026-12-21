"""Render the latest completed generation. Optional local art stays outside Git."""

import argparse
import base64
import json
from pathlib import Path


def fragment(data, portraits=None):
    view = {k: data[k] for k in ("sets", "details", "history", "candidates", "test")}
    art = {}
    for name, info in view["details"].items():
        if portraits:
            raw = (portraits / f"{info['num']}.png").read_bytes()
            art[name] = "data:image/png;base64," + base64.b64encode(raw).decode()
    view["art"] = art
    source = Path(__file__).with_name("dome_view.html").read_text()
    return source.replace(
        "DOME_RESULTS", json.dumps(view, separators=(",", ":")).replace("<", r"\u003c")
    )


def publish(data, target, portraits=None):
    refresh = "" if data["test"] else '<meta http-equiv="refresh" content="2">'
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dome • Team lab</title>
<style>
:root{--background:#fbfaf2;--foreground:#173a36;--green:#08c987;--blue:#5472cf;--border:#b6cabe;--primary:#13483e;--primary-foreground:#fff;--card:#fff;--yellow:#ffcf43}
*{box-sizing:border-box}body{font:15px/1.45 system-ui;background:#e1eee6;color:var(--foreground);margin:0}
main{margin:2vw auto;max-width:900px;background:var(--background);padding:clamp(10px,3vw,34px);border-radius:16px}
h2,h3,p{margin:0}.text-small{font-size:13px}.viz-row,.viz-controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;border:1px solid var(--border);background:var(--card);color:inherit;border-radius:7px;padding:5px 9px;cursor:pointer}
button[aria-pressed=true]{background:var(--primary);color:white}
button:hover{outline:2px solid var(--green)}.table{width:100%;border-collapse:collapse}
th,td{border-bottom:1px solid var(--border);padding:4px;text-align:left}th{font-weight:500}
</style>"""
    tmp = target.with_suffix(".partial.html")
    with tmp.open("x") as out:
        out.write(page + refresh + "<main>" + fragment(data, portraits) + "</main></html>")
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--portraits", type=Path)
    parser.add_argument("--inline", action="store_true")
    args = parser.parse_args()
    recorded = json.loads(args.input.read_text())
    if args.output.exists():
        parser.error("Use a new output path")
    if args.inline:
        args.output.write_text(fragment(recorded, args.portraits))
    else:
        publish(recorded, args.output, args.portraits)
