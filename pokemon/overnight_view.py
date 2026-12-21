"""Publish an atomic, offline view of the current Frontier search state."""

import base64
import html
import os
import tempfile
from pathlib import Path


def publish(out: Path, state: dict, portraits: Path) -> None:
    """Replace index.html after fully rendering the supplied snapshot."""

    def esc(value):
        return html.escape(str(value), quote=True)

    status = state["status"]
    if status not in {"running", "completed", "failed", "stopped"}:
        raise ValueError("Unknown search status")
    refresh = '<meta http-equiv="refresh" content="10">' if status == "running" else ""
    cards = []
    for member in state.get("team", []):
        path = portraits / f"{int(member['num'])}.png"
        image = (
            '<img alt="" src="data:image/png;base64,'
            + base64.b64encode(path.read_bytes()).decode("ascii")
            + '">'
            if path.is_file()
            else '<div class="missing">Portrait unavailable</div>'
        )
        stat_rows = "".join(
            "<tr><th>"
            + label
            + "</th>"
            + "".join(
                f"<td>{esc(member.get(field, {}).get(k, '—'))}</td>"
                for k in ("hp", "atk", "def", "spa", "spd", "spe")
            )
            + "</tr>"
            for label, field in (("Stat", "stats"), ("IV", "ivs"), ("EV", "evs"))
        )
        cards.append(
            f'<article><div class="portrait">{image}<span>#{int(member["num"]):03d}</span></div>'
            f'<div class="details"><h2>{esc(member["species"])}</h2>'
            f"<p>Level {esc(member['level'])} · {esc(member['nature'])}</p>"
            f"<p>{esc(member['ability'])} · {esc(member['item'] or 'No item')}</p>"
            "<ul>" + "".join(f"<li>{esc(move)}</li>" for move in member["moves"]) + "</ul>"
            "<table><thead><tr><th></th><th>HP</th><th>Atk</th><th>Def</th>"
            "<th>SpA</th><th>SpD</th><th>Spe</th></tr></thead><tbody>"
            + stat_rows
            + "</tbody></table></div></article>"
        )
    history = state.get("history", [])
    lines = []
    palette = ("#87d6b0", "#e9c77d", "#94b8ef", "#d9a8d2", "#b4c77c")
    seeds = list(dict.fromkeys(row["seed"] for row in history))
    max_generation = max((row["generation"] for row in history), default=1) or 1
    for i, seed in enumerate(seeds):
        points = []
        for row in history:
            if row["seed"] == seed and row["games"] > 0:
                points.append(
                    f"{50 + 800 * row['generation'] / max_generation:.2f},"
                    f"{190 - 160 * row['wins'] / row['games']:.2f}"
                )
        color = palette[i % len(palette)]
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{" ".join(points)}"/>'
        )
        for point in points:
            x, y = point.split(",")
            lines.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
    legend = " · ".join(
        f'<span style="color:{palette[i % len(palette)]}">Seed {esc(seed)}</span>'
        for i, seed in enumerate(seeds)
    )
    chart = (
        '<svg viewBox="0 0 900 230" role="img" aria-label="Recorded selection win fractions by generation">'
        '<path d="M50 30H850 M50 110H850 M50 190H850" stroke="#35544b" fill="none"/>'
        '<g fill="#a8bdb1" font-size="12" font-family="monospace">'
        '<text x="0" y="34">100%</text><text x="8" y="114">50%</text>'
        '<text x="16" y="194">0%</text><text x="50" y="220">0</text>'
        f'<text x="790" y="220">Gen {esc(max_generation)}</text></g>'
        + "".join(lines)
        + '</svg><p class="legend">'
        + legend
        + "</p>"
        if history
        else '<p class="empty">Selection history will appear after the first evaluation.</p>'
    )
    games, cap = state["games"], state["cap"]
    progress = min(100, max(0, 100 * games / cap)) if cap else 0
    metrics = [
        ("Seed", state["seed"]),
        ("Generation", state["generation"]),
        ("Round", state["round"]),
        ("Battles / s", f"{state['rate']:.1f}"),
        ("Workers", state["workers"]),
        ("Elapsed", f"{state['seconds'] / 60:.1f} min"),
    ]
    metric_html = "".join(
        f"<div><span>{label}</span><strong>{esc(value)}</strong></div>" for label, value in metrics
    )
    fresh = (
        f"<section><h2>Fresh evaluation</h2><p>{esc(state['fresh'])}</p></section>"
        if state.get("fresh")
        else ""
    )
    page = (
        """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">"""
        + refresh
        + """
<title>Frontier watch</title><style>
*{box-sizing:border-box}body{margin:0;background:#101e1b;color:#e8f2de;font:15px/1.5 system-ui,sans-serif}main{max-width:1180px;margin:auto;padding:34px 24px 60px}header{display:flex;justify-content:space-between;align-items:start;gap:20px}h1{font-size:44px;letter-spacing:-.04em;line-height:1.1;margin:8px 0}h2{font-size:21px;margin:0 0 8px}p{margin:6px 0;color:#a8bdb1}.eyebrow{text-transform:uppercase;font:12px monospace;letter-spacing:.2em;color:#e9c77d}.status{padding:8px 14px;border:1px solid #87d6b0;color:#87d6b0;text-transform:uppercase;font:12px monospace}.land{height:65px;margin-top:24px;background:linear-gradient(0deg,#305b45 22%,transparent 22%),linear-gradient(135deg,transparent 60%,#315a46 60% 80%,transparent 80%),linear-gradient(45deg,#294d3e 40%,transparent 40%);border-bottom:5px solid #7f9d65}.meta{font:12px/1.8 monospace;overflow-wrap:anywhere}.metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:12px;margin:24px 0}.metrics span{display:block;font-size:12px;color:#a8bdb1}.metrics strong{font:23px monospace}.track{height:8px;background:#294438;margin:10px 0}.track span{display:block;height:100%;background:#87d6b0}section{margin:30px 0}.teams{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}article{background:#20392e;border:1px solid #4d6957;min-width:0}.portrait{height:135px;background:repeating-linear-gradient(0deg,#9dc7a3 0 3px,#a5ceaa 3px 7px);display:flex;align-items:center;justify-content:center;position:relative}.portrait img{height:112px;width:112px;object-fit:contain;image-rendering:pixelated}.portrait span{position:absolute;bottom:10px;right:12px;color:#315243;font:12px monospace}.details{padding:18px}.details p{font-size:12px}.details ul{padding:0;list-style:none;display:grid;grid-template-columns:1fr 1fr;gap:5px;font-size:13px;margin:18px 0}table{width:100%;font:11px/1.7 monospace;border-collapse:collapse;text-align:center}th{color:#a8bdb1;font-weight:400}td{color:#e8f2de}svg{width:100%;display:block}.chart{background:#192e26;border:1px solid #35544b;padding:20px}.legend{font:12px monospace}.empty{padding:32px 0}.missing{color:#315243;font-size:12px}footer{margin-top:28px;border-top:1px solid #35544b;padding-top:16px;font-size:12px;color:#a8bdb1}@media(max-width:750px){.teams{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(3,1fr)}h1{font-size:34px}main{padding:24px 16px}.portrait{height:115px}}@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto}}
</style></head><body><main><header><div><div class="eyebrow">Battle Frontier / Live search</div><h1>Frontier watch</h1>"""
    )
    page += f'<p>{esc(state["phase"])}</p></div><div class="status">{esc(status)}</div></header>'
    page += f'<div class="land" aria-hidden="true"></div><p class="meta">Updated {esc(state["updated"])}<br>Deadline {esc(state["deadline"])}</p>'
    page += f'<div class="metrics">{metric_html}</div><p>{games:,} / {cap:,} battles</p><div class="track"><span style="width:{progress:.3f}%"></span></div>'
    page += f'<section><h2>Current roster</h2><p>Player policy {esc(state["player"])} · Selection wins {esc(state["wins"])}/{esc(state["trials"])}</p><div class="teams">'
    page += "".join(cards) or '<p class="empty">Preparing the first roster.</p>'
    if state.get("missed"):
        page += "<p>Speed target 121 unreachable for " + esc(", ".join(state["missed"])) + "</p>"
    page += (
        '</div></section><section class="chart"><h2>Selection history</h2><p>Historical selection is noisy. Scores from different opponent samples may differ without a change in team strength.</p>'
        + chart
        + "</section>"
        + fresh
    )
    page += (
        "<footer>Recorded experiment state · Portraits via PokeAPI · "
        + ("Refreshes every 10 seconds" if status == "running" else "Final snapshot")
        + "</footer></main></body></html>"
    )
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=out, suffix=".html", delete=False
    ) as handle:
        handle.write(page)
        temporary = handle.name
    os.replace(temporary, out / "index.html")
