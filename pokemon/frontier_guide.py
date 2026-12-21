"""Build a searchable offline guide from the project Q&A and recorded figures."""

import argparse
import base64
import html
from pathlib import Path

HERE = Path(__file__).parent
PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Battle Frontier • Field guide</title>
<style>
*{box-sizing:border-box}body{margin:0;background:repeating-linear-gradient(#193254 0 4px,#203c60 4px 6px);color:#203858;font:17px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:20px 14px 48px}h1,h2,summary,button,input{font-family:ui-monospace,monospace}
h1{background:#ffe67e;font-size:clamp(21px,3vw,32px);padding:14px 20px;border-bottom:5px solid #dfb759;margin:0}
h2{color:#86e9bc;font-size:21px;margin:26px 0 10px}details{background:#f5fbec;border:3px solid #9884d9;box-shadow:0 3px #101f3a;margin:9px 0;border-radius:8px}
summary{font-weight:bold;cursor:pointer;padding:12px 16px}summary:hover,details[open] summary{background:#d8f5ea}p{margin:12px 18px 17px}
nav{display:flex;gap:8px;flex-wrap:wrap;margin:14px 0}input,button{font-size:16px;border:2px solid #a8bae7;padding:10px;border-radius:5px}input{flex:1;min-width:160px}button{background:#514ea4;color:white;cursor:pointer}
img{display:block;width:100%;height:auto}small{color:#fcf9df}a{color:#ffe67e}
@media print{nav,small{display:none}body{background:white;font-size:11pt}h2{color:#007961}details{break-inside:avoid;box-shadow:none}details>*{display:block}}
</style><main><h1>Pokémon Battle Frontier cheat sheet</h1>
<nav><input id="search" type="search" aria-label="Search questions and answers" placeholder="Search IVs, Tower, mating…">
<button id="expand">Expand all</button><button id="closeAll">Collapse all</button></nav>
<small id="count" aria-live="polite"></small> · <a href="#plots">Jump to plots</a>
"""
SCRIPT = """</main><script>
const items=[...document.querySelectorAll("details")], field=document.querySelector("#search");
function filter(){
 const term=field.value.toLowerCase().trim();
 for(const el of items){
 el.hidden=!el.textContent.toLowerCase().includes(term);
 el.open=term ? !el.hidden : el.hasAttribute("data-first");
 }
 for(const s of document.querySelectorAll("section"))s.hidden=!s.querySelector("details:not([hidden])");
 document.querySelector("#count").textContent=items.filter(el=>!el.hidden).length+" of "+items.length+" entries";
}
field.oninput=filter;
document.querySelector("#expand").onclick=()=>items.forEach(el=>el.open=!el.hidden);
document.querySelector("#closeAll").onclick=()=>items.forEach(el=>el.open=false);
document.querySelector('a').onclick=()=>{field.value="";filter();document.querySelector("#plots details").open=true};
window.onbeforeprint=()=>{field.value="";filter();items.forEach(el=>el.open=true)};
filter();
</script></html>"""


def render(notes, images):
    page = [PAGE, "<section>"]
    for i, block in enumerate(notes.strip().split("\n\n")):
        if block.startswith("# "):
            continue
        if block.startswith("## "):
            page.append("</section><section><h2>" + html.escape(block[3:]) + "</h2>")
            continue
        _, question, answer = block.split("**", 2)
        attrs = " open data-first" if i < 3 else ""
        page.append(
            f"<details{attrs}><summary>{html.escape(question)}</summary><p>{html.escape(answer.strip())}</p></details>"
        )
    page.append('</section><section id="plots"><h2>9 / Recorded plots</h2>')
    for title, path in images:
        image = base64.b64encode(path.read_bytes()).decode("ascii")
        page.append(
            f'<details><summary>{html.escape(title)}</summary><img alt="{html.escape(title)}" src="data:image/png;base64,{image}"></details>'
        )
    return "".join(page) + "</section>" + SCRIPT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    titles = [
        "Team card and fitness",
        "Coverage and frequency",
        "Cutoffs and battle length",
        "Worker speed",
    ]
    charts = [
        "renders/emerald-team.png",
        "coverage/coverage.png",
        "renders/emerald-audit.png",
        "renders/emerald-speed.png",
    ]
    notes = (HERE / "results/frontier-cheat-sheet.md").read_text()
    args.output.write_text(
        render(notes, [(t, args.folder / c) for t, c in zip(titles, charts, strict=True)])
    )
