"""Publish the ordered species prefixes of P11 selection winners."""

import json
from pathlib import Path


def read_winners(run, step):
    """Read exactly two winners for each completed paired generation."""
    if type(step) is not int or not 0 <= step <= 20000:
        raise ValueError("Invalid selection checkpoint")
    rows = []
    seen = set()
    with (run / "races.jsonl").open() as stream:
        for line in stream:
            if len(rows) == 2 * step:
                break
            row = json.loads(line)
            key = (row["seed"] - 1) * 1000 + row["generation"]
            identity = key, row["arm"]
            if identity in seen or row["arm"] not in ("evolution", "control"):
                raise ValueError("Duplicate or unknown winner")
            if not 1 <= key <= step or not 1 <= row["generation"] <= 1000:
                raise ValueError("Winner outside checkpoint")
            if len(row["champion"]) != 4 or len({g[0] for g in row["champion"][:3]}) != 3:
                raise ValueError("Invalid winning roster")
            if not 0 <= row["wins"] <= 233:
                raise ValueError("Invalid selection score")
            seen.add(identity)
            rows.append(row)
    if len(rows) != step * 2:
        raise ValueError("Incomplete winner journal")
    return rows


def prefix_counts(rows):
    """Count appearances at each ordered prefix, retaining repeated winners."""
    counts = {}
    for row in rows:
        trio = tuple(g[0] for g in row["champion"][:3])
        for size in range(4):
            key = trio[:size]
            counts[key] = counts.get(key, 0) + 1
    return counts


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Which Pokémon kept appearing together? · Emerald research</title>
<style>
:root{color-scheme:light;--ink:#163f38;--green:#24785c;--paper:#faf6e8;--line:#a7bba5}
*{box-sizing:border-box}body{margin:0;background:#e1eedb;color:var(--ink);font:16px/1.5 system-ui,sans-serif}
header{background:#173e35;color:#f5f3d5;border-bottom:8px solid #9ac689;padding:32px max(22px,calc((100vw - 1200px)/2))}
h1{font:700 clamp(26px,5vw,46px)/1.1 ui-monospace,monospace;margin:8px 0}a{color:inherit}
main{max-width:1244px;margin:auto;padding:22px}p{max-width:85ch}.controls{display:flex;gap:18px;flex-wrap:wrap;padding:18px;background:var(--paper);border:2px solid var(--line)}
label{display:grid;gap:5px;font-weight:650}select,button,input{font:inherit;color:inherit;background:white;border:1px solid #638477;border-radius:3px;padding:8px}
button,summary,select{cursor:pointer}button:hover,summary:hover{background:#d8ebcd}button:focus-visible,summary:focus-visible,select:focus-visible{outline:3px solid #996a24;outline-offset:3px}
#tree{background:var(--paper);padding:16px;border:2px solid var(--line);margin-top:14px}
details{margin:8px 0}details details{margin-left:clamp(8px,3vw,34px);border-left:2px solid #a6c9a5;padding-left:12px}
summary{padding:9px;background:linear-gradient(90deg,#c9e2ba var(--share),#f1f3df var(--share));border:1px solid #bacbad;font-weight:650}
small{font-weight:400}#stats{font:700 18px ui-monospace,monospace;padding:18px 0}.muted{color:#496453}
#records{background:var(--paper);padding:20px;margin-top:20px;border:2px solid var(--line)}.card{border-top:1px solid var(--line);padding:12px 0}
.mons{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:10px}.mon{padding:10px;background:#e2edda}
nav{display:flex;align-items:center;gap:14px;margin-top:15px}#records:empty{display:none}
</style>
<header><a href="index.html">← Plot gallery</a><div>EMERALD · STUDY 11 · SELECTION ARCHIVE</div>
<h1>Which Pokémon kept appearing together?</h1><a href="choices.html">Compare ranked builds and lock a pick →</a><p>Open the first Pokémon to see its teammates. Each branch counts how often those Pokémon appeared in the computer’s chosen teams. Use it to find recurring lineups, then inspect their builds and battle scripts.</p></header>
<main><details><summary>How a team became a round winner</summary><p>In each selection round, each team-building method tested 64 three-Pokémon teams with their battle players and retained one winner. A champion here means that round’s winner. The same team can win many rounds. Each numbered run restarts the whole experiment with a different random seed.</p><p>Both methods made teams by combining existing teams and making random changes. The second also changed which teams could combine, reused earlier winners and removed older teams. The menu lets you inspect either method or combine their recorded winners.</p></details><p>Example reading of a branch: open Metagross to see the second Pokémon in teams that started with Metagross. A child branch’s percentage divides by the number of appearances under its parent. A large share can come from one team winning repeatedly; select a single run to see how much the pattern depends on that run. It is a composition count, not a chance of winning a battle.</p><div class="controls">
<label>Team-building method<select id="arm"><option value="">Winners from both methods</option><option value="evolution">Extra breeding rules</option><option value="control">Simpler breeding rules</option></select></label>
<label>Independent run<select id="seed"><option value="">All seeds</option></select></label>
<label>Branch order<select id="sort"><option value="common">Most frequent first</option><option value="rare">Rarest first</option><option value="name">Alphabetical</option></select></label>
<button id="expand">Expand all branches</button><button id="collapse">Collapse all branches</button></div>
<p class="muted">A team chosen in ten rounds contributes ten appearances, even if it never changes. The percentages count appearances. They cannot tell you the chance of winning a battle. Read each path as the Pokémon sent out first → second teammate → third teammate. The bench slots do not guarantee switch-in order. Different moves, items, training and scripts share the same species path.</p><details><summary>Training recipe guide</summary><p>Training recipes 0–7 prioritize Attack + Speed, Sp. Atk + Speed, HP + Defense, HP + Sp. Def, Speed 121 + Attack, Speed 121 + Sp. Atk, Attack + HP or Sp. Atk + HP, respectively. Targets can be missed.</p></details>
<div id="stats" aria-live="polite"></div><section id="tree" aria-label="Winner prefix tree"></section>
<section id="records" aria-label="Selected winning teams"></section></main>
<script id="data" type="application/json">DATA_TOKEN</script>
<script>
const rows=JSON.parse(document.querySelector('#data').textContent);
const el=id=>document.getElementById(id);
const pct=(a,b)=>a>0&&100*a/b<0.1?'<0.1%':(b?100*a/b:0).toFixed(1)+'%';
const make=(tag,text)=>{const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e};
for(const s of [...new Set(rows.map(r=>r.seed))].sort((a,b)=>a-b)){const o=make('option',s);o.value=s;el('seed').append(o)}
function showRecords(group,path,page=0){
const root=el('records');root.replaceChildren(make('h2',path.join(' → ')));
root.append(make('p',group.length+' round-winner appearances, including repeated teams. Each score is wins out of 233 selection games, not a Tower streak or an independent retest. Records are shown by latest run and round first.'));
const sorted=[...group].sort((a,b)=>b.seed-a.seed||b.generation-a.generation||a.arm.localeCompare(b.arm));
for(const r of sorted.slice(page*12,page*12+12)){
const c=make('article');c.className='card';c.append(make('strong',({evolution:'Extra breeding rules',control:'Simpler breeding rules'}[r.arm]||r.arm)+' · Run '+r.seed+' · Round '+r.generation+' · '+r.wins+'/233 · Player '+r.champion[3]));
const mons=make('div');mons.className='mons';
for(const g of r.champion.slice(0,3)){const m=make('div');m.className='mon';m.append(make('strong',g[0]),make('div','Item · '+(g[2]||'None')),make('div','Training recipe · '+g[1]),make('div','Fourth move · '+(g[3]||'Stock moves')));mons.append(m)}
c.append(mons);root.append(c)}
const nav=make('nav');const prev=make('button','Previous');prev.disabled=page===0;prev.onclick=()=>showRecords(group,path,page-1);
const next=make('button','Next');next.disabled=(page+1)*12>=group.length;next.onclick=()=>showRecords(group,path,page+1);
nav.append(prev,make('span','Page '+(page+1)+' of '+Math.ceil(group.length/12)),next);root.append(nav);
}
function render(){
const rowsNow=rows.filter(r=>(!el('arm').value||r.arm===el('arm').value)&&(!el('seed').value||r.seed===Number(el('seed').value)));
const trios=new Set(rowsNow.map(r=>JSON.stringify(r.champion.slice(0,3).map(g=>g[0]))));
el('stats').textContent=rowsNow.length.toLocaleString()+' appearances · '+trios.size+' ordered trios';
el('tree').replaceChildren();el('records').replaceChildren();
function level(group,depth,path,parent){
const buckets=new Map();for(const r of group){const n=r.champion[depth][0];if(!buckets.has(n))buckets.set(n,[]);buckets.get(n).push(r)}
const entries=[...buckets].sort((a,b)=>el('sort').value==='name'?a[0].localeCompare(b[0]):(el('sort').value==='rare'?1:-1)*(a[1].length-b[1].length)||a[0].localeCompare(b[0]));
for(const [name,rs] of entries){
const d=make('details');d.open=depth===0 && entries.length<=6;const s=make('summary',name+' · '+rs.length.toLocaleString()+' appearances · '+pct(rs.length,group.length)+(depth===0?' of filtered winners':' of this parent branch'));
s.style.setProperty('--share',100*rs.length/group.length+'%');d.append(s);
if(depth<2)level(rs,depth+1,[...path,name],d);
else{const b=make('button','Inspect '+rs.length.toLocaleString()+' recorded appearances');b.onclick=()=>{showRecords(rs,[...path,name]);el('records').scrollIntoView({behavior:'smooth'})};d.append(b)}
parent.append(d)}
}
level(rowsNow,0,[],el('tree'));
}
for(const id of ['arm','seed','sort'])el(id).onchange=render;
el('expand').onclick=()=>document.querySelectorAll('#tree details').forEach(e=>e.open=true);
el('collapse').onclick=()=>document.querySelectorAll('#tree details').forEach(e=>e.open=false);
render();
</script></html>"""


def publish_tree(run: Path, step: int, out: Path):
    """Write a self-contained interactive tree at a fixed selection checkpoint."""
    rows = read_winners(run, min(step, 20000))
    payload = json.dumps(rows, separators=(",", ":")).replace("<", r"\u003c")
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(".part")
    from pokemon.gallery_theme import theme

    temp.write_text(theme(PAGE.replace("DATA_TOKEN", payload)))
    temp.replace(out)
    return dict(step=min(step, 20000), appearances=len(rows), prefixes=len(prefix_counts(rows)))
