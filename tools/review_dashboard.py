"""Offline explorer for sampled diagnostic evidence."""

import json


def html_report(report: dict, distribution: dict) -> str:
    """Embed inert data; all document text is rendered through textContent."""
    data = json.dumps({"report": report, "distribution": distribution}, ensure_ascii=True)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return _PAGE.replace("__DATA__", data)


_PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diagnostic distribution</title>
<style>
:root{color-scheme:light;--ink:#20384e;--muted:#53616b;--line:#d9d8d1;--paper:#faf9f5;--blue:#315f89}
*{box-sizing:border-box}h1,p,summary,option{overflow-wrap:anywhere}select,input{min-width:0;max-width:100%}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:48px 32px 80px}header{border-bottom:2px solid var(--ink);padding-bottom:28px}
h1{font:500 clamp(28px,4vw,44px)/1.16 Georgia,serif;max-width:920px;margin:12px 0 20px}h2{font:500 26px/1.2 Georgia,serif;margin:0 0 16px}h3{font-size:17px;margin:0 0 12px}p{margin:8px 0}.eyebrow{font-size:12px;letter-spacing:.15em;text-transform:uppercase}small,.muted{color:var(--muted)}
.notice{padding:14px 18px;background:#eee7da;border-left:4px solid #866239;margin-top:20px}.controls{display:flex;gap:16px;flex-wrap:wrap;margin:26px 0}label{display:grid;gap:5px;font-size:13px;font-weight:600;flex:1;min-width:130px}select,input,button{font:inherit;color:inherit;border:1px solid #9ca8ae;background:white;border-radius:4px;padding:10px;min-height:44px;width:100%}button{cursor:pointer}a:focus-visible,button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #ad662b;outline-offset:3px}
.charts{display:grid;grid-template-columns:1fr 1fr;gap:36px;margin:32px 0}section{min-width:0}.barrow{display:grid;grid-template-columns:92px 1fr 32px;gap:10px;align-items:center;margin:10px 0;font-size:14px}.track{height:20px;background:#ebece9}.fill{height:100%;background:var(--blue)}.count{font-variant-numeric:tabular-nums}.empty{padding:24px;border:1px dashed var(--line);color:var(--muted)}
details{border-top:1px solid var(--line);padding:16px 0}summary{cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}.issuehead{display:flex;gap:12px;justify-content:space-between}.issuehead strong{font-size:17px;font-weight:600}.badge{display:inline-block;font-size:12px;padding:2px 8px;background:#e6edf2;border:1px solid #bacbd8;border-radius:3px;margin:8px 5px 0 0}.refuted{background:#f1e3df;border-color:#caa69b}.rejected{background:#ece6f0;border-color:#c0accd}.meta{font-size:13px;color:var(--muted);margin:6px 0}.evidence{margin:20px 0 8px;padding-left:18px;border-left:3px solid #b9c8d4}.evidence p{white-space:pre-wrap;overflow-wrap:anywhere}.evidence b{display:block;font-size:13px;margin-top:14px}summary:hover strong{text-decoration:underline}.support{white-space:nowrap;font-size:19px}.findingtitle{display:flex;justify-content:space-between;align-items:baseline;gap:12px}footer{border-top:1px solid var(--line);margin-top:36px;padding-top:16px;font-size:13px;color:var(--muted)}
@media(max-width:640px){main{padding:28px 18px 48px}.charts{grid-template-columns:1fr;gap:28px}.controls{gap:10px}label{min-width:42%}.issuehead{display:block}.support{margin-top:8px}.findingtitle{display:block}}@media print{.controls{display:none}details{break-inside:avoid}main{padding:20px}}
</style>
<main><header><div class="eyebrow">Sampled diagnostics · evidence explorer</div><h1 id="focus"></h1><p id="goal" class="muted"></p><p id="status"></p></header>
<noscript><p class="notice">Enable JavaScript to explore the embedded report. This file works offline.</p></noscript>
<div class="controls"><label>Focus / document / batch<select id="batch"></select></label><label>Kind<select id="kind"><option value="">All kinds</option><option>fix</option><option>cut</option><option>explore</option></select></label><label>Verdict<select id="verdict"><option value="">All verdicts</option><option>supported</option><option>uncertain</option><option>refuted</option></select></label><label>Reading view<select id="view"><option value="">All views</option></select></label></div>
<p id="coverage" class="muted"></p><div class="charts"><section><h2>Read support</h2><p class="muted">Groups by distinct supporting reads / eligible successful reads.</p><div id="frequency"></div></section><section><h2>Discovery by reading</h2><p class="muted">New active, supported groups first encountered in each reading. Unfiltered batch.</p><div id="discovery"></div></section></div>
<details><summary>Compare reader roles ↓</summary><p class="muted">Separate support distributions by perspective. Different roles can notice different problems; recurrence is not correctness.</p><div id="roles"></div></details><section id="comparison" hidden><h2>What the hint changed</h2><p id="hint" class="muted"></p><p id="pairs"></p><div id="changes"></div><p class="muted">Matched successful readings only. Counts describe which claims surfaced, not whether the hint caused an improvement. Refuted claims are not recommendations.</p></section>
<section><div class="findingtitle"><h2>Inspect the evidence</h2><p id="resultcount" role="status" aria-live="polite"></p></div><label>Search findings<input id="search" type="search" placeholder="Problem, location or evidence"></label><div id="findings"></div></section><details><summary>Reader observations · all recorded readings ↓</summary><p class="muted">Unfiltered batch, including readings with no findings.</p><div id="observations"></div></details><footer>Support measures recurrence, not truth. Refuted judgments and previously rejected proposals remain visible. Each batch has its own denominator; counts are not pooled across documents.</footer></main>
<script id="data" type="application/json">__DATA__</script>
<script>
"use strict";
const payload = JSON.parse(document.getElementById("data").textContent),
  D = payload.distribution,
  R = payload.report;
const $ = (id) => document.getElementById(id);
function node(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = String(text);
  if (cls) e.className = cls;
  return e;
}
$("focus").textContent = D.focus || R.focus || "Diagnostic distribution";
$("goal").textContent = D.goal || R.goal || "";
$("status").textContent = R.complete
  ? "Completed readings and checks."
  : "Incomplete run — missing readings or checks can change this distribution.";
if (!R.complete) $("status").className = "notice";
const batches = D.batches || [];
batches.forEach((b, i) => {
  const o = node(
    "option",
    `${b.focus ? b.focus + " · " : ""}${String(b.pdf || "Document")
      .split("/")
      .pop()} · pages ${(b.pages || []).join(", ")} · batch ${b.batch || i + 1}`,
  );
  o.value = i;
  $("batch").append(o);
});
function bars(target, rows) {
  target.replaceChildren();
  const max = Math.max(1, ...rows.map((r) => r.value));
  if (!rows.length) {
    target.append(node("p", "No observations in this selection.", "empty"));
    return;
  }
  for (const r of rows) {
    const row = node("div", undefined, "barrow");
    row.append(node("span", r.label));
    const track = node("div", undefined, "track"),
      fill = node("div", undefined, "fill");
    fill.style.width = (100 * r.value) / max + "%";
    track.append(fill);
    row.append(track, node("span", r.value, "count"));
    target.append(row);
  }
}
function selected() {
  return batches[Number($("batch").value)] || { issues: [], readings: [] };
}
function render() {
  const b = selected(),
    view = $("view").value;
  const issues = (b.issues || []).filter(
    (i) =>
      (!$("kind").value || i.kind === $("kind").value) &&
      (!$("verdict").value || i.verdict === $("verdict").value) &&
      (!view || (i.views?.[view]?.eligible || 0) > 0) &&
      JSON.stringify([i.problem, i.location, i.evidence, i.reason])
        .toLowerCase()
        .includes($("search").value.toLowerCase()),
  );
  $("coverage").textContent =
    `${(b.readings || []).filter((r) => r.successful).length} of ${(b.readings || []).length} recorded readings succeeded. ${b.complete ? "Batch complete." : "Batch incomplete; unchecked candidates are not represented as verified groups."}`;
  const focus = b.focus || D.focus || R.focus || "Diagnostic distribution";
  $("focus").textContent = focus;
  const goal = D.goal || R.goal || "";
  $("goal").textContent = goal === focus ? "" : goal;
  renderRoles(b);
  renderComparison(b);
  renderObservations(b);
  const frequency = new Map();
  for (const i of issues) {
    const k = view ? i.views[view].support : i.k,
      n = view ? i.views[view].eligible : i.n;
    const key = `${k} / ${n}`;
    frequency.set(key, (frequency.get(key) || 0) + 1);
  }
  bars(
    $("frequency"),
    Array.from(frequency, ([label, value]) => ({ label, value })),
  );
  bars(
    $("discovery"),
    (b.discovery || []).map((d) => ({
      label: `Read ${d.sample}`,
      value: d.new,
    })),
  );
  $("resultcount").textContent = `${issues.length} groups`;
  const root = $("findings");
  root.replaceChildren();
  if (!issues.length)
    root.append(node("p", "No checked groups match this selection.", "empty"));
  for (const i of issues) {
    const detail = node("details"),
      summary = node("summary"),
      head = node("div", undefined, "issuehead");
    head.append(node("strong", i.problem));
    const k = view ? i.views[view].support : i.k,
      n = view ? i.views[view].eligible : i.n;
    head.append(node("div", `${k} / ${n} reads`, "support"));
    summary.append(
      head,
      node("p", `Page ${i.page} · ${i.location} · ${i.severity}`, "meta"),
    );
    for (const tag of [
      i.kind,
      i.verdict,
      i.disposition === "rejected" ? "previously rejected" : null,
      i.recurrence,
    ])
      if (tag)
        summary.append(
          node(
            "span",
            tag,
            "badge " +
              (tag === "refuted"
                ? "refuted"
                : tag === "previously rejected"
                  ? "rejected"
                  : ""),
          ),
        );
    summary.append(node("p", "Open evidence and original readings ↓", "meta"));
    detail.append(summary);
    const body = node("div", undefined, "evidence");
    for (const [label, value] of [
      ["Visible evidence", i.evidence],
      ["Checker judgment", i.reason],
      [
        i.verdict === "supported" && i.disposition !== "rejected"
          ? "Recommended change"
          : "Reported proposal — not recommended",
        i.action,
      ],
      [
        "Distinct read support",
        `${k} supporting reads / ${n} successful reads eligible for this page${view ? " in " + view : ""}.`,
      ],
    ]) {
      body.append(node("b", label), node("p", value || "Not recorded"));
    }
    for (const paired of i.comparisons ||
      (i.paired ? [{ hint: R.hint || D.hint, ...i.paired }] : [])) {
      body.append(
        node(
          "b",
          `Matched hint comparison: ${paired.hint || "Hint not recorded"}`,
        ),
        node("p", pairedNarrative(paired)),
      );
    }
    const original = (R.batches || [])[Number($("batch").value)];
    for (const id of i.ids || []) {
      const [sample, index] = String(id).split(".");
      const reading = original?.samples?.find(
        (r) => String(r.sample) === sample,
      );
      const finding = reading?.result?.findings?.[Number(index) - 1];
      body.append(
        node(
          "b",
          `Original finding ${id}${reading?.arm ? " · " + reading.arm : ""}${reading?.pair !== undefined ? " · pair " + reading.pair : ""}`,
        ),
        node(
          "p",
          finding
            ? `${finding.problem}\nEvidence: ${finding.evidence}\nReported proposal: ${finding.action}`
            : "Original finding unavailable in this report.",
        ),
      );
    }
    detail.append(body);
    root.append(detail);
  }
}
function renderObservations(batch) {
  const target = $("observations");
  target.replaceChildren();
  const original = (R.batches || [])[Number($("batch").value)];
  const readings = original?.samples || batch.readings || [];
  if (!readings.length) {
    target.append(node("p", "No recorded readings in this batch.", "empty"));
  }
  for (const reading of readings) {
    const detail = node("details");
    const labels = [
      `Read ${reading.sample ?? "unknown"}`,
      reading.perspective || "Perspective not recorded",
      reading.view || "View not recorded",
      reading.arm || "Arm not recorded",
    ];
    const findings = reading.result?.findings;
    const count = Array.isArray(findings)
      ? `${findings.length} findings`
      : "Finding count unavailable";
    detail.append(node("summary", `${labels.join(" · ")} · ${count}`));
    if (reading.hint) detail.append(node("p", `Hint: ${reading.hint}`));
    const observation = reading.result?.observation;
    detail.append(
      node(
        "p",
        observation ||
          (reading.result
            ? "Observation not recorded in this legacy reading."
            : `No successful reading result (${reading.status || "status unavailable"}).`),
      ),
    );
    target.append(detail);
  }
}
function pairedNarrative(p) {
  if (!p.pairs)
    return "No complete eligible pairs for this group; no hint comparison is available.";
  const delta =
    p.delta_pp == null
      ? "unavailable"
      : `${p.delta_pp > 0 ? "+" : ""}${Number(p.delta_pp).toFixed(1)} percentage points`;
  return `${p.pairs} matched pairs: ${p.hinted_only} hinted only, ${p.baseline_only} baseline only, ${p.both} both, ${p.neither} neither. Mention-rate difference (hinted minus baseline): ${delta}. This measures reporting, not correctness.`;
}
function renderRoles(batch) {
  const target = $("roles");
  target.replaceChildren();
  for (const role of batch.by_perspective || []) {
    const section = node("section");
    section.append(
      node("h3", role.name),
      node(
        "p",
        `${role.successful} / ${role.readings} successful readings`,
        "muted",
      ),
    );
    const chart = node("div");
    bars(
      chart,
      (role.frequency || []).map((f) => ({
        label: `${f.k} / ${f.n}`,
        value: f.count,
      })),
    );
    section.append(chart);
    target.append(section);
  }
  if (!target.children.length)
    target.append(
      node("p", "Role comparison unavailable in this report.", "muted"),
    );
}
function renderComparison(batch) {
  const legacyHint = R.hint || D.hint;
  const comparisons =
    batch.comparisons ||
    (legacyHint ? [{ hint: legacyHint, ...batch.comparison }] : []);
  $("comparison").hidden = !comparisons.length;
  $("hint").textContent =
    "Each hint is compared separately with the same baseline. Unfiltered batch.";
  $("pairs").textContent = "";
  $("changes").replaceChildren();
  for (const comparison of comparisons) {
    const section = node("section");
    section.append(node("h3", `Hint: ${comparison.hint}`));
    section.append(
      node(
        "p",
        comparison.pairs === undefined
          ? "Matched comparison unavailable for this batch."
          : `${comparison.pairs} complete matched pairs · ${comparison.unpaired_readings} unpaired readings excluded.`,
      ),
    );
    for (const [verdict, counts] of Object.entries(
      comparison.by_verdict || {},
    )) {
      section.append(
        node(
          "p",
          `${verdict}: ${counts.newly_surfaced} groups surfaced only with the hint; ${counts.lost} groups appeared only without it.`,
        ),
      );
    }
    $("changes").append(section);
  }
}
function changeBatch() {
  const old = $("view").value;
  $("view").replaceChildren(node("option", "All views"));
  $("view").firstChild.value = "";
  for (const v of [
    ...new Set((selected().readings || []).map((r) => r.view)),
  ].sort()) {
    const o = node("option", v);
    o.value = v;
    $("view").append(o);
  }
  if ([...$("view").options].some((o) => o.value === old))
    $("view").value = old;
  render();
}
$("batch").addEventListener("change", changeBatch);
for (const id of ["kind", "verdict", "view", "search"])
  $(id).addEventListener("input", render);
changeBatch();
</script></html>"""
