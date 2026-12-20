import json
import re

from tools.review_dashboard import html_report


def test_embedded_evidence_cannot_close_script():
    attack = '</script><img src=x onerror="alert(1)">&\u2028'
    report = {"goal": attack, "complete": False, "batches": []}
    distribution = {"focus": attack, "batches": []}
    page = html_report(report, distribution)
    embedded = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)
    assert embedded
    assert "<" not in embedded[1]
    assert json.loads(embedded[1]) == {"report": report, "distribution": distribution}
    assert attack not in page
    assert "innerHTML" not in page
    assert "<script src=" not in page


def test_offline_report_preserves_distinct_denominators_and_evidence():
    distribution = {
        "focus": "Can readers follow arrows?",
        "batches": [
            {"issues": [{"k": 2, "n": 3, "verdict": "refuted"}]},
            {"issues": [{"k": 1, "n": 1, "disposition": "rejected"}]},
        ],
    }
    page = html_report({"complete": False}, distribution)
    embedded = re.search(r'<script id="data" type="application/json">(.*?)</script>', page)
    assert embedded
    assert json.loads(embedded[1])["distribution"] == distribution
    for expected in [
        'id="kind"',
        'id="verdict"',
        'id="view"',
        'id="search"',
        "Original finding",
        "previously rejected",
        "Incomplete run",
        "eligible successful reads",
        'aria-live="polite"',
    ]:
        assert expected in page


def test_paired_runtime_keeps_refuted_evidence_without_recommending_it():
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if not node:
        pytest.skip("Node is needed to execute the offline report script")
    issue = {
        "k": 1,
        "n": 2,
        "problem": "Arrow claim",
        "verdict": "refuted",
        "evidence": "Arrow points right",
        "action": "Reverse arrow",
        "ids": [],
        "paired": {
            "pairs": 1,
            "baseline_only": 0,
            "hinted_only": 1,
            "both": 0,
            "neither": 0,
            "delta_pp": 100,
        },
    }
    report = {"hint": "Inspect arrows", "complete": True}
    distribution = {
        "batches": [
            {
                "issues": [issue],
                "readings": [],
                "comparison": {
                    "pairs": 1,
                    "unpaired_readings": 1,
                    "by_verdict": {"refuted": {"newly_surfaced": 1, "lost": 0}},
                },
            }
        ]
    }
    page = html_report(report, distribution)
    script = re.findall(r"<script>(.*?)</script>", page, re.S)[0]
    # Execute the real script against a minimal DOM; browser layout is checked separately.
    harness = r"""
const assert = require('node:assert/strict');
class Element {
  constructor() { this.children = []; this.value = ''; this.style = {}; }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this.children = children; }
  addEventListener() {}
  get options() { return this.children; }
  get firstChild() { return this.children[0]; }
}
const elements = new Map();
const document = {
  createElement: () => new Element(),
  getElementById: id => {
    if (!elements.has(id)) elements.set(id, new Element());
    return elements.get(id);
  }
};
function text(element) {
  return [element.textContent || '', ...element.children.map(text)].join(' ');
}
"""
    harness += (
        "\ndocument.getElementById('data').textContent = "
        + json.dumps(json.dumps({"report": report, "distribution": distribution}))
        + ";\n"
    )
    assertions = r"""
assert.match(text(elements.get('changes')), /refuted: 1 groups surfaced/);
assert.match(text(elements.get('findings')), /Reported proposal — not recommended/);
assert.match(text(elements.get('findings')), /1 hinted only/);
assert.match(text(elements.get('findings')), /Arrow points right/);
assert.doesNotMatch(text(elements.get('findings')), /Recommended change/);
assert.equal(elements.get('comparison').hidden, false);
R.hint = '';
render();
assert.equal(elements.get('comparison').hidden, true);
R.batches = [{samples: [
  {sample: 1, perspective: 'newcomer', view: 'image', arm: 'hinted',
   result: {observation: 'Followed both arrows.', findings: []}},
  {sample: 2, result: {findings: [{problem: 'DO NOT DUPLICATE'}]}},
  {sample: 3, status: 'failed'},
]}];
render();
const observations = text(elements.get('observations'));
assert.match(observations, /Read 1 · newcomer · image · hinted · 0 findings/);
assert.match(observations, /Followed both arrows/);
assert.match(observations, /Observation not recorded in this legacy reading/);
assert.match(observations, /No successful reading result \(failed\)/);
assert.doesNotMatch(observations, /DO NOT DUPLICATE/);
D.batches[0].focus = 'Follow the arrows';
D.goal = 'Follow the arrows';
D.batches[0].comparisons = [
  {hint: 'Inspect direction', pairs: 1, unpaired_readings: 0, by_verdict: {}},
  {hint: 'Inspect labels', pairs: 2, unpaired_readings: 1, by_verdict: {}},
];
D.batches[0].by_perspective = [{name: 'skeptic', readings: 3, successful: 2,
  frequency: [{k: 1, n: 2, count: 4}]}];
D.batches[0].issues[0].comparisons = [{hint: 'Inspect direction', pairs: 1,
  hinted_only: 1, baseline_only: 0, both: 0, neither: 0, delta_pp: 100}];
R.batches[0].samples[0].hint = 'Inspect direction';
render();
assert.equal(elements.get('focus').textContent, 'Follow the arrows');
assert.equal(elements.get('goal').textContent, '');
assert.match(text(elements.get('changes')), /Hint: Inspect direction/);
assert.match(text(elements.get('changes')), /Hint: Inspect labels/);
assert.match(text(elements.get('roles')), /skeptic/);
assert.match(text(elements.get('roles')), /2 \/ 3 successful readings/);
assert.match(text(elements.get('findings')), /Matched hint comparison: Inspect direction/);
assert.match(text(elements.get('observations')), /Hint: Inspect direction/);


"""
    subprocess.run([node, "-e", harness + script + assertions], check=True, capture_output=True)
