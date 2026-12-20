from tools.review_distribution import distribution, markdown


def test_page_denominators_zero_hits_and_failures():
    rows = [
        dict(
            sample=i,
            pages=p,
            perspective="reader",
            view="phone",
            status=s,
            **({"result": {"findings": []}} if s == "reviewed" else {}),
        )
        for i, p, s in [
            (1, [1, 2], "reviewed"),
            (2, [1], "reviewed"),
            (3, [1], "reviewed"),
            (4, [1, 2], "failed"),
        ]
    ]
    issues = [
        dict(id="a", page=1, samples=[1, 2], disposition="new"),
        dict(id="b", page=2, samples=[1], disposition="rejected"),
    ]
    data = distribution(
        dict(
            focus="arbitrary question",
            batches=[dict(pdf="paper.pdf", pages=[1, 2, 3], samples=rows, issues=issues)],
        )
    )
    batch = data["batches"][0]
    assert [(i["k"], i["n"]) for i in batch["issues"]] == [(2, 3), (1, 1)]
    assert batch["recurrence"] == {"recurring": 1, "single_read": 1}
    assert [r["hits"] for r in batch["readings"]] == [2, 1, 0, None]
    assert [r["successful"] for r in batch["coverage"]] == [3, 1, 0]
    assert [r["new"] for r in batch["discovery"]] == [2, 0, 0]
    assert batch["by_activity"] == {"active": 1, "rejected": 1}
    assert "arbitrary question" in markdown(data)


def test_batches_remain_separate_and_empty_is_not_success():
    data = distribution({"batches": [dict(pdf="a", pages=[1]), dict(pdf="a", pages=[1])]})
    assert len(data["batches"]) == 2
    assert all(b["coverage"][0]["successful"] == 0 for b in data["batches"])
    assert all(b["frequency"] == [] for b in data["batches"])
    assert "No observed clusters" in markdown(data)


def test_paired_gains_losses_failures_and_mismatches():
    rows = [
        dict(
            sample=i,
            pair=(i + 1) // 2,
            arm="baseline" if i % 2 else "hinted",
            pages=[1],
            perspective="p",
            view="v",
            status="reviewed",
            result={},
        )
        for i in range(1, 9)
    ]
    rows[5]["status"] = "failed"
    rows[7]["view"] = "different"
    issues = [
        dict(id="gain", page=1, samples=[2], verdict="refuted"),
        dict(id="loss", page=1, samples=[1, 3], verdict="supported"),
    ]
    data = distribution(
        dict(
            hint="<script>x</script>",
            focus="[click](https://x)",
            batches=[dict(pdf="<img>", pages=[1], samples=rows, issues=issues)],
        )
    )
    batch = data["batches"][0]
    assert batch["comparison"]["pairs"] == 2
    assert batch["issues"][0]["paired"] == dict(
        pairs=2, baseline_only=0, hinted_only=1, both=0, neither=1, delta_pp=50
    )
    assert batch["comparison"]["by_verdict"]["refuted"]["newly_surfaced"] == 1
    assert batch["comparison"]["by_verdict"]["supported"]["lost"] == 1
    text = markdown(data)
    assert "<script>" not in text and "[click]" not in text and "<img>" not in text
    assert "false positives" in text


def test_legacy_readings_use_batch_pages():
    data = distribution(
        dict(
            batches=[
                dict(
                    pdf="old",
                    pages=[1],
                    samples=[dict(sample=1, result={"findings": []})],
                    issues=[dict(page=1, samples=[1])],
                )
            ]
        )
    )
    issue = data["batches"][0]["issues"][0]
    assert (issue["k"], issue["n"], issue["kind"], issue["active"]) == (1, 1, "unknown", True)


def test_multiple_hints_share_baseline_without_cross_arm_pooling():
    rows = [
        dict(
            sample=i,
            pair=1,
            arm=arm,
            hint=hint,
            pages=[1],
            perspective="p",
            view="v",
            status="reviewed",
            result={},
        )
        for i, arm, hint in [(1, "baseline", None), (2, "hinted", "h1"), (3, "hinted", "h2")]
    ]
    data = distribution(
        dict(
            focuses=["f1", "f2"],
            hints=["h1", "h2"],
            batches=[
                dict(
                    focus="f1",
                    pdf="p",
                    pages=[1],
                    samples=rows,
                    issues=[
                        dict(id="a", problem="A < B", page=1, samples=[2], verdict="supported")
                    ],
                ),
                dict(focus="f2", pdf="p", pages=[1], samples=[], issues=[]),
            ],
        )
    )
    batch = data["batches"][0]
    assert data["focuses"] == ["f1", "f2"]
    assert batch["focus"] == "f1"
    assert [c["pairs"] for c in batch["comparisons"]] == [1, 1]
    assert [c["hinted_only"] for c in batch["issues"][0]["comparisons"]] == [1, 0]
    assert [c["neither"] for c in batch["issues"][0]["comparisons"]] == [0, 1]
    assert "paired" not in batch["issues"][0]
    text = markdown(data)
    assert "Focus: f2" in text and "Hint: h2" in text
    assert "A &#60; B" in text and "&#38;#60;" not in text
