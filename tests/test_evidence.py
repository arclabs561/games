import pytest

from tools.evidence import CHECKS, check, complete, inventory


def test_missing_private_inputs_fail_before_launch(monkeypatch):
    monkeypatch.delenv("C13_LOGS", raising=False)
    monkeypatch.delenv("C13_ARCHIVE_REPO", raising=False)
    monkeypatch.setattr("tools.evidence.subprocess.run", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(ValueError, match="unset"):
        check(["c13"])
    assert inventory({})["c13"]["missing"] == ["C13_ARCHIVE_REPO", "C13_LOGS"]


@pytest.mark.parametrize(
    "body",
    [
        "",
        "<testcase><skipped/></testcase>",
        "<testcase><error/></testcase>",
        "<testcase><failure/></testcase>",
        "<testcase/><testcase/>",
    ],
)
def test_missing_skipped_or_failed_checks_are_not_success(tmp_path, body):
    report = tmp_path / "report.xml"
    report.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    with pytest.raises(ValueError):
        complete(report, 1)
    report.write_text("<testsuites><testsuite><testcase/></testsuite></testsuites>")
    complete(report, 1)


def test_registered_nodes_exist():
    from tools.evidence import ROOT

    for row in CHECKS.values():
        path, function = row["test"].split("::")
        assert f"def {function}(" in (ROOT / path).read_text()
