"""Regenerate the local gallery from recorded data without running battles."""

import argparse
import base64
import hashlib
import json
import subprocess
import sys
from functools import cache as memoize
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.style

from pokemon import (
    dome_figures,
    edit_budget,
    figure_book,
    frontier_examples,
    gallery_login,
    move_gallery,
    national_review,
    p18_results,
    p21_publish,
    p30,
    p32_review,
    p61_trace,
    p86,
    paper_publish,
    reader,
    scale_alternates,
    scale_audit_plot,
    scale_branches,
    scale_choices,
    scale_funnel,
    scale_neighbors,
    scale_pick_plot,
    scale_plot,
    scale_policy_audit,
    scale_pressure,
    scale_radar,
    scale_review,
    scale_tree,
    scale_variety,
    selection_readings,
    singles_report,
    strategy_compare,
    tower_probe_report,
    tower_report,
    tower_results,
    tower_story,
    trio_guide,
    trio_space,
    width_report,
)
from pokemon.overnight import Box, revision
from pokemon.scale_audit import verify
from pokemon.scale_coverage import digest
from pokemon.tower_play import banner

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIXED = ("neighbors", "alternates", "funnel")
LEGACY = (
    "tower",
    "dome",
    "width",
    "singles",
    "duel",
    "dome-audit",
    "dome-scout",
    "p11-selection-audit",
)


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    scale_review.publish(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def fixed_inputs(base):
    return {
        f.name: digest(f.read_bytes())
        for f in [
            base / "scale-run/manifest.json",
            base / "scale/benchmark.json",
            *(RESULTS / (name + ".json") for name in LEGACY),
        ]
    }


def receipt_chain(run, steps):
    chain = hashlib.sha256()
    for step in range(1, steps + 1):
        data = (run / "checkpoints" / f"{step:012}" / "receipt.json").read_bytes()
        verify(json.loads(data)["step"] == step, "checkpoint sequence")
        chain.update(hashlib.sha256(data).digest())
    return chain.hexdigest()


def historical(base, output, art):
    def data(name):
        return load(RESULTS / f"{name}.json")

    with matplotlib.style.context("default"):
        save = scale_review.save
        dome = data("dome")
        checks = dome_figures.diagnostics(dome)
        for name, plot in (("fitness", dome_figures.fitness), ("scouting", dome_figures.scouting)):
            save(plot(dome, checks), output / f"{name}.png")
        save(width_report.plot(data("width")), output / "width.png")
        save(tower_report.overview(data("tower")), output / "tower.png")
        save(tower_report.inspection(data("dome-scout"), data("dome-audit")), output / "audit.png")
        for name in ("duel", "singles"):
            save(singles_report.plot(data(name), art, name == "duel"), output / f"{name}.png")
        save(scale_plot.draw(load(base / "scale/benchmark.json")), output / "emerald-speed.png")
        save(
            scale_audit_plot.draw(
                data("p11-selection-audit"), (base / "scale-run.log").read_text()
            ),
            output / "emerald-audit.png",
        )


def prefix_digest(path, count):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for _ in range(count):
            line = stream.readline()
            verify(line.endswith(b"\n"), "incomplete journal prefix")
            result.update(line)
    return result.hexdigest()


def evolution_data():
    study = load(RESULTS / "p61.json")
    trace = p61_trace.trace(study)
    tower = load(RESULTS / "p64.json")
    verify(tower["policies"] == [r["winners"] for r in study["rows"]], "Tower policy drift")
    verify(
        [t["team"] for t in tower["teams"]]
        == [t["team"] for t in load(RESULTS / "p62.json")["teams"]],
        "Tower roster drift",
    )
    repeat = load(RESULTS / "p65.json")
    return dict(
        study=study,
        repeats=[dict(winners=r["winners"], test=r["test"]) for r in repeat["rows"]],
        trace=trace,
        tower=tower,
        code=(HERE / "p61_worker.js").read_text(),
        replication=repeat["summary"],
        probe=dict(summary=load(RESULTS / "p59.json")["summary"]),
        deep=dict(summary=load(RESULTS / "p63.json")["summary"]),
        value=load(RESULTS / "p60.json"),
    )


def picture(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def confirmation_opponents(root):
    from pokemon.emerald_probe import schedule
    from pokemon.emerald_streak import Streak

    tower = Streak(root)
    return [
        [
            [b["trainer"], [m["species"] for m in b["rival"]]]
            for b in schedule(tower, f"P71-test-{i}", 70, True)
        ]
        for i in range(12)
    ]


def portable_studies(root):
    finalists = load(RESULTS / "p75.json")
    mating = load(RESULTS / "p76.json")
    adaptive = load(RESULTS / "p77.json")
    coverage = trio_space.coverage(finalists, mating, load(RESULTS / "width.json"), adaptive)
    return {
        "guide": p86.guide(),
        "challengers": dict(
            load(RESULTS / "p49.json"),
            aggregate=load(RESULTS / "frontier-synthesis.json")["aggregate"],
            paths=load(RESULTS / "p50.json"),
        ),
        "selection": dict(
            load(RESULTS / "p79.json"),
            frameworks=load(RESULTS / "p79-frameworks.json"),
            power=load(RESULTS / "p79-power.json"),
            banner=banner(),
        ),
        "mating": dict(
            mating,
            **({"breadth": load(RESULTS / "p98.json")} if (RESULTS / "p98.json").is_file() else {}),
            trace=load(RESULTS / "p98-trace.json"),
            players=load(RESULTS / "p100.json"),
            p101=load(RESULTS / "p101.json"),
            methods=strategy_compare.panel(RESULTS),
            edits=load(RESULTS / "p114-options.json"),
            proposals=load(RESULTS / "p117.json")["rows"],
            families=load(RESULTS / "p104-family.json"),
            unique=load(RESULTS / "p107-unique.json"),
            **{f"p{i}": load(RESULTS / f"p{i}.json") for i in range(102, 109)},
            coverage=coverage,
            adaptive=adaptive,
            transmission=load(RESULTS / "p76-transmission.json"),
            replication=load(RESULTS / "p78.json"),
            banner=banner(),
        ),
        "finalists": dict(
            finalists,
            curve=edit_budget.curve(finalists),
            coverage=coverage["screen"],
            banner=banner(),
        ),
        "layers": dict(load(RESULTS / "p74.json"), banner=banner()),
        "refinement": dict(
            player=load(RESULTS / "p70.json"),
            search=load(RESULTS / "p71.json"),
            opponents=confirmation_opponents(root),
            width=load(RESULTS / "p73.json"),
            banner=banner(),
        ),
        "builds": dict(load(RESULTS / "p69.json"), banner=banner()),
        "landscape": dict(
            tower=load(RESULTS / "p67.json"),
            singles=load(RESULTS / "p66.json"),
            models=load(RESULTS / "p68.json"),
            banner=banner(),
        ),
        "evolution": evolution_data(),
        "optimizer": dict(
            first=load(RESULTS / "p53.json"),
            second=load(RESULTS / "p54.json"),
            replay=load(RESULTS / "p55.json"),
            players=load(RESULTS / "p56.json"),
            risk=load(RESULTS / "p57.json"),
            ranks=load(RESULTS / "p56-ranks.json"),
            learning=load(RESULTS / "p58.json"),
            coverage=load(RESULTS / "p58-audit.json"),
            playerCode=(HERE / "generation_policy_v2.js").read_text(),
        ),
        "decisions": dict(
            frontier_examples.gallery(),
            symbols=picture(Path(root) / "graphics/frontier_pass/medals.png"),
        ),
        "moves": move_gallery.gallery(root),
        "story": tower_story.story(),
        "audit": load(RESULTS / "scout-example.json"),
    }


def render_studies(out, studies, images, *, guide_url=None):
    extras = []
    for name, study in studies.items():
        raw = json.dumps(study, separators=(",", ":"), allow_nan=False)
        body = json.dumps(
            dict(study, images=dict(sorted(images.items())) if name != "moves" else {}),
            separators=(",", ":"),
            allow_nan=False,
        ).replace("<", r"\u003c")
        template = (HERE / (name + ".html")).read_text()
        if name == "mating":
            for fragment in ("methods", "genome", "p102", "p106", "p101"):
                marker = f"<!-- {fragment.upper()} -->"
                verify(template.count(marker) == 1, "Missing reader location")
                template = template.replace(marker, (HERE / f"{fragment}_view.html").read_text())
        if name in {
            "builds",
            "landscape",
            "refinement",
            "layers",
            "finalists",
            "mating",
            "selection",
        }:
            css = (HERE / "gallery_density.css").read_text()
            template = template.replace("</style>", css + "</style>", 1)
        token = "__P24__" if name == "challenge" else "__DATA__"
        verify(template.count(token) == 1, "Missing study data")
        for suffix, content in [(".json", raw), (".html", template.replace(token, body))]:
            path = out / (name + suffix)
            scale_review.publish(path, content)
            extras.append(path)
    if "moves" in studies:
        extras.extend(
            trio_guide.publish(out, images, studies["moves"]["moves"], guide_url=guide_url)
        )
    return extras


def publish(base, root, rebuild=False, limit=None, *, site=None):
    run = base / "scale-run"
    out = base / "plot-review"
    out.mkdir(exist_ok=True)
    pointer = load(run / "checkpoints/latest.json")
    verify(
        pointer["receipt_sha256"]
        == digest((run / "checkpoints" / f"{pointer['step']:012}" / "receipt.json").read_bytes()),
        "checkpoint pointer",
    )
    last_seed, last_gen = max(scale_review.history(run / "races.jsonl"))
    step = min(20000, pointer["step"], (last_seed - 1) * 1000 + last_gen)
    if limit is not None:
        verify(limit <= step, "incomplete selection prefix")
        step = limit
    verify(step >= 3000, "three seeds required")
    art = base / "emerald-art"
    code = {
        p.name: digest(p.read_bytes())
        for p in sorted(HERE.iterdir())
        if p.suffix in {".py", ".html", ".js", ".css", ".typ"}
        or p.match("expert_*.json")
        or p.name == "trio_notes.json"
    }
    inputs = fixed_inputs(base)
    cache = out / "fixed-inputs.json"
    if not rebuild:
        saved = load(cache)
        verify(
            saved["inputs"] == inputs and saved["prefix"] == receipt_chain(run, 3000),
            "fixed inputs changed, rebuild required",
        )
        for name, h in saved["outputs"].items():
            verify(
                digest((out / name).read_bytes()) == h, "derived input changed, rebuild required"
            )
        for name, h in saved["code"].items():
            verify(code.get(name) == h, "audit implementation changed, rebuild required")
    coverage = base / "coverage"
    with TemporaryDirectory(dir=out) as temp:
        destination = Path(temp) if rebuild else coverage
        for module, extras in (
            ("scale_coverage", []),
            ("scale_variables", ["--root", root, "--art", art]),
        ):
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-m",
                    "pokemon." + module,
                    "--run",
                    run,
                    "--out",
                    destination,
                    "--steps",
                    str(step),
                    *extras,
                ],
                check=True,
            )
        if rebuild:
            coverage.mkdir(exist_ok=True)
            for path in destination.iterdir():
                path.replace(coverage / path.name)
    if rebuild:
        report = scale_funnel.audit(run)
        verify(report == load(RESULTS / "p11-funnel.json"), "funnel disagrees with recorded result")
        write(out / "funnel.json", report)
        write(out / "alternates.json", scale_alternates.audit(run, root))
        write(
            out / "neighbors.json",
            scale_neighbors.analyze(scale_neighbors.read_cache(run, coverage), Box(root, True)),
        )
        if step >= 4000:
            verify(
                scale_pressure.audit(run) == load(RESULTS / "p11-pressure.json"),
                "Review 02 mismatch",
            )
        if step >= 5000:
            verify(
                scale_policy_audit.audit(run, root) == load(RESULTS / "p11-player-audit.json"),
                "Player audit mismatch",
            )
            verify(
                scale_radar.audit(Box(root, True), run, art)
                == load(RESULTS / "p11-training-audit.json"),
                "Training audit mismatch",
            )
        fixed_code = {
            n: code[n]
            for n in (
                "scale_alternates.py",
                "scale_neighbors.py",
                "scale_funnel.py",
                "scale_variables.py",
                "scale_coverage.py",
                "scale_audit.py",
                "overnight.py",
                "stat_goals.py",
            )
        }
        write(
            cache,
            dict(
                inputs=inputs,
                prefix=receipt_chain(run, 3000),
                code=fixed_code,
                outputs={k + ".json": digest((out / (k + ".json")).read_bytes()) for k in FIXED},
            ),
        )
    outputs = out / "history"
    outputs.mkdir(exist_ok=True)
    historical(base, outputs, art)
    scale_review.publish(out / "review-03.md", (RESULTS / "review-03.md").read_text())
    scale_tree.publish_tree(run, step, out / "winners.html")
    final = (
        step == 20000
        and (run / "results.json").exists()
        and load(run / "progress.json")["status"] == "completed"
    )
    winners = scale_tree.read_winners(run, step)
    variety = scale_variety.summarize(*scale_variety.load(run, coverage), step, winners)
    variety["mating"] = scale_variety.sibling_audit(run, step)
    write(out / "variety.json", variety)

    # The radar file prepared during build supplies the exact stats for these entries.
    @memoize
    def selection():
        return scale_choices.dataset(base, step)

    supplements = []

    def archive(rounds):
        sheets = figure_book.collect(out, rounds, winners, selection())
        plates, files = figure_book.render(out, sheets)
        supplements.extend(files)
        supplements.append(figure_book.identity_page(out, plates, selection()["portraits"]))
        archive_plates = {k: v for k, v in plates.items() if not k.startswith("D")}
        return selection_readings.series(out, rounds, winners, selection()), archive_plates

    scale_review.build(
        base,
        root,
        step,
        page_name="plots.html" if final else "index.html",
        archive=archive if final else None,
    )
    with matplotlib.style.context("default"):
        scale_review.save(scale_variety.mating_plot(variety["mating"]), out / f"mating-{step}.png")
    with matplotlib.style.context("default"):
        scale_review.save(tower_probe_report.plot(load(RESULTS / "p14.json"), art), out / "p14.png")
    data = selection()
    with matplotlib.style.context("default"):
        scale_review.save(
            scale_variety.draw(variety, art, load(RESULTS / "width.json")["details"]),
            out / f"variety-{step}.png",
        )
        scale_review.save(scale_variety.narrowing(variety), out / f"convergence-{step}.png")
        scale_review.save(
            scale_pick_plot.draw(data, art, load(RESULTS / "width.json")["details"]),
            out / f"leads-{step}.png",
        )
        scale_review.save(
            scale_branches.draw(winners, art),
            out / f"branches-{step}.png",
        )
    choices = json.dumps(data, separators=(",", ":"))
    template = (HERE / "choice_view.html").read_text()
    scale_review.publish(
        out / "choices.html", template.replace("CHOICE_DATA", choices.replace("<", r"\u003c"))
    )
    extras = []
    if final:
        report = tower_results.report(base, root)
        report["portraits"] = data["portraits"]
        body = json.dumps(report, separators=(",", ":"), allow_nan=False)
        view = (HERE / "tower_results.html").read_text()
        verify(view.count("__RESULTS__") == 1, "Invalid dashboard template")
        scale_review.publish(out / "validation.json", body + "\n")
        scale_review.publish(
            out / "validation.html", view.replace("__RESULTS__", body.replace("<", r"\u003c"))
        )
        raw = (RESULTS / "p16.json").read_text()
        scale_review.publish(out / "national.json", raw)
        scale_review.publish(out / "national.html", national_review.render(json.loads(raw), root))
        search_data, search_html = p18_results.render(root)
        scale_review.publish(out / "p18.json", search_data)
        scale_review.publish(out / "p18.html", search_html)
        scale_review.publish(out / "learning.html", (HERE / "learning.html").read_text())
        extras = [
            out / "learning.html",
            out / "p18.json",
            out / "p18.html",
            out / "validation.json",
            out / "plots.html",
            out / "national.json",
            out / "national.html",
        ]
        images = national_review.portraits(root)
        confirmation = load(RESULTS / "p28.json")
        challenge = load(RESULTS / "p24.json")
        verify(
            confirmation["teams"] == [challenge["teams"][i] for i in (0, challenge["nominee"], 3)],
            "Confirmation entrants",
        )
        verify(
            challenge["teams"][challenge["nominee"]] == challenge["teams"][0][::-1],
            "Order comparison",
        )
        forecast = load(RESULTS / "p30.json")
        studies = {
            **portable_studies(root),
            "retest": dict(
                load(RESULTS / "p40.json"),
                earlier=load(RESULTS / "p39.json")["thresholds"],
                originalShares=[r["shares"] for r in load(RESULTS / "p39.json")["leads"]],
            ),
            "scout": dict(load(RESULTS / "p38.json"), replays=load(RESULTS / "p39.json")),
            "picks": dict(
                load(RESULTS / "p35.json"),
                disagreement=load(RESULTS / "p36.json"),
                repeat=load(RESULTS / "p37.json"),
            ),
            "rings": p32_review.gallery(),
            "next": load(RESULTS / "p31.json"),
            "challenge": dict(challenge, confirmation=confirmation),
            "wiggle": dict(
                natures=load(RESULTS / "p25.json"),
                moves=load(RESULTS / "p27.json"),
                pairs=load(RESULTS / "p29.json"),
                forecast=forecast,
                errors=p30.errors(forecast["rows"]),
            ),
            "doubles": load(RESULTS / "p26.json"),
        }
        practice = gallery_login.STORE / "practice.json"
        guide_url = None
        if site is not None and practice.is_file():
            guide_url = load(practice)["origin"] + "/pokemon/trios.html"
        extras.extend(render_studies(out, studies, images, guide_url=guide_url))
    training_report = p21_publish.available(base)
    if training_report is not None:
        training_raw, training_html = p21_publish.render(training_report, root)
        scale_review.publish(out / "training.json", training_raw)
        scale_review.publish(out / "training.html", training_html)
        extras.extend([out / "training.json", out / "training.html"])
    # A full gallery refresh retains only explicitly published library files.
    previous = out / "source.json"
    if site is not None:
        if not final:
            raise ValueError("Paper integration requires final results")
        for name, body in paper_publish.editions(site).items():
            path = base / name
            gallery_login.atomic(path, body)
            extras.append(path)
    elif previous.is_file():
        for name, h in load(previous)["outputs"].items():
            if name.startswith("plot-review/papers/") and base / name not in supplements + extras:
                path = base / name
                verify(
                    path.parent == out / "papers"
                    and path.resolve() == path
                    and digest(path.read_bytes()) == h,
                    "paper publication changed",
                )
                extras.append(path)
    files = [
        *supplements,
        *extras,
        *outputs.glob("*.png"),
        *(
            coverage / n
            for n in (
                "coverage.png",
                "discovery.png",
                "variables.png",
                "variables.html",
                "frequency.png",
                "variables.csv",
                "history.csv",
                "species.csv",
                "variables.json",
            )
        ),
        *(
            out / n
            for n in (
                "review-03.md",
                "radar.json",
                "radar.html",
                "policy.png",
                f"radar-0-{step}.png",
                f"radar-1-{step}.png",
                f"speed-{step}.png",
                "pressure.json",
                "neighbors.html",
                "winners.html",
                "choices.html",
                "variety.json",
                "p14.png",
                f"mating-{step}.png",
                f"variety-{step}.png",
                f"convergence-{step}.png",
                f"leads-{step}.png",
                f"branches-{step}.png",
                "alternates.png",
                "radius.png",
                "funnel.png",
                "validation.html" if final else "index.html",
                f"paired-{step}.png",
                f"team-{step}.png",
            )
        ),
    ]
    if final:
        reader.finish(out, files, images)
        figure_book.verify_links(out, files)
    receipt = dict(
        step=step,
        study_11_selection_only=not final,
        validation_inputs=(
            {name: digest((run / name).read_bytes()) for name in ("results.json", "finalists.json")}
            if final
            else {}
        ),
        plot_keys_sha256=digest((HERE / "plot_keys.json").read_bytes()),
        race_log_sha256=prefix_digest(run / "races.jsonl", step * 2),
        timing_log_sha256=prefix_digest(base / "scale-run.log", 1401),
        emerald_revision=revision(root),
        portraits_sha256={p.name: digest(p.read_bytes()) for p in sorted(art.glob("*.png"))},
        simulation_revision=load(run / "manifest.json")["revision"],
        analysis_revision=revision(HERE),
        analysis_files=code,
        review_inputs={
            name: digest((RESULTS / name).read_bytes())
            for name in (
                "p80.json",
                "p48.json",
                "p81-screen.json.gz",
                "p83-inputs.npz",
                "p83.json",
                "p84.json",
                "p85.json",
                "p87.json",
                "p87-inputs.npz",
                "p90-summary.json",
                "p92-summary.json",
                "p93-summary.json",
                "p14.json",
                "dome-summary.json",
                "width-summary.json",
                "p11-winning-sets.json.gz",
                "p11-player-audit.json",
                "p11-training-audit.json",
                "width.json",
                "p11-pressure.json",
            )
            + (
                (
                    "p98.json",
                    "p98-trace.json",
                    "p104-family.json",
                    "p107-unique.json",
                    *strategy_compare.FILES,
                    "p114-options.json",
                    *(f"p{i}.json" for i in range(100, 109)),
                )
                if final
                else ()
            )
        },
        checkpoint_receipts_sha256=receipt_chain(run, 20140 if final else step),
        historical=load(cache),
        outputs={str(p.relative_to(base)): digest(p.read_bytes()) for p in files},
        panels={
            **(
                {"Final validation": "20 matched seeds, 7 conditions, steps 20001–20140"}
                if final
                else {}
            ),
            "R2": "Fixed study snapshot, steps 1–4000, lead swaps 1–3000",
            "T1–T3": step,
            "T4 and R3": "Fixed audit of first 5,000 paired generations",
            "S1": f"steps {max(step - 99, (step - 1) // 1000 * 1000 + 1)}–{step}",
            "S2 and N1–N2": "steps 1–3000",
            "S3": step,
            "M1": "Fixed P14 paired moveset and streak audit",
            "S9": f"matched siblings across {step // 1000} complete seeds",
            "S7": f"selection steps 1–{step}",
            "S8": f"first and last 100 races per arm in {step // 1000} completed seeds",
            "S5–S6": f"selection steps 1–{step}",
            "Build ranks": f"selection steps 1–{step}",
            "Winner tree": f"selection steps 1–{step}",
            "S4": "steps 1–1400 and recorded elapsed times",
            "E1–E4": f"steps 1–{step}",
            "P1": "scale/benchmark.json",
            "H1–H7": "width, tower, dome, dome-audit, dome-scout, duel and singles JSON",
        },
    )
    write(out / f"source-{step}.json", receipt)
    write(out / "source.json", receipt)
    synced = gallery_login.sync(base)
    if site is not None and not synced:
        raise RuntimeError("No registered gallery")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--portable",
        action="store_true",
        help="Render the tracked walkthrough, audit and moves without local run archives",
    )
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--steps", type=int, help="Freeze at a completed selection checkpoint")
    args = p.parse_args()
    if args.portable:
        args.folder.mkdir(parents=True, exist_ok=True)
        images = national_review.portraits(args.root)
        studies = portable_studies(args.root)
        # The portable copy only offers destinations present without private logs.
        available = set(studies) | {"plots", "studies", "index", "identity", "trios"}
        for group in studies["guide"]["groups"]:
            for question in group["questions"]:
                url = question.get("link", "").split("#")[0]
                if url and Path(url).stem not in available:
                    question.pop("link")
        pages = render_studies(args.folder, studies, images)
        advice = json.dumps(dict(advice=scale_review.advice_panel(args.root))).replace(
            "<", r"\u003c"
        )
        lead = args.folder / "plots.html"
        scale_review.publish(
            lead,
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            "<title>Should your fastest Pokémon go first?</title></head><body><main>"
            "<h1>Should your fastest Pokémon go first?</h1>"
            + (HERE / "lead_advice.html").read_text()
            + '<script type="application/json" id="state">'
            + advice
            + "</script>"
            + figure_book.portable(args.folder.resolve(), images)
            + "</main></body></html>",
        )
        pages.extend([lead, args.folder / "identity.html"])
        reader.finish(args.folder, pages, images, portable=True)
    else:
        publish(args.folder.resolve(), args.root, args.rebuild, args.steps)
