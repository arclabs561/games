"""Rebuild sampling diagnostics from completed P12 selection checkpoints."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.style
from matplotlib.figure import Figure

from pokemon.frontier_style import CREAM, GREEN, INK, ORANGE, PAPER, VIOLET
from pokemon.scale_audit import read_step


def diversity(counts):
    """Inverse Simpson diversity in equally frequent species equivalents."""
    total = sum(counts.values())
    return total * total / sum(n * n for n in counts.values()) if total else 0.0


def summarize(payloads):
    arms = {}
    opponents = Counter()
    trainers = Counter()
    steps = 0
    for payload in payloads:
        if payload.get("phase") != "selection":
            continue
        steps += 1
        for trainer, team in payload["panel"]:
            trainers[str(trainer)] += 1
            opponents.update(m["species"] for m in team)
        for name, data in payload["arms"].items():
            arm = arms.setdefault(
                name,
                dict(
                    status=Counter(),
                    reasons=Counter(),
                    origins=Counter(),
                    survived=0,
                    all_species=Counter(),
                    evaluated_species=Counter(),
                    all_empty=[0, 0, 0],
                    evaluated_empty=[0, 0, 0],
                    all_teams=0,
                    evaluated_teams=0,
                ),
            )
            for proposal in data["proposals"]:
                status = proposal["status"]
                if status not in ("rejected", "screened", "evaluated"):
                    raise ValueError("Unknown proposal status")
                arm["status"][status] += 1
                arm["origins"][proposal["origin"]] += 1
                if status == "rejected":
                    arm["reasons"][proposal["reason"]] += 1
                if proposal.get("survived", False):
                    if status != "evaluated":
                        raise ValueError("Unevaluated survivor")
                    arm["survived"] += 1
                team = proposal["team"]
                if team is None:
                    continue
                if len(team) != 4 or any(len(g) != 4 for g in team[:3]):
                    raise ValueError("Malformed proposal team")
                for stage in ("all", "evaluated") if status == "evaluated" else ("all",):
                    arm[stage + "_teams"] += 1
                    arm[stage + "_species"].update(g[0] for g in team[:3])
                    for i, gene in enumerate(team[:3]):
                        arm[stage + "_empty"][i] += gene[2] == ""
    for arm in arms.values():
        arm["effective_species"] = {
            stage: diversity(arm[stage + "_species"]) for stage in ("all", "evaluated")
        }
    return dict(
        selection_steps=steps,
        arms=arms,
        opponent_species=opponents,
        trainers=trainers,
        opponent_effective_species=diversity(opponents),
        definition="Counts include repeated proposals. All includes every recorded "
        "non-null proposal, before admission. Effective species is inverse Simpson "
        "diversity, not an independent sample size. Opponents count once per panel.",
    )


def render(data, path):
    """Draw counts with explicit populations and denominators."""
    with matplotlib.style.context("default"):
        fig = Figure(figsize=(13, 9), facecolor=CREAM, layout="constrained")
        axes = fig.subplots(2, 2)
        fig.suptitle("P12 • SAMPLING AUDIT", color=INK, weight="bold", fontsize=20)
        colors = [GREEN, VIOLET, ORANGE]
        for ax in axes.flat:
            ax.set_facecolor(PAPER)
            ax.tick_params(colors=INK)
            ax.spines[["top", "right"]].set_visible(False)
        names = list(data["arms"])
        ax = axes[0, 0]
        for i, status in enumerate(("rejected", "screened", "evaluated")):
            ax.bar(
                [n + i * 0.25 for n in range(len(names))],
                [data["arms"][n]["status"].get(status, 0) for n in names],
                width=0.25,
                label=status.capitalize(),
                color=colors[i],
            )
        ax.set_xticks([n + 0.25 for n in range(len(names))], names)
        ax.set_title("Proposal outcomes • repeated attempts included")
        ax.set_ylabel("Recorded proposals")
        ax.legend()
        ax = axes[0, 1]
        for i, stage in enumerate(("all", "evaluated")):
            ax.bar(
                [n + i * 0.35 for n in range(len(names))],
                [data["arms"][n]["effective_species"][stage] for n in names],
                width=0.35,
                label=stage.capitalize(),
                color=colors[i],
            )
        ax.set_xticks([n + 0.175 for n in range(len(names))], names)
        ax.set_title("Species diversity before and after admission")
        ax.set_ylabel("Equally frequent species equivalents")
        ax.legend()
        ax = axes[1, 0]
        for i, name in enumerate(names):
            arm = data["arms"][name]
            for stage, style in (("all", "--"), ("evaluated", "-")):
                count = arm[stage + "_teams"]
                if count:
                    ax.plot(
                        range(3),
                        [100 * n / count for n in arm[stage + "_empty"]],
                        style,
                        marker="o",
                        color=colors[i % 3],
                        label=f"{name} {stage} (n={count:,})",
                    )
        ax.set_xticks(range(3), ["Lead", "Second", "Third"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("Without held item (%)")
        ax.set_title("Item allocation • teams with recorded genomes")
        ax.legend(fontsize=8)
        ax = axes[1, 1]
        common = Counter(data["opponent_species"]).most_common(10)
        total = sum(data["opponent_species"].values())
        ax.barh(
            [n for n, _ in common][::-1], [100 * v / total for _, v in common][::-1], color=GREEN
        )
        ax.set_xlabel("Share of opponent member slots (%)")
        ax.set_title("Ten most frequent opponent species")
        fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.run / "checkpoints"
    last = json.loads((checkpoint / "latest.json").read_text())["step"]
    data = summarize(read_step(checkpoint, step) for step in range(1, last + 1))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sampling.json").write_text(json.dumps(data, indent=2) + "\n")
    render(data, args.out / "sampling.png")


if __name__ == "__main__":
    main()
