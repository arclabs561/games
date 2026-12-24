/** Replay both plugins to a decision. Report only the acting seat's perspective. */
import { Environment } from "./env.ts";
import { adjusted } from "./players/sentinel.ts";
import { evaluate } from "./players/planner.ts";
import type { Move } from "./types.ts";
import { load, settings } from "./cli.ts";

function describe(m: Move) {
  return [
    m.card,
    m.subject,
    m.source === -1 ? "" : `from ${m.source}`,
    m.target === -1 ? "" : `at ${m.target}`,
  ]
    .filter(Boolean)
    .join(" ");
}
const { a, b, options, turn, json } = settings();
if (!Number.isSafeInteger(turn) || turn < 1)
  throw Error("Supply --turn with a positive number");
const players = [(await load(a))(0), (await load(b))(1)] as const;
const env = new Environment();
try {
  let state = await env.reset(options);
  while (!state.done) {
    const d = env.decision(state);
    const v = d.view;
    const actual = await players[v.player](d);
    if (v.turn === turn && v.phase === "play") {
      const analysis = v.advanced ? await d.replies() : undefined;
      const plans = analysis ?? (await d.plans());
      const adjustedScores = analysis ? adjusted(v, analysis) : undefined;
      const scores = evaluate(v, plans);
      const ranked = scores
        .map((score, i) => ({ score, i }))
        .sort((x, y) => y.score - x.score);
      const top = ranked.slice(0, 3);
      if (!top.some((x) => x.i === actual))
        top.push(ranked.find((x) => x.i === actual)!);
      const pick = adjustedScores?.indexOf(Math.max(...adjustedScores));
      if (pick !== undefined && !top.some((x) => x.i === pick))
        top.push(ranked.find((x) => x.i === pick)!);
      if (json) {
        console.log(
          JSON.stringify({
            view: v,
            played: actual,
            planner: ranked[0]!.i,
            sentinel: pick,
            actions: d.moves.map((move, i) => {
              const result = plans.options[i]!;
              const reply = analysis?.options[i];
              return {
                move,
                plannerScore: scores[i],
                sentinelScore: adjustedScores?.[i],
                claims: result.claims,
                replies: result.replies,
                win: result.win,
                danger: result.danger,
                threat: reply?.threat,
                risks: reply?.risks,
                stoppers: reply?.stoppers,
                stop: reply?.stop,
              };
            }),
          }),
        );
        break;
      }
      console.log(`Turn ${turn}, P${v.player} · ${v.hand.join(" ")}`);
      console.table(
        v.flags.map((f, i) => ({
          flag: i,
          owner: f.owner < 0 ? "open" : "P" + f.owner,
          P0: f.sides[0].join(" "),
          P1: f.sides[1].join(" "),
          effects: f.environment.join(" "),
        })),
      );
      console.table(
        top.map(({ i, score }) => {
          const plan = plans.options[i]!;
          return {
            move: describe(d.moves[i]!),
            played: i === actual,
            planner: i === ranked[0]!.i,
            claims: plan.claims.join(" "),
            opposing: plan.replies.join(" "),
            ...(analysis
              ? {
                  sentinel: i === pick,
                  counters: analysis.options[i]!.risks.map(
                    (r) =>
                      `#${r.flag} ${(100 * r.chance).toFixed(1)}% ${r.cards.join("/")}`,
                  ).join(", "),
                  stopWin: analysis.options[i]!.threat
                    ? `${(100 * analysis.options[i]!.stop).toFixed(1)}%`
                    : "",
                }
              : {}),
            plannerScore: plan.win
              ? "win"
              : plan.danger
                ? "danger"
                : score.toFixed(2),
          };
        }),
      );
      break;
    }
    state = await env.step(actual);
  }
  if (state.done) throw Error(`Game ended before play on turn ${turn}`);
} finally {
  env.close();
}
