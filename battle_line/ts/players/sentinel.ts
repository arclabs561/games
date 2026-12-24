import type {
  Card,
  Decision,
  Plugin,
  ReplyPlans,
  View,
  ReplyPosition,
} from "../types.ts";
import { decide as planner, evaluate } from "./planner.ts";

const isTroop = (c: Card) => Number.isFinite(Number(c.slice(1)));
const guard = (c: Card) => c === "Traitor" || c === "Deserter" || c === "Mud";

/** They move next. A tie hurts us only when our side is still unfinished. */
export function exposure(
  f: ReplyPosition,
  spent: number,
  allowance: number,
  leader: boolean,
) {
  if (!f.last.length) return 0;
  let best = -1;
  for (const [mask, r, s, t, l] of f.finishes) {
    if (mask & spent || t > allowance || l + Number(leader) > 1) continue;
    best = Math.max(best, 50 * r + s);
  }
  // No complete hand plan. This midpoint is a score heuristic only.
  if (best < 0) return 0.5;
  let risk = 0;
  for (const [r, s, chance] of f.last) {
    const value = r * 50 + s;
    if (value < best || (value === best && f.ours.length === f.size)) break;
    risk = chance;
  }
  return risk;
}

/** Preserve the original planner as a control. Reprice exposed formations. */
export function adjusted(v: View, plans: ReplyPlans) {
  const initial = evaluate(v, plans);
  const p = v.player,
    q = p === 0 ? 1 : 0;
  // Double the penalty for conceding a potential winning flag.
  const importance = v.flags.map((_, j) => {
    const rows = v.flags
      .slice(0, 7)
      .map((_, k) => (k <= j && j < k + 3 ? v.flags.slice(k, k + 3) : []));
    return v.flags.filter((x) => x.owner === q).length === 4 ||
      rows.some((row) => row.filter((x) => x.owner === q).length === 2)
      ? 2
      : 1;
  });
  return plans.options.map((o, i) => {
    if (o.danger) return initial[i]!;
    if (o.threat && o.stop === 0) return 1e6;
    let value = initial[i]!;
    if (o.threat) value += 350 * (1 - o.stop);
    for (const r of o.risks) value += 16 - 47 * r.chance;
    const played = v.hand.find((_, k) => o.spent === 1 << k);
    if (played && !isTroop(played)) {
      if (o.allowance === 0) value -= 10;
      if (guard(played) && v.turn < 24) value -= 12;
    }
    for (const [j, id] of o.line.entries()) {
      if (
        v.flags[j]!.owner !== -1 ||
        o.claims.some((x) => x === j) ||
        o.replies.some((x) => x === j)
      )
        continue;
      const f = plans.table[id]!;
      const left = f.size - f.ours.length,
        right = f.size - f.theirs.length;
      const weight = importance[j]!;
      if (right === 1)
        value -= weight * 29 * exposure(f, o.spent, o.allowance, o.leader);
      if (left === 0 && right > 0) {
        const [, r, s] = f.finishes[0]!;
        if (!f.fog) {
          // A low flush can be beaten by a second flush or any triple.
          if (right >= 2 && r < 3) value -= 16;
          if (r >= 3) value += 5;
          if (r === 2 && s < 16) value -= 6;
        }
      }
      if (!right && left > 0) value -= weight * 10;
    }
    return value;
  });
}

export async function choose(d: Decision) {
  const v = d.view;
  if (!v.advanced || d.moves.length === 1) return planner(d);
  if (v.phase === "draw" || v.phase === "scout") {
    const tactics = v.hand.filter((c) => !isTroop(c));
    if (!v.tops[1].length && tactics.length < 2 && !tactics.some(guard))
      return d.moves.findIndex((m) => m.card === "tactic");
  }
  if (v.phase !== "play") return planner(d);
  const scores = adjusted(v, await d.replies());
  return scores.indexOf(Math.max(...scores));
}
const sentinel: Plugin = () => choose;
export default sentinel;
