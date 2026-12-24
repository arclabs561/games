import type {
  Card,
  Decision,
  Option,
  Plans,
  Plugin,
  Position,
  View,
} from "../types.ts";

export interface Bid {
  mask: number;
  tactics: number;
  leaders: number;
  gain: number;
}

/** Exact maximum over the supplied bids. Skip is always legal. */
export function allocate(
  groups: readonly Bid[][],
  spent: number,
  allowance: number,
  leader: boolean,
): number {
  const memo = new Map<number, number>();
  function visit(
    i: number,
    used: number,
    left: number,
    hasLeader: boolean,
  ): number {
    if (i === groups.length) return 0;
    // Each card has a unique bit, so used fixes both remaining budgets.
    const key = i * 1024 + used;
    const saved = memo.get(key);
    if (saved !== undefined) return saved;
    let value = visit(i + 1, used, left, hasLeader);
    for (const b of groups[i]!) {
      if (
        used & b.mask ||
        b.tactics > left ||
        b.leaders + Number(hasLeader) > 1
      )
        continue;
      value = Math.max(
        value,
        b.gain +
          visit(
            i + 1,
            used | b.mask,
            left - b.tactics,
            hasLeader || b.leaders === 1,
          ),
      );
    }
    memo.set(key, value);
    return value;
  }
  return visit(0, spent, allowance, leader);
}

function shape(cards: readonly Card[], fog: boolean): number {
  const values = cards.map(
    (c) => Number(c.slice(1)) || (c === "Shields" ? 3 : 8),
  );
  const high = values.reduce((a, b) => a + b, 0);
  if (cards.length < 2 || fog) return high * 0.65;
  const suited = cards[0]![0] === cards[1]![0];
  const adjacent = Math.abs(values[0]! - values[1]!) <= 2;
  const pair = values[0] === values[1];
  return (
    high * 0.36 +
    (pair ? 10 : suited && adjacent ? 13 : suited ? 7 : adjacent ? 3 : 0)
  );
}

function position(f: Position) {
  const left = f.size - f.ours.length;
  const right = f.size - f.theirs.length;
  const [category, total] = f.ceiling;
  const danger =
    right === 0
      ? f.fog
        ? total
        : category * 8 + total * 0.4
      : shape(f.theirs, f.fog);
  const base =
    shape(f.ours, f.fog) * 0.44 - danger * 0.65 - 2 * f.theirs.length;
  const bids: Bid[] = [];
  for (const [mask, r, s, tactics, leaders] of f.finishes) {
    const better = r > category || (r === category && s > total);
    const tied = r === category && s === total;
    if (!right && !better) continue;
    const locked = better || (tied && left < right);
    let points = f.fog ? s * 1.3 : [0, 7, 15, 26, 36][r]! + s * 0.55;
    if (locked) points = 54;
    else if (right === 1 && !better && !tied) points *= 0.61;
    else if (right === 2 && category >= 3 && r <= 2) points *= 0.79;
    // A complete side has no further use for hand cards.
    const gain =
      points * (left === 0 ? 1 : left === 1 ? 0.79 : left === 2 ? 0.54 : 0.38) -
      shape(f.ours, f.fog) * 0.44;
    if (gain > 0) bids.push({ mask, tactics, leaders, gain });
  }
  return { base, bids };
}

export function evaluate(v: View, plans: Plans): number[] {
  const data = plans.table.map(position);
  const p = v.player;
  const weights = v.flags.map((_, i) => {
    let w = 1;
    for (let j = Math.max(0, i - 2); j <= Math.min(6, i); j++) {
      const row = v.flags.slice(j, j + 3);
      const ours = row.filter((x) => x.owner === p).length;
      const theirs = row.filter((x) => x.owner === 1 - p).length;
      if (!theirs) {
        const built = row.reduce(
          (a, f, jj) =>
            a + (j + jj === i || f.owner !== -1 ? 0 : f.sides[p].length),
          0,
        );
        w += [0.19, 0.67, 2.1][ours] ?? 0;
        w += 0.11 * built;
      }
      if (!ours) {
        const facing = row.reduce(
          (a, f, jj) =>
            a + (j + jj === i || f.owner !== -1 ? 0 : f.sides[1 - p]!.length),
          0,
        );
        w += [0, 0.41, 2.0][theirs] ?? 0;
        w += 0.05 * facing;
      }
    }
    return w;
  });
  function score(o: Option): number {
    if (o.win) return 1e6;
    let value = o.danger ? -1e5 : 0;
    const play = v.hand.find((_, k) => o.spent === 1 << k);
    if (play && !Number(play.slice(1))) {
      value -= o.allowance === 0 ? 11 : 4;
      if (play === "Traitor" || play === "Deserter") value -= 14;
      if (play === "Scout") value += 14;
    }
    const groups: Bid[][] = [];
    for (const [i, index] of o.line.entries()) {
      if (v.flags[i]!.owner !== -1) continue;
      const w = weights[i]!;
      if (o.claims.some((x) => x === i)) {
        value += w * (v.advanced ? 58 : 66);
        continue;
      }
      if (o.replies.some((x) => x === i)) {
        value -= w * 62;
        continue;
      }
      const { base, bids } = data[index]!;
      value += w * base;
      if (bids.length)
        groups.push(bids.map((b) => ({ ...b, gain: w * b.gain })));
    }
    return value + allocate(groups, o.spent, o.allowance, o.leader);
  }
  return plans.options.map(score);
}

export async function decide(d: Decision) {
  if (d.moves.length === 1 || d.view.phase === "claim") return 0;
  if (d.view.phase === "draw") {
    const v = d.view;
    const held = v.hand.filter((c) => !Number(c.slice(1)));
    if (
      v.played[v.player] <= v.played[1 - v.player]! &&
      held.length === 1 &&
      ["Mud", "Fog", "Redeploy", "Scout"].includes(held[0]!)
    )
      return d.moves.findIndex((m) => m.card === "tactic");
  }
  if (d.view.phase !== "play") return d.recommend("tactical");
  const plans = await d.plans();
  const scores = evaluate(d.view, plans);
  return scores.indexOf(Math.max(...scores));
}
const planner: Plugin = () => decide;
export default planner;
