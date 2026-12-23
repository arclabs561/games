import type { Plugin } from "../types.ts";

/** Prefer contested flags near our line. Take forced wins and block public threats first. */
const pressure: Plugin = (seat) => async (decision) => {
  const { view, moves } = decision;
  if (moves.length === 1 || view.phase === "claim") return 0;
  if (view.phase !== "play") return decision.recommend("tactical");
  const forecasts = await decision.preview();
  const win = forecasts.findIndex((f) => f.win);
  if (win >= 0) return win;

  let choice = 0,
    high = -Infinity;
  for (const [i, m] of moves.entries()) {
    const f = forecasts[i]!;
    const flag = m.target === -1 ? undefined : view.flags[m.target];
    const adjacent = [view.flags[m.target - 1], view.flags[m.target + 1]];
    let score =
      50 * (f.claims.length - f.replies.length) - (f.danger ? 1000 : 0);
    if (flag) {
      score += adjacent.filter((x) => x?.owner === seat).length * 4;
      score +=
        flag.sides[seat].length * 3 + flag.sides[seat === 0 ? 1 : 0].length;
      score += 4 - Math.abs(4 - m.target);
    }
    if (m.card === "pass") score -= 10;
    if (m.card === "Traitor") score += 6;
    if (score > high) {
      high = score;
      choice = i;
    }
  }
  return choice;
};
export default pressure;
