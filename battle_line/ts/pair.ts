import { match, builtin } from "./match.ts";
import planner from "./players/planner.ts";
import type { PolicyName } from "./types.ts";

const [opponent, mode, ...deals] = process.argv.slice(2);
if (
  !["tactical", "search"].includes(opponent ?? "") ||
  !["standard", "advanced"].includes(mode ?? "")
)
  throw Error("Expected opponent and mode");
const rival = builtin(opponent as PolicyName);
for (const deal of deals) {
  const seed = Number(deal);
  let pair = "";
  for (const seat of [0, 1]) {
    const r = await match(seat ? [rival, planner] : [planner, rival], {
      seed,
      advanced: mode === "advanced",
    });
    pair +=
      r.reason === "stall"
        ? "S"
        : r.reason === "limit"
          ? "T"
          : r.winner === seat
            ? "W"
            : "L";
  }
  console.log(seed, pair);
}
