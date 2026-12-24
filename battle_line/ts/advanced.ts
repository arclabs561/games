import { match, builtin } from "./match.ts";
import planner from "./players/planner.ts";
import sentinel from "./players/sentinel.ts";
const [name, mode, ...deals] = process.argv.slice(2);
if (mode !== "advanced" || (name !== "planner" && name !== "tactical"))
  throw Error("Expected planner or tactical in advanced mode");
const rival = name === "planner" ? planner : builtin("tactical");
for (const deal of deals) {
  const seed = Number(deal);
  let pair = "";
  for (const seat of [0, 1]) {
    const r = await match(seat ? [rival, sentinel] : [sentinel, rival], {
      seed,
      advanced: true,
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
