import type { Plugin } from "../types.ts";

/** Start with the tactical policy. Sample replies once opponents have a foothold. */
const cautious: Plugin =
  (seat) =>
  async ({ view, recommend }) => {
    const behind = view.flags.some((f) => f.owner === 1 - seat);
    return recommend(
      behind && view.phase === "play" ? "probabilistic" : "tactical",
    );
  };
export default cautious;
