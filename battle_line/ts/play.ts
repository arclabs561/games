import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { builtin, match } from "./match.ts";
import type { Plugin, PolicyName } from "./types.ts";

const names: readonly PolicyName[] = [
  "random",
  "greedy",
  "tactical",
  "probabilistic",
  "search",
  "learned",
];
async function load(name: string): Promise<Plugin> {
  if (name === "planner") return (await import("./players/planner.ts")).default;
  if (names.includes(name as PolicyName)) return builtin(name as PolicyName);
  const plugin = (await import(pathToFileURL(resolve(name)).href)).default;
  if (typeof plugin !== "function")
    throw TypeError("Expected a default player factory");
  return plugin;
}
const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    seed: { type: "string", default: "0" },
    budget: { type: "string", default: "8" },
    advanced: { type: "boolean" },
    "no-tactics": { type: "boolean" },
  },
});
const [a = "tactical", b = "greedy"] = positionals;
console.log(
  JSON.stringify(
    await match([await load(a), await load(b)], {
      seed: Number(values.seed),
      budget: Number(values.budget),
      advanced: !!values.advanced,
      tactics: !values["no-tactics"],
    }),
  ),
);
