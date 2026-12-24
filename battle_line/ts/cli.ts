import { pathToFileURL } from "node:url";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { builtin } from "./match.ts";
import type { Plugin, PolicyName } from "./types.ts";

const names: readonly PolicyName[] = [
  "random",
  "greedy",
  "short",
  "sweep",
  "witness",
  "tactical",
  "probabilistic",
  "search",
  "learned",
];
export async function load(name: string): Promise<Plugin> {
  if (name === "sentinel")
    return (await import("./players/sentinel.ts")).default;
  if (name === "planner") return (await import("./players/planner.ts")).default;
  if (names.includes(name as PolicyName)) return builtin(name as PolicyName);
  const plugin = (await import(pathToFileURL(resolve(name)).href)).default;
  if (typeof plugin !== "function")
    throw TypeError("Expected a default player factory");
  return plugin;
}
export function settings() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      turn: { type: "string" },
      json: { type: "boolean" },
      seed: { type: "string", default: "0" },
      budget: { type: "string", default: "8" },
      advanced: { type: "boolean" },
      "no-tactics": { type: "boolean" },
    },
  });
  const [
    a = values.advanced ? "tactical" : "planner",
    b = a === "planner" ? "tactical" : "greedy",
  ] = positionals;
  return {
    a,
    b,
    turn: Number(values.turn),
    json: !!values.json,
    options: {
      seed: Number(values.seed),
      budget: Number(values.budget),
      advanced: !!values.advanced,
      tactics: !values["no-tactics"],
    },
  };
}
