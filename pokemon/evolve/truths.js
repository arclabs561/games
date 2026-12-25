"use strict";
// Where does a program use a word field as yes or no? Every word counts as true, "none" included.
// truths.js NODE_MODULES FILE prints a JSON list of [line, field].
const fs = require("node:fs"), acorn = require(require("node:path").join(process.argv[2], "acorn"));
const WORDS = new Set(["screen", "returns", "inflicts", "status"]), found = [];
function test(n) {
  if (n?.type === "UnaryExpression" && n.operator === "!") return test(n.argument);
  if (n?.type === "LogicalExpression") return test(n.left), test(n.right);
  if (n?.type === "ChainExpression") n = n.expression;
  // `myScreens.status` is a real yes or no.
  if (n?.type === "MemberExpression" && !n.computed && WORDS.has(n.property.name) && !/Screens$/.test(n.object.property?.name || n.object.name || "")) found.push([n.loc.start.line, n.property.name]);
}
function walk(n) {
  if (["IfStatement", "ConditionalExpression", "WhileStatement", "ForStatement", "DoWhileStatement"].includes(n.type)) test(n.test);
  if (n.type === "LogicalExpression" && n.operator !== "??") test(n.left);
  if (n.type === "UnaryExpression" && n.operator === "!") test(n.argument);
  for (const v of Object.values(n)) for (const x of Array.isArray(v) ? v : [v]) if (x && typeof x.type === "string") walk(x);
}
walk(acorn.parse(fs.readFileSync(process.argv[3], "utf8"), {ecmaVersion: 2022, sourceType: "script", locations: true}));
console.log(JSON.stringify([...new Set(found.map(x => JSON.stringify(x)))].map(x => JSON.parse(x))));
