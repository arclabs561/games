"use strict";
// Mistakes with the fields of a state that run without an error, as JSON lists of [line, field].
// `words`: a word field used as yes or no. Every word counts as true, "none" included.
// `unknown`: a field that `state.md` does not explain and the program does not make. It gives undefined, which turns scores into NaN.
// truths.js NODE_MODULES FILE
const fs = require("node:fs"), path = require("node:path"), acorn = require(path.join(process.argv[2], "acorn"));
const WORDS = new Set(["screen", "returns", "inflicts", "status"]), found = [], read = [];
// The guide's words, what the language itself offers, and then every name that the program gives a value.
const known = new Set(fs.readFileSync(path.join(__dirname, "state.md"), "utf8").match(/\w+/g));
for (const x of [Object, Array, String, Number, Boolean, Math, Map, Set, JSON, Function, RegExp]) for (const y of [x, x.prototype]) if (y) Object.getOwnPropertyNames(y).forEach(k => known.add(k));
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
  if (n.type === "MemberExpression" && !n.computed) read.push(n.property);
  if (n.type === "ObjectPattern") for (const p of n.properties) if (p.key && !p.computed) read.push(p.key);
  if (n.type === "ObjectExpression") for (const p of n.properties) if (p.key && !p.computed) known.add(p.key.name ?? String(p.key.value));
  if (n.type === "AssignmentExpression" && n.operator === "=" && n.left.type === "MemberExpression" && !n.left.computed) known.add(n.left.property.name);
  for (const v of Object.values(n)) for (const x of Array.isArray(v) ? v : [v]) if (x && typeof x.type === "string") walk(x);
}
walk(acorn.parse(fs.readFileSync(process.argv[3], "utf8"), {ecmaVersion: 2022, sourceType: "script", locations: true}));
const once = rows => [...new Set(rows.map(x => JSON.stringify(x)))].map(x => JSON.parse(x));
console.log(JSON.stringify({words: once(found), unknown: once(read.map(p => [p.loc.start.line, p.name ?? String(p.value)]).filter(([, k]) => !known.has(k)))}));
