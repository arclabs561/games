"use strict";
// How a program that a language model wrote rates the actions itself. Nearly all of them keep the best so far in a loop: if (v > best) { best = v; at = k; }, or
// both in one object. Each such place is made to tell what it compares, and for which action. The choices stay the same, as nothing else changes.
const fs = require("node:fs"), {load} = require("./view");
const acorn = () => require("node:module").createRequire(process.argv[2] + "/")("acorn");
// `load` hears only of `v`, `k` and `top`, the names that programs from trees use, so what is compared is given these names in a block of its own.
const told = (place, value) => `{ const $k = ${place}, $v = ${value}; { const k = $k, v = $v, top = v; if (v > top) { } } }`;

function marked(code) {
  const marks = [], text = n => code.slice(n.start, n.end);
  const compared = t => t.type === "LogicalExpression" ? compared(t.left) || compared(t.right) : t.type === "BinaryExpression" && /^[<>]=?$/.test(t.operator) ? (t.operator[0] === ">" ? [t.left, t.right] : [t.right, t.left]) : null;
  const visit = (n, loops) => {
    if (Array.isArray(n)) return n.forEach(x => visit(x, loops));
    if (typeof n?.type !== "string") return;
    // The names that count: those of a loop, or of a function that is called for each action.
    if (n.type === "ForStatement") loops = [...loops, ...(n.init?.declarations || []).map(d => d.id.name)];
    if (n.type === "CallExpression" && n.callee.property?.name === "forEach" && n.arguments[0]?.params?.[1]) loops = [...loops, n.arguments[0].params[1].name];
    if (n.type === "IfStatement") {
      const [value, best] = compared(n.test) || [], sets = [];
      const find = x => { if (x?.type === "BlockStatement") x.body.forEach(find); else if (x?.type === "ExpressionStatement") find(x.expression); else if (x?.type === "SequenceExpression") x.expressions.forEach(find); else if (x?.type === "AssignmentExpression" && x.operator === "=") sets.push(x); };
      find(n.consequent);
      const both = sets.flatMap(x => [x.right, ...x.right.type === "ObjectExpression" ? x.right.properties.map(p => p.value) : []]);
      const place = both.find(x => x?.type === "Identifier" && loops.includes(x.name)), kept = both.some(x => value && x && text(x) === text(value));
      // `load` hears of the names that trees use without any help.
      if (value && place && /^if \((v [<>]=? top)\) \{/.test(text(n))) return;
      if (value && place && (kept || best.type === "MemberExpression")) marks.push([n.start, "{ " + told(place.name, text(value)) + " "], [n.end, " }"]);
    }
    for (const x of Object.values(n)) visit(x, loops);
  };
  visit(acorn().parse(code, {ecmaVersion: "latest", sourceType: "script", allowReturnOutsideFunction: true}), []);
  let out = "", at = 0;
  for (const [place, x] of marks.sort((a, b) => a[0] - b[0])) { out += code.slice(at, place) + x; at = place; }
  return out + code.slice(at);
}
// As `load`, but `rate(place, value)` hears how each action is rated.
function rated(file, rate) {
  const read = fs.readFileSync, code = marked(read(file, "utf8"));
  // `load` reads its program from a file, and a worker may write none.
  fs.readFileSync = (name, ...how) => name === file ? code : read(name, ...how);
  try { return load(file, rate); } finally { fs.readFileSync = read; }
}
module.exports = {rated, marked};
