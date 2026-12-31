"use strict";
// Breeds programs by their syntax trees: tree.js NODE_MODULES, one JSON request per line.
//   {mother, father, how: "change" | "merge" | "mate" | "clean" | "whole", seed}
// "change" makes one edit to the mother, which may copy a piece of the father. "merge" gives one child
// for each difference between the two, the mother with only that taken from the father. "mate" gives
// one child that takes each difference by a coin. "clean" drops what the mother does not
// use, and "whole" first says why she cannot run, if she cannot.
// Every edit keeps the kind of value (number, yes/no, word, Pokémon), and a child that uses an undeclared name is
// thrown away. Text outside the edit is untouched, so a child reads like its parents.
const path = require("node:path"), at = m => require(path.join(process.argv[2], m));
const acorn = at("acorn"), scope = at("eslint-scope");
const words = s => s.split(" ");
const STATUS = words("none burn paralysis sleep freeze poison badPoison confusion"), STATS = words("attack defense specialAttack specialDefense speed accuracy evasion");
// Fields that can stand in for each other: the same kind of value on the same thing (the position, a Pokémon or an action).
// A field alone in its group is never swapped. A test checks this table against real positions.
const GROUPS = {
  num: [STATS, words("damage knockout accuracy inflictChance statChance flinch heal cost"), words("myHazards foeHazards"), words("poisonTurns sleepTurns"),
    words("turn unseen"), ["hp"], ["uses"], ["priority"], ["wear"], ["weather"]],
  bool: [words("works sleepsUser spendsUser healsLater blocks hazard forcesOut clearsStats trapsFoe clearsHazard curesTeam stopsRepeats forcesRepeat stopsStatusMoves takesFoeAlong onlyAsleep sharesHP waits rests failsIfHit repeats physical wearHeals passesStats curesSelf sleepsLater endsBoth guardsTeam"), ["decoy"], ["known"],
    words("fainted selfSleep seeded confused mustRest noRepeats repeating yawning canBoost canHeal actsAsleep"), ["forced"]],
  stages: [words("myStats foeStats")], grid: [words("give take")], place: [words("active foeActive"), ["to"]],
  word: [["status"], ["inflicts"], ["kind"], ["returns"], ["screen"]], team: [words("mine foes")], many: [words("actions foeMoves")],
};
const FIELD = {};
for (const [type, groups] of Object.entries(GROUPS)) for (const group of groups) for (const name of group) FIELD[name] = {type, group};
FIELD.stats = {type: "stages", group: ["stats"]};
// `attack` and `accuracy` name both a stat and something else, so what holds the field decides.
const groupOf = n => (["stats", "myStats", "foeStats"].includes(n.object.property?.name) ? STATS : FIELD[n.property.name]?.group || []).filter(x => x !== n.property.name);
FIELD.faster = {type: "grid", group: ["faster"]};
// One number for each opponent seen, like a row of `give`.
FIELD.against = {type: "row", group: ["against"]};
const COMPARE = words("< <= > >="), SAME = words("=== !== == !="), SUMS = words("+ - * / % **");

const parse = text => acorn.parse(text, {ecmaVersion: 2022, sourceType: "script", ranges: true});
const isNode = x => x && typeof x.type === "string";
const fieldsOf = n => Object.keys(n).filter(k => !["type", "start", "end", "range", "raw"].includes(k));
function each(n, f, up = null, key = null) {
  f(n, up, key);
  for (const k of fieldsOf(n)) {
    const v = n[k];
    if (Array.isArray(v)) v.forEach(x => isNode(x) && each(x, f, n, k));
    else if (isNode(v)) each(v, f, n, k);
  }
}
// The kind of value each expression gives, or null when it is not clear.
function kinds(tree) {
  const names = {};
  const kind = n => {
    if (!n) return null;
    switch (n.type) {
      case "Literal": return {number: "num", string: "word", boolean: "bool"}[typeof n.value] || null;
      case "Identifier": return names[n.name] || null;
      case "UnaryExpression": return n.operator === "!" ? "bool" : n.operator === "-" || n.operator === "+" ? "num" : null;
      case "UpdateExpression": return "num";
      case "BinaryExpression": return SUMS.includes(n.operator) ? (kind(n.left) === "word" || kind(n.right) === "word" ? null : "num") : "bool";
      case "LogicalExpression": { const a = kind(n.left), b = kind(n.right); return a === b || !b ? a : a ? null : b; }
      case "ConditionalExpression": { const a = kind(n.consequent), b = kind(n.alternate); return a === b || !b ? a : a ? null : b; }
      case "CallExpression": {
        const c = n.callee;
        if (c.type === "MemberExpression" && c.object.name === "Math") return "num";
        if (c.type === "MemberExpression" && ["some", "every", "includes"].includes(c.property.name)) return "bool";
        return null;
      }
      case "MemberExpression": {
        const o = kind(n.object);
        if (!n.computed) {
          const name = n.property.name;
          // Three names mean something else on another holder.
          if (name === "attack") return o === "stages" ? "num" : "bool";
          if (name === "active" && o === "mon" || name === "status" && /Screens$/.test(n.object.property?.name)) return "bool";
          return name === "length" ? "num" : FIELD[name]?.type || null;
        }
        return {grid: "row", row: "num", team: "mon", many: "action", stages: "num"}[o] || null;
      }
      default: return null;
    }
  };
  const seen = {};
  for (let pass = 0; pass < 3; pass++) each(tree, n => {
    if (n.type !== "VariableDeclarator" || n.id.type !== "Identifier" || !n.init) return;
    const t = kind(n.init);
    // One name used for two kinds of value in different functions counts as unclear.
    if (n.id.name in seen && seen[n.id.name] !== t && seen[n.id.name] && t) names[n.id.name] = null;
    else if (t) names[n.id.name] = seen[n.id.name] = t;
  });
  return kind;
}
const KNOWN = new Set(words("Math Number Object Array String Boolean Set Map JSON Infinity NaN undefined isNaN isFinite module exports structuredClone"));
// Why a text is not a working program, or null.
function broken(text) {
  let tree;
  try { tree = parse(text); } catch (e) { return "syntax: " + e.message; }
  const found = scope.analyze(tree, {ecmaVersion: 2022, sourceType: "script", nodejsScope: true});
  for (const s of found.scopes) for (const r of s.references) {
    const v = r.resolved;
    if (!v) { if (s.through.includes(r) && !KNOWN.has(r.identifier.name) && !found.globalScope.set.has(r.identifier.name)) return "unknown name " + r.identifier.name; continue; }
    const d = v.defs[0];
    if (!d) continue;
    if (r.isWrite() && !r.init && d.parent?.kind === "const") return "changes a constant " + v.name;
    // A `const` read above its own line stops the program.
    if (d.type === "Variable" && d.parent.kind !== "var" && r.from.variableScope === v.scope.variableScope && !r.init && r.identifier.start < d.node.end) return "too early " + v.name;
  }
  for (const s of found.scopes) for (const v of s.variables) if (v.defs.length > 1) return "declared twice " + v.name;
  return null;
}
// Removes what an edit left without a use: empty blocks, and names nobody reads.
function clean(text) {
  for (let pass = 0; pass < 8; pass++) {
    let tree;
    try { tree = parse(text); } catch { return text; }
    const cuts = [], found = scope.analyze(tree, {ecmaVersion: 2022, sourceType: "script", nodejsScope: true});
    each(tree, (n, up) => { if (n.type === "BlockStatement" && !n.body.length && ["BlockStatement", "Program"].includes(up?.type)) cuts.push([n.start, n.end, ""]); });
    each(tree, n => { if (n.type === "IfStatement" && !n.alternate && n.consequent.type === "BlockStatement" && !n.consequent.body.length && !/[^=!<>]=[^=>]|\+\+|--/.test(text.slice(n.test.start, n.test.end))) cuts.push([n.start, n.end, "{}"]); });
    for (const s of found.scopes) for (const v of s.variables) {
      const d = v.defs[0];
      if (!d || v.references.some(r => !r.init)) continue;
      if (d.type === "FunctionName" && d.node.type === "FunctionDeclaration") cuts.push([d.node.start, d.node.end, ""]);
      if (d.type !== "Variable" || d.node.id.type !== "Identifier" || !d.parent.declarations || /\b(notes)\b|\(/.test(text.slice(d.node.init?.start ?? 0, d.node.init?.end ?? 0).replace(/Math\.\w+\(/g, ""))) continue;
      const list = d.parent.declarations, i = list.indexOf(d.node);
      if (list.length === 1) { if (/[;\n]/.test(text[d.parent.end - 1])) cuts.push([d.parent.start, d.parent.end, ""]); }
      else cuts.push(i ? [list[i - 1].end, d.node.end, ""] : [d.node.start, list[1].start, ""]);
    }
    if (!cuts.length) return text;
    // One cut at a time where they touch.
    const safe = [];
    for (const c of cuts.sort((x, y) => x[0] - y[0])) if (!safe.length || c[0] > safe.at(-1)[1]) safe.push(c);
    // A cut that leaves its lines blank takes them along. Other blank lines stay, so comments keep their place.
    text = edit(text, safe.map(([a, b, s]) => {
      const from = text.lastIndexOf("\n", a - 1) + 1, to = text.indexOf("\n", b) + 1;
      return !s && to && !(text.slice(from, a) + text.slice(b, to)).trim() ? [from, to, ""] : [a, b, s];
    }));
  }
  return text;
}
function random(seed) {
  // mulberry32
  let a = seed >>> 0;
  return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const isRule = n => n.type === "IfStatement" || n.type === "ExpressionStatement" && n.expression.type === "AssignmentExpression" && n.expression.left.type === "Identifier" && n.expression.operator !== "=";

// What an assignment or a loop writes to. The left side of `a > b` is a value like any other.
const target = (up, key) => key === "left" && !/^(Binary|Logical)Expression$/.test(up.type);

// Every place where each kind of edit fits. An edit is [start, end, new text].
function sites(text, tree, kind, gift, pick) {
  const out = {}, put = (name, ...edits) => (out[name] ||= []).push(edits);
  const src = n => text.slice(n.start, n.end), wrap = n => "(" + src(n) + ")";
  const inside = new Set();
  each(tree, (n, up) => { if (inside.has(up) || /Function/.test(n.type)) inside.add(n); });
  each(tree, (n, up, key) => {
    if (!inside.has(n)) return;
    const other = list => pick(list), whole = [n.start, n.end];
    if (n.type === "Literal" && typeof n.value === "number" && Number.isInteger(n.value) && !text.slice(n.start, n.end).includes(".")) {
      const index = up.type === "MemberExpression" || kind(up.type === "BinaryExpression" ? up.left : null) === "place";
      if (!index) put("whole number", [...whole, String(Math.max(0, n.value + (pick([0, 1]) || n.value === 0 ? 1 : -1)))]);
    }
    if (n.type === "BinaryExpression") {
      // Only brackets and spaces can stand beside the sign, unless there is a comment.
      const gap = text.slice(n.left.end, n.right.start), at = n.left.end + gap.indexOf(n.operator);
      const sign = s => [at, at + n.operator.length, s], plain = !/\/[/*]/.test(gap);
      if (plain && COMPARE.includes(n.operator)) put("comparison", sign({"<": ">", ">": "<", "<=": ">", ">=": "<"}[n.operator]));
      if (plain && SAME.includes(n.operator)) put("comparison", sign(n.operator[0] === "=" ? "!==" : "==="));
      if (plain && (n.operator === "+" || n.operator === "-") && kind(n) === "num") {
        put("plus or minus", sign(n.operator === "+" ? "-" : "+"));
        put("drop a term", [...whole, wrap(pick([0, 1]) ? n.left : n.right)]);
      }
      if (n.operator === "*") put("drop a factor", [...whole, wrap(pick([0, 1]) ? n.left : n.right)]);
    }
    // A number is also added or taken off with `+=` and `-=`, or has a minus of its own.
    if (n.type === "AssignmentExpression" && ["+=", "-="].includes(n.operator) && kind(n.left) === "num" && kind(n.right) === "num") {
      const at = n.left.end + text.slice(n.left.end, n.right.start).indexOf(n.operator);
      put("plus or minus", [at, at + 2, n.operator === "+=" ? "-=" : "+="]);
    }
    if (n.type === "UnaryExpression" && n.operator === "-" && n.argument.type === "Literal") put("plus or minus", [n.start, n.argument.start, ""]);
    if (n.type === "LogicalExpression" && kind(n) === "bool") {
      put("and or", [...whole, `(${wrap(n.left)} ${n.operator === "&&" ? "||" : "&&"} ${wrap(n.right)})`]);
      put("drop a condition", [...whole, wrap(pick([0, 1]) ? n.left : n.right)]);
    }
    if (n.type === "CallExpression" && n.callee.object?.name === "Math" && ["min", "max"].includes(n.callee.property.name))
      put("min or max", [n.callee.property.start, n.callee.property.end, n.callee.property.name === "min" ? "max" : "min"]);
    if (n.type === "Literal" && STATUS.includes(n.value)) put("word", [...whole, JSON.stringify(other(STATUS.filter(x => x !== n.value)))]);
    if (n.type === "MemberExpression" && !n.computed) {
      const group = kind(n) === "bool" && ["attack", "active"].includes(n.property.name) ? [] : groupOf(n);
      if (group.length) put("field", [n.property.start, n.property.end, other(group)]);
    }
    if (n.type === "IfStatement") {
      if (n.alternate) put("swap branches", [n.consequent.start, n.consequent.end, src(n.alternate)], [n.alternate.start, n.alternate.end, src(n.consequent)]);
      if (key !== "alternate") put("drop a rule", [...whole, n.alternate ? src(n.alternate) : "{}"]);
    } else if (isRule(n)) put("drop a rule", [...whole, "{}"]);
    if (n.type === "ConditionalExpression") {
      put("swap branches", [n.consequent.start, n.consequent.end, src(n.alternate)], [n.alternate.start, n.alternate.end, src(n.consequent)]);
      put("drop a condition", [...whole, wrap(pick([0, 1]) ? n.consequent : n.alternate)]);
    }
    if (up?.type === "BlockStatement" && isRule(n)) {
      if (gift.rules.length) put("copy a rule", [n.end, n.end, "\n" + other(gift.rules)]);
      if (gift.bool.length && n.type !== "IfStatement") put("add a condition", [...whole, `if (${other(gift.bool)}) ${src(n)}`]);
    }
    // A piece of either parent replaces a piece that gives the same kind of value.
    const type = kind(n), swappable = !(up.type === "MemberExpression" && key === "property") && !(up.type === "Property" && key === "key") && !target(up, key) && key !== "id" && key !== "params" && key !== "callee" && up.type !== "UpdateExpression";
    if (swappable && (type === "num" || type === "bool") && gift[type].length && n.type !== "Literal") put("copy a piece", [...whole, `(${other(gift[type])})`]);
  });
  return out;
}
function gifts(texts) {
  const out = {num: [], bool: [], rules: []};
  for (const text of texts) {
    const tree = parse(text), kind = kinds(tree);
    each(tree, (n, up, key) => {
      if (isRule(n)) out.rules.push(text.slice(n.start, n.end));
      else if (n.type !== "Literal" && !(up?.type === "MemberExpression" && key === "property") && !target(up, key) && ["num", "bool"].includes(kind(n)) && n.end - n.start < 200 && !/=>/.test(text.slice(n.start, n.end))) out[kind(n)].push(text.slice(n.start, n.end));
    });
  }
  return out;
}
// Several insertions at one place go in as listed, before what replaces the text there.
function edit(text, edits) {
  let out = "", last = 0;
  for (const [a, b, s] of [...edits].sort((x, y) => x[0] - y[0] || x[1] - y[1])) { out += text.slice(last, a) + s; last = b; }
  return out + text.slice(last);
}
function change({mother, father, seed}) {
  const next = random(seed), pick = list => list[Math.floor(next() * list.length)], did = [];
  const gift = gifts(father && father !== mother ? [mother, father] : [mother]);
  let text = mother;
  for (let tries = 0; tries < 60 && !did.length; tries++) {
    const tree = parse(text);
    const found = sites(text, tree, kinds(tree), gift, pick);
    if (!Object.keys(found).length) break;
    // First the kind of edit, then the place, so that common places do not crowd out rare kinds.
    const name = pick(Object.keys(found)), edits = pick(found[name]), child = clean(edit(text, edits));
    if (child === text || broken(child)) continue;
    const [a, b, s] = edits[0], line = text.slice(0, a).split("\n").length;
    did.push({edit: name, line, old: text.slice(a, b).slice(0, 160), new: s.slice(0, 160)});
    text = child;
  }
  return {child: text, did};
}
// Every place where the father differs from the mother, as an edit, and `take`, which makes a child with some of them, or null if it would not run.
// The trees are lined up from the top, and lists of statements by their text with numbers hidden, so a rule that only one of them has is one difference.
function differences(mother, father) {
  const A = parse(mother), B = parse(father), a = n => mother.slice(n.start, n.end), b = n => father.slice(n.start, n.end), found = [];
  const shape = s => s.replace(/\d*\.?\d+/g, "#").replace(/\s+/g, " ");
  const named = n => n.type === "FunctionDeclaration" ? [n.id.name] : n.type === "VariableDeclaration" ? n.declarations.map(d => d.id.name).filter(Boolean) : [];
  // What stands in a block inside a statement is compared on its own, so a loop is the same loop whatever its rules are.
  const outline = (n, src) => {
    let text = src(n);
    const blocks = [];
    each(n, x => { if (x.type === "BlockStatement" && !blocks.some(b => x.start >= b.start && x.end <= b.end)) blocks.push(x); });
    for (const x of blocks.reverse()) text = text.slice(0, x.start - n.start) + "{}" + text.slice(x.end - n.start);
    return text;
  };
  // Two statements are the same rule if they start alike: same names declared, same condition or same target.
  const label = (n, src) => n.type === "VariableDeclaration" ? "let " + n.declarations.map(d => src(d.id)) : n.type === "FunctionDeclaration" ? "function " + n.id.name
    : n.type === "IfStatement" ? "if " + shape(src(n.test)) : n.type === "ReturnStatement" ? "return" : shape(outline(n, src));
  function list(xs, ys, end) {
    const p = xs.map(n => label(n, a)), q = ys.map(n => label(n, b)), L = Array.from({length: xs.length + 1}, () => Array(ys.length + 1).fill(0));
    for (let i = xs.length - 1; i >= 0; i--) for (let j = ys.length - 1; j >= 0; j--) L[i][j] = p[i] === q[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    let i = 0, j = 0;
    while (i < xs.length || j < ys.length) {
      if (i < xs.length && j < ys.length && p[i] === q[j]) join(xs[i++], ys[j++]);
      else {
        const only = i < xs.length && (j >= ys.length || L[i + 1][j] >= L[i][j + 1]), n = only ? xs[i++] : ys[j++];
        // A name does nothing by itself. It comes along with the rule that uses it.
        if (/Declaration$/.test(n.type)) continue;
        const at = i < xs.length ? xs[i].start : end;
        found.push(only ? [n.start, n.end, ""] : [at, at, b(n) + "\n"]);
      }
    }
  }
  function join(x, y) {
    if (a(x) === b(y)) return;
    if (x.type === y.type) {
      if (x.type === "Program") return list(x.body, y.body, x.end);
      if (x.type === "BlockStatement") return list(x.body, y.body, x.end - 1);
      // Same kind of node with the same sign: only its parts differ, and each is settled on its own.
      const parts = [];
      const same = fieldsOf(x).every(k => {
        const u = x[k], v = y[k], us = Array.isArray(u) ? u : [u], vs = Array.isArray(v) ? v : [v];
        return us.length === vs.length && us.every((n, i) => isNode(n) && isNode(vs[i]) ? parts.push([n, vs[i]]) : !isNode(n) && !isNode(vs[i]) && (typeof n === "object" || n === vs[i]));
      });
      if (same && parts.length) {
        // `{hp}` holds its name twice, at one place.
        const seen = new Set();
        for (const [u, v] of parts) if (!seen.has(u.start)) { seen.add(u.start); join(u, v); }
        return;
      }
    }
    // A part may need brackets that it did not have in the father. Two sums can bind differently, as in a - (b + c).
    const plain = !/Expression$/.test(y.type) || /^(ArrowFunction|Function|Member|Call|Array|Object)Expression$/.test(y.type);
    found.push([x.start, x.end, plain ? b(y) : `(${b(y)})`]);
  }
  join(A, B);
  // Where the father declares each name, outermost first.
  const homes = {};
  each(B, n => { for (const name of named(n)) homes[name] ||= n; });
  // New names go below "use strict", which only counts on the first line.
  const start = A.body.find(n => !n.directive)?.start ?? A.end;
  function take(some) {
    const edits = some.map(x => [...x]), tried = new Set();
    let child = edit(mother, edits), why = broken(child), top = "";
    // What a rule needs comes along: from the top of the father to the top, and anything else to just before the rule.
    for (let name; why && (name = /^unknown name (.+)/.exec(why)?.[1]) && homes[name] && !tried.has(name); why = broken(child)) {
      tried.add(name);
      if (B.body.includes(homes[name])) top = b(homes[name]) + "\n" + top;
      else {
        const user = edits.find(x => x[0] === x[1] && x[2].split(/[^\w$]+/).includes(name));
        if (!user) return null;
        user[2] = b(homes[name]) + "\n" + user[2];
      }
      child = edit(mother, [[start, start, top], ...edits]);
    }
    return why ? null : clean(child);
  }
  return {found, take};
}
const told = (mother, [from, to, text]) => ({line: mother.slice(0, from).split("\n").length, old: mother.slice(from, to).slice(0, 160), new: text.trim().slice(0, 160)});
// One child for each difference.
function merge({mother, father}) {
  const {found, take} = differences(mother, father);
  return {children: found.flatMap(x => { const child = take([x]); return child === null || child === mother ? [] : [{child, did: [{edit: "merge", ...told(mother, x)}]}]; })};
}
// One child that has each difference with the same chance as not. One that would not run beside the others is left out.
function mate({mother, father, seed}) {
  const {found, take} = differences(mother, father), next = random(seed), taken = [];
  let child = mother;
  const genes = found.map(x => {
    let fate = next() < 0.5 ? "taken" : "left";
    if (fate === "taken") {
      const more = take([...taken, x]);
      if (more === null) fate = "would not run"; else { taken.push(x); child = more; }
    }
    return {...told(mother, x), fate};
  });
  return {child, genes};
}
module.exports = {broken, clean, change, merge, mate, GROUPS};
if (require.main === module) require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  const q = JSON.parse(line);
  let out;
  try { out = {change, merge, mate, clean: q => ({child: clean(q.mother)}), whole: q => { const why = broken(q.mother); return why ? {error: why} : {child: clean(q.mother)}; }}[q.how](q); } catch (e) { out = {error: String(e.stack).split("\n").slice(0, 3).join(" ")}; }
  process.stdout.write(JSON.stringify(out) + "\n");
});
