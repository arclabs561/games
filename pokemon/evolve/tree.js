"use strict";
// Breeds programs by their syntax trees: tree.js NODE_MODULES, one JSON request per line.
//   {mother, father, how: "change" | "mix", seed, times}
// "change" makes one edit to the mother. "mix" lines both trees up and, wherever they differ, takes one side.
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
// What each thing offers, whether or not a program reads it yet. The type comes from FIELD.
const OFFERS = {
  state: words("turn forced unseen myHazards foeHazards"),
  mon: words("wear hp fainted poisonTurns sleepTurns selfSleep decoy seeded confused mustRest noRepeats repeating yawning canBoost canHeal actsAsleep"),
  action: words("repeats uses damage knockout accuracy priority physical heal healsLater sleepsUser cost spendsUser inflictChance flinch statChance wear wearHeals blocks decoy forcesOut clearsStats trapsFoe hazard clearsHazard curesTeam weather stopsRepeats forcesRepeat stopsStatusMoves takesFoeAlong onlyAsleep sharesHP passesStats curesSelf sleepsLater endsBoth guardsTeam waits rests failsIfHit works"),
};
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
        if (!n.computed) return n.property.name === "length" ? "num" : FIELD[n.property.name]?.type || null;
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
      const group = groupOf(n);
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
      if (gift.rules.length) put("copy a rule", [n.end, n.end, " " + other(gift.rules)]);
      if (gift.bool.length && n.type !== "IfStatement") put("add a condition", [...whole, `if (${other(gift.bool)}) ${src(n)}`]);
    }
    // A piece of either parent replaces a piece that gives the same kind of value.
    const type = kind(n), swappable = !(up.type === "MemberExpression" && key === "property") && !(up.type === "Property" && key === "key") && !target(up, key) && key !== "id" && key !== "params" && key !== "callee" && up.type !== "UpdateExpression";
    if (swappable && (type === "num" || type === "bool") && gift[type].length && n.type !== "Literal") put("copy a piece", [...whole, `(${other(gift[type])})`]);
  });
  return out;
}
// Writes a condition that was in neither parent and lets it change one number: `if (hit >= me.hp && !a.blocks) dealt *= 0.5;`.
// Everything it reads is already in sight at that place, so most tries run.
function invent(text, tree, kind, pick) {
  const src = n => text.slice(n.start, n.end), found = scope.analyze(tree, {ecmaVersion: 2022, sourceType: "script", nodejsScope: true});
  const uses = new Map(), means = new Map(), pieces = {num: [], bool: []}, spots = [];
  for (const s of found.scopes) for (const v of s.variables) {
    // Which thing a name holds shows in the fields that the program reads from it.
    const read = v.references.map(r => r.identifier).flatMap(id => id.up?.type === "MemberExpression" && id.up.object === id && !id.up.computed ? [id.up.property.name] : []);
    uses.set(v, read);
  }
  // One spelling can name two things in two functions, so a piece may move only where its names mean the same.
  for (const s of found.scopes) for (const r of s.references) means.set(r.identifier.start, r.resolved);
  each(tree, (n, up, key) => {
    const type = kind(n);
    if ((type === "num" || type === "bool") && !["Literal", "Identifier", "AssignmentExpression", "UpdateExpression"].includes(n.type) && !(up?.type === "MemberExpression" && key === "property") && src(n).length < 60 && !/=>/.test(src(n))) pieces[type].push(n);
    if (n.type === "BlockStatement" && /Function/.test(up?.type)) n.body.forEach(x => spots.push(x));
  });
  for (let tries = 0; tries < 40; tries++) {
    const at = pick(spots);
    if (!at) return null;
    const fixed = at.type === "VariableDeclaration" && at.declarations.length === 1 && at.declarations[0].init && kind(at.declarations[0].init) === "num" ? at.declarations[0].init : at.type === "ReturnStatement" && at.argument && kind(at.argument) !== "place" && !/=>|indexOf/.test(src(at)) ? at.argument : null;
    const place = fixed ? at.start : at.end;
    let here = null;
    for (const s of found.scopes) if (s.block.start <= at.start && at.end <= s.block.end && (!here || s.block.end - s.block.start <= here.block.end - here.block.start)) here = s;
    const sight = [], own = here.variableScope;
    for (let s = here; s; s = s.upper) for (const v of s.variables) {
      const d = v.defs[0];
      if (d && ["Variable", "Parameter"].includes(d.type) && (d.type === "Parameter" ? d.node.start <= at.start : d.node.end <= place) && !sight.some(w => w.name === v.name)) sight.push(v);
    }
    const seen = new Set(sight), numbers = [], facts = [], fields = {num: [], bool: []};
    for (const v of sight) {
      const type = kind({type: "Identifier", name: v.name}), read = uses.get(v);
      if (type === "num" && !/^[A-Z_]+$/.test(v.name)) numbers.push(v.name);
      if (type === "bool") facts.push(v.name);
      const known = Object.keys(OFFERS).filter(k => read.some(f => OFFERS[k].includes(f)) && read.every(f => OFFERS[k].includes(f) || FIELD[f]?.type !== "num" && FIELD[f]?.type !== "bool" || STATS.includes(f)));
      if (known.length === 1) for (const f of OFFERS[known[0]]) fields[FIELD[f].type]?.push(`${v.name}.${f}`);
    }
    const inSight = type => pieces[type].filter(n => { let ok = true; each(n, (m, up, key) => { if (m.type === "Identifier" && !(up?.type === "MemberExpression" && key === "property" && !up.computed) && m.name !== "Math" && !seen.has(means.get(m.start))) ok = false; }); return ok; }).map(src);
    const from = lists => { const some = lists.filter(l => l.length); return some.length ? pick(pick(some)) : null; };
    const num = () => from([numbers, fields.num, inSight("num")]), bool = () => from([facts, fields.bool, inSight("bool")]);
    const one = () => {
      const a = num(), b = pick([0, 1]) ? num() : pick(["0", "0.25", "0.5", "0.75", "1"]), c = bool();
      if (c && pick([0, 0, 1])) return pick([0, 1]) ? `(${c})` : `!(${c})`;
      return a && b && a !== b ? `(${a}) ${pick(["<", ">="])} (${b})` : null;
    };
    const first = one(), second = pick([0, 1]) ? one() : "", when = second ? `${first} ${pick(["&&", "&&", "||"])} ${second}` : first;
    if (!first) continue;
    const size = pick(["0", "0.3", "0.5", "0.7", "1.5", "2"]), extra = num(), step = `${pick(["0.1", "0.3", "1"])} * (${extra})`;
    if (fixed) {
      const scale = `(${src(fixed)}) * (${when} ? ${pick([size, `(${extra})`])} : 1)`, add = `(${src(fixed)}) ${pick(["+", "-"])} (${when} ? ${step} : 0)`;
      if (extra) return [[fixed.start, fixed.end, at.type === "ReturnStatement" ? add : pick([scale, add])]];
      continue;
    }
    // Only a number that is still read further down can matter.
    const open = sight.filter(v => v.scope.variableScope === own && v.defs[0].parent?.kind === "let" && kind({type: "Identifier", name: v.name}) === "num" && v.references.some(r => r.isRead() && r.identifier.start > at.end));
    if (!open.length || !extra || at.type === "ReturnStatement") continue;
    const target = pick(open).name;
    return [[at.end, at.end, ` if (${when}) ${target} ${pick([`*= ${size}`, `*= ${size}`, `*= ${extra}`, `+= ${step}`, `-= ${step}`, `= ${extra}`])};`]];
  }
  return null;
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
function edit(text, edits) {
  for (const [a, b, s] of [...edits].sort((x, y) => y[0] - x[0])) text = text.slice(0, a) + s + text.slice(b);
  return text;
}
// `invents` is the share of edits that write a new rule. It is 0 until a test shows that such edits help.
function change({mother, father, seed, times = 1, invents = 0}) {
  const next = random(seed), pick = list => list[Math.floor(next() * list.length)], did = [];
  const gift = gifts(father && father !== mother ? [mother, father] : [mother]);
  let text = mother;
  for (let tries = 0; tries < 60 * times && did.length < times; tries++) {
    const tree = parse(text);
    if (invents && next() < invents) {
      each(tree, (n, up) => { Object.defineProperty(n, "up", {value: up}); });
      const edits = invent(text, tree, kinds(tree), pick), child = edits && clean(edit(text, edits));
      if (!child || child === text || broken(child)) continue;
      const [a, b, s] = edits[0];
      did.push({edit: "new rule", line: text.slice(0, a).split("\n").length, old: text.slice(a, b).slice(0, 160), new: s.slice(0, 240)});
      text = child;
      continue;
    }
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
// Line two trees up from the top. Where one part differs, the coin decides whose part the child gets. Lists of statements are
// matched by their text with numbers hidden, so a rule that only one parent has is itself a choice.
function mix({mother, father, seed}) {
  const next = random(seed), did = [];
  const A = parse(mother), B = parse(father), a = n => mother.slice(n.start, n.end), b = n => father.slice(n.start, n.end);
  const coin = (x, y) => {
    if (x === y) return x;
    const own = next() < 0.5;
    did.push({edit: "mix", old: x.slice(0, 160), new: (own ? x : y).slice(0, 160), from: own ? "mother" : "father"});
    return own ? x : y;
  };
  const shape = s => s.replace(/\d*\.?\d+/g, "#").replace(/\s+/g, " ");
  // Two statements are the same rule if they start alike: same names declared, same condition or same target.
  const label = (n, src) => n.type === "VariableDeclaration" ? "let " + n.declarations.map(d => src(d.id)) : n.type === "FunctionDeclaration" ? "function " + n.id.name
    : n.type === "IfStatement" ? "if " + shape(src(n.test)) : n.type === "ReturnStatement" ? "return" : shape(src(n));
  function list(xs, ys) {
    const p = xs.map(n => label(n, a)), q = ys.map(n => label(n, b)), L = Array.from({length: xs.length + 1}, () => Array(ys.length + 1).fill(0));
    for (let i = xs.length - 1; i >= 0; i--) for (let j = ys.length - 1; j >= 0; j--) L[i][j] = p[i] === q[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const out = [], taken = new Set(xs.flatMap(n => n.type === "FunctionDeclaration" ? [n.id.name] : n.type === "VariableDeclaration" ? n.declarations.map(d => d.id.name) : []));
    let i = 0, j = 0;
    while (i < xs.length || j < ys.length) {
      if (i < xs.length && j < ys.length && p[i] === q[j]) out.push(join(xs[i++], ys[j++]));
      else {
        const only = i < xs.length && (j >= ys.length || L[i + 1][j] >= L[i][j + 1]);
        const n = only ? xs[i++] : ys[j++], own = only ? a(n) : b(n);
        // Helpers and names come along from both sides, or most children would use a name that is gone. Unused ones go later.
        const names = n.type === "FunctionDeclaration" ? [n.id.name] : n.type === "VariableDeclaration" ? n.declarations.map(d => d.id.name) : null;
        if (!names) out.push(only ? coin(own, "") : coin("", own));
        else if (only || !names.some(x => taken.has(x))) out.push(own);
      }
    }
    return out.filter(Boolean).join("\n");
  }
  function join(x, y) {
    if (a(x) === b(y)) return a(x);
    if (x.type !== y.type) return coin(a(x), b(y));
    if (x.type === "Program") return list(x.body, y.body);
    if (x.type === "BlockStatement") return "{\n" + list(x.body, y.body) + "\n}";
    // Same kind of node: keep the mother's signs around its parts and settle each part on its own.
    const parts = [], keys = fieldsOf(x);
    for (const k of keys) {
      const u = x[k], v = y[k];
      if (Array.isArray(u)) { if (u.length !== v?.length || u.some((n, i) => !isNode(n) !== !isNode(v[i]))) return coin(a(x), b(y)); u.forEach((n, i) => isNode(n) && parts.push([n, v[i]])); }
      else if (isNode(u) || isNode(v)) { if (!isNode(u) || !isNode(v)) return coin(a(x), b(y)); parts.push([u, v]); }
      else if (typeof u !== "object" && u !== v) return coin(a(x), b(y));
    }
    if (!parts.length) return coin(a(x), b(y));
    // `{hp}` holds its name twice, at one place.
    const seen = new Set(), edits = [];
    for (const [u, v] of parts) if (!seen.has(u.start)) { seen.add(u.start); edits.push([u.start - x.start, u.end - x.start, group(join(u, v), u, v)]); }
    return edit(a(x), edits);
  }
  // A part taken from the other parent may need brackets that it did not have there. Two sums of the same type can still
  // bind differently, as in a - (b + c), so the sign counts as well.
  const group = (s, u, v) => /Expression/.test(u.type + v.type) && s !== a(u) && !/^(ArrowFunction|Function|Member|Call|Array|Object)Expression$/.test(v.type) && (u.type !== v.type || u.operator !== v.operator) ? `(${s})` : s;
  for (let tries = 0; tries < 20; tries++) {
    did.length = 0;
    const child = clean(join(A, B));
    if (!broken(child)) return {child, did: did.slice()};
  }
  return {child: mother, did: []};
}
module.exports = {broken, clean, change, mix, GROUPS};
if (require.main === module) require("node:readline").createInterface({input: process.stdin}).on("line", line => {
  const q = JSON.parse(line);
  let out;
  try { out = {change, mix, clean: q => ({child: clean(q.mother)}), whole: q => { const why = broken(q.mother); return why ? {error: why} : {child: clean(q.mother)}; }}[q.how](q); } catch (e) { out = {error: String(e.stack).split("\n").slice(0, 3).join(" ")}; }
  process.stdout.write(JSON.stringify(out) + "\n");
});
