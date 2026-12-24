// Battle Tower opponent that executes the trainer AI script in pret/pokeemerald.
// load(root) reads data/battle_ai_scripts.s and its tables from a pinned checkout.
// Commands follow src/battle_ai_script_commands.c with BUGFIX undefined, so known
// cartridge bugs are kept. Switching follows src/battle_ai_switch_items.c.
// The AI sees the player's real HP and stats, as on the cartridge.
// With remember enabled, explicit public ability announcements inform script checks.
// Not modeled: other ability revelations and item history (it guesses from the
// species each time), Enigma Berry, and the cartridge's shared random stream.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const SCRIPTS = ["AI_CheckBadMove", "AI_TryToFaint", "AI_CheckViability"];
const RENAMED = {
  hijumpkick: "highjumpkick",
  faintattack: "feintattack",
  vicegrip: "visegrip",
  smellingsalt: "smellingsalts",
};
const PHYSICAL = 9; // TYPE_MYSTERY. Lower type numbers are physical.
const id = (x) =>
  String(x)
    .toLowerCase()
    .replace(/[^a-z0-9]/g, "");
const MISSED = 1,
  SUPER = 2,
  RESISTED = 4,
  NO_EFFECT = 8;

function load(root) {
  const read = (p) =>
    fs
      .readFileSync(path.join(root, p), "utf8")
      .replace(/\/\*[\s\S]*?\*\//g, "")
      .replace(/\/\/[^\n]*/g, "");
  const raw = { FALSE: "0", TRUE: "1" };
  for (const name of [
    "battle_main",
    "constants/abilities",
    "constants/battle",
    "constants/battle_ai",
    "constants/battle_move_effects",
    "constants/hold_effects",
    "constants/moves",
    "constants/pokemon",
  ])
    for (const m of read(`include/${name}.h`).matchAll(
      /^#define[ \t]+(\w+)[ \t]+(\S[^\n]*)$/gm,
    ))
      raw[m[1]] = m[2].trim();
  let next = 0;
  const items = read("include/constants/items.h").match(/enum\s*\{([^}]*)\}/)[1];
  for (const entry of items.split(",").map((x) => x.trim())) {
    if (!entry) continue;
    const [name, value] = entry.split("=").map((x) => x.trim());
    if (value) next = Number(value);
    if (!Number.isInteger(next)) throw Error("Item value " + entry);
    raw[name] = String(next++);
  }
  const cache = {};
  function value(expression) {
    if (expression in cache) return cache[expression];
    const text = expression.replace(/[A-Za-z_]\w*/g, (name) => {
      if (/^x[0-9a-fA-F]+$/.test(name)) return name;
      if (!(name in raw)) throw Error("Unknown constant " + name);
      return `(${value(raw[name])})`;
    });
    if (!/^[\s\d()|<>+\-*xa-fA-F]+$/.test(text))
      throw Error("Unsupported constant " + expression);
    return (cache[expression] = Function(`return (${text})`)());
  }
  const moves = {};
  for (const m of read("src/data/battle_moves.h").matchAll(
    /\[(MOVE_\w+)\]\s*=\s*\{([\s\S]*?)\n\s*\}/g,
  )) {
    const field = (name) => m[2].match(new RegExp(`\\.${name}\\s*=\\s*([^,\\n]+)`))[1];
    const key = id(m[1].slice(5));
    moves[RENAMED[key] || key] = {
      number: value(m[1]),
      effect: value(field("effect")),
      power: value(field("power")),
      type: value(field("type")),
    };
  }
  const held = {};
  for (const m of read("src/data/items.h").matchAll(
    /\[(ITEM_\w+)\]\s*=\s*\{([\s\S]*?)\n\s*\}/g,
  )) {
    if (/^ITEM_[TH]M_/.test(m[1])) continue; // Machines are never held here.
    const effect = m[2].match(/\.holdEffect\s*=\s*(\w+)/);
    const param = m[2].match(/\.holdEffectParam\s*=\s*(\w+)/);
    held[id(m[1].slice(5))] = {
      number: value(m[1]),
      effect: effect ? value(effect[1]) : 0,
      param: param ? value(param[1]) : 0,
    };
  }
  const triples = (source, name) => {
    const body = read(source).match(new RegExp(name + "[^=]*=\\s*\\{([\\s\\S]*?)\\n\\};"))[1];
    return body
      .split(/[,{}\s]+/)
      .filter(Boolean)
      .map(value);
  };
  const flat = triples("src/battle_main.c", "gTypeEffectiveness\\[");
  const chart = [];
  for (let i = 0; i < flat.length; i += 3) chart.push(flat.slice(i, i + 3));
  const pairs = triples("src/pokemon.c", "sHoldEffectToType\\[");
  const typed = new Map();
  for (let i = 0; i < pairs.length; i += 2) typed.set(pairs[i], pairs[i + 1]);
  const ops = [],
    labels = {},
    data = {};
  let label = "";
  for (const line of read("data/battle_ai_scripts.s").split("\n")) {
    const text = line.replace(/@.*/, "").trim();
    if (!text) continue;
    const mark = text.match(/^(\w+)::?$/);
    if (mark) {
      label = mark[1];
      labels[label] = ops.length;
      continue;
    }
    const block = text.match(/^\.(byte|2byte)\s+(.+)$/);
    if (block) {
      (data[label] ||= []).push(value(block[2]));
      continue;
    }
    if (/^[.#]/.test(text)) continue;
    const [, name, rest] = text.match(/^(\w+)\s*(.*)$/);
    ops.push([name, rest ? rest.split(",").map((x) => x.trim()) : []]);
  }
  const tables = { value, moves, held, chart, typed, ops, labels, data };
  verify(tables);
  return tables;
}

// Fail while loading, not in the middle of a battle.
function verify(t) {
  const seen = new Set(),
    queue = SCRIPTS.map((s) => t.labels[s]);
  while (queue.length) {
    let i = queue.pop();
    for (; i < t.ops.length && !seen.has(i); i++) {
      seen.add(i);
      const [name, args] = t.ops[i];
      const command = commands[name];
      if (!command) throw Error("Unknown AI command " + name);
      if (args.length !== command.length - 1)
        throw Error(`Wrong arguments ${name} ${args}`);
      if (name === "goto" || name.startsWith("if_")) {
        const target = args[args.length - 1];
        if (!(target in t.labels)) throw Error("Unknown label " + target);
        queue.push(t.labels[target]);
      }
      const last = name === "goto" || name.startsWith("if_") ? args.length - 1 : args.length;
      for (const x of args.slice(0, last)) if (!(x in t.data)) t.value(x);
      if (name === "goto" || name === "end") break;
    }
  }
}

class Thinker {
  constructor(tables, side, rng, memory) {
    this.t = tables;
    this.battle = side.battle;
    this.side = side;
    this.me = side.active[0];
    this.foe = side.foe.active[0];
    this.random = () => Math.floor(rng() * 65536);
    this.memory = memory;
    this.k = tables.value;
    this.turnNumber = this.random();
  }
  who(name) {
    return this.k(name) === 1 ? this.me : this.foe;
  }
  move(slot) {
    const m = this.t.moves[slot];
    if (!m) throw Error("No Emerald move " + slot);
    return m;
  }
  item(name) {
    if (!name) return { number: 0, effect: 0, param: 0 };
    const item = this.t.held[name];
    if (!item) throw Error("No Emerald item " + name);
    return item;
  }
  types(p) {
    const list = p.types.map((x) => (x === "???" ? 9 : this.k("TYPE_" + x.toUpperCase())));
    return [list[0], list[1] ?? list[0]];
  }
  ability(name) {
    const numbers = this.abilities();
    const key = id(name);
    return Object.hasOwn(numbers, key) ? numbers[key] : 0;
  }
  abilities() {
    if (!this.t.abilityNumbers) {
      this.t.abilityNumbers = {};
      for (const name of new Set(
        this.battle.dex.abilities.all().map((a) => a.name),
      )) {
        try {
          this.t.abilityNumbers[id(name)] = this.k(
            "ABILITY_" + name.toUpperCase().replace(/[^A-Z]+/g, "_"),
          );
        } catch {
          // Later generations' abilities have no Emerald number.
        }
      }
    }
    return this.t.abilityNumbers;
  }
  guess(p) {
    // Cmd_get_ability. Trapping abilities are always known.
    if (p === this.foe && this.revealed) return this.ability(this.revealed);
    const known = this.ability(p.ability);
    if (p === this.me || ["shadowtag", "magnetpull", "arenatrap"].includes(p.ability))
      return known;
    const list = Object.values(p.species.abilities).map((a) => this.ability(a));
    return list.length > 1 ? list[this.random() & 1 ? 0 : 1] : list[0];
  }
  checkAbility(p, wanted) {
    if (p === this.foe && this.revealed) return Number(this.ability(this.revealed) === wanted);
    let found = this.ability(p.ability);
    if (p === this.foe && !["shadowtag", "magnetpull", "arenatrap"].includes(p.ability)) {
      const list = Object.values(p.species.abilities).map((a) => this.ability(a));
      found = list.length > 1 ? (list.includes(wanted) ? 0 : list[0]) : list[0];
    }
    return found === 0 ? 2 : Number(found === wanted);
  }
  status1(p) {
    if (p.status === "slp") return 1; // One of the three turn-counter bits.
    const name = {
      psn: "STATUS1_POISON",
      brn: "STATUS1_BURN",
      frz: "STATUS1_FREEZE",
      par: "STATUS1_PARALYSIS",
      tox: "STATUS1_TOXIC_POISON",
    }[p.status];
    return name ? this.k(name) : 0;
  }
  volatile(p, names) {
    return Object.entries(names).reduce(
      (bits, [key, constant]) => (p.volatiles[key] ? bits | this.k(constant) : bits),
      0,
    );
  }
  status2(p) {
    return this.volatile(p, {
      attract: "STATUS2_INFATUATION",
      confusion: "STATUS2_CONFUSION",
      curse: "STATUS2_CURSED",
      focusenergy: "STATUS2_FOCUS_ENERGY",
      foresight: "STATUS2_FORESIGHT",
      nightmare: "STATUS2_NIGHTMARE",
      partiallytrapped: "STATUS2_WRAPPED",
      substitute: "STATUS2_SUBSTITUTE",
      torment: "STATUS2_TORMENT",
      trapped: "STATUS2_ESCAPE_PREVENTION",
    });
  }
  status3(p) {
    return this.volatile(p, {
      imprison: "STATUS3_IMPRISONED_OTHERS",
      ingrain: "STATUS3_ROOTED",
      leechseed: "STATUS3_LEECHSEED",
      mudsport: "STATUS3_MUDSPORT",
      perishsong: "STATUS3_PERISH_SONG",
      watersport: "STATUS3_WATERSPORT",
      yawn: "STATUS3_YAWN",
    });
  }
  sideStatus(p) {
    let bits = 0;
    for (const [key, constant] of Object.entries({
      lightscreen: "SIDE_STATUS_LIGHTSCREEN",
      mist: "SIDE_STATUS_MIST",
      reflect: "SIDE_STATUS_REFLECT",
      safeguard: "SIDE_STATUS_SAFEGUARD",
      spikes: "SIDE_STATUS_SPIKES",
    }))
      if (p.side.sideConditions[key]) bits |= this.k(constant);
    if (p.side.slotConditions[p.position]?.futuremove)
      bits |= this.k("SIDE_STATUS_FUTUREATTACK");
    return bits;
  }
  stage(p, stat) {
    const key = ["hp", "atk", "def", "spe", "spa", "spd", "accuracy", "evasion"][this.k(stat)];
    return 6 + (p.boosts[key] || 0);
  }
  percent(p) {
    return Math.floor((100 * p.hp) / p.maxhp);
  }
  weather() {
    return this.battle.field.suppressingWeather() ? "" : this.battle.field.weather;
  }
  speed(p) {
    const weather = this.weather();
    let speed = p.storedStats.spe;
    if (
      (p.ability === "swiftswim" && weather === "raindance") ||
      (p.ability === "chlorophyll" && weather === "sunnyday")
    )
      speed *= 2;
    speed = scale(speed, 6 + p.boosts.spe);
    const item = this.item(p.item);
    if (item.effect === this.k("HOLD_EFFECT_MACHO_BRACE")) speed = Math.floor(speed / 2);
    if (p.status === "par") speed = Math.floor(speed / 4);
    if (
      item.effect === this.k("HOLD_EFFECT_QUICK_CLAW") &&
      this.turnNumber < Math.floor((0xffff * item.param) / 100)
    )
      speed = 2 ** 32 - 1;
    return speed;
  }
  striker() {
    // GetWhoStrikesFirst without chosen moves. 0 is the AI, 1 or 2 is not.
    const mine = this.speed(this.me),
      theirs = this.speed(this.foe);
    if (mine === theirs) return this.random() & 1 ? 2 : 0;
    return mine < theirs ? 1 : 0;
  }
  // TypeCalc and AI_TypeCalc. The returned damage keeps the dual non-immunity glitch.
  typeCalc(move, user, defender, damage) {
    let flags = 0;
    if (move.number === this.k("MOVE_STRUGGLE")) return [damage, 0];
    if (user && this.types(user).includes(move.type))
      damage = Math.floor((damage * 15) / 10);
    const [first, second] = this.types(defender);
    if (defender.ability === "levitate" && move.type === this.k("TYPE_GROUND"))
      flags |= MISSED | NO_EFFECT;
    else
      for (const [attack, target, multiplier] of this.t.chart) {
        if (attack === this.k("TYPE_FORESIGHT")) {
          if (user && defender.volatiles.foresight) break;
          continue;
        }
        if (attack !== move.type) continue;
        const hits =
          Number(target === first) + Number(target === second && first !== second);
        for (let i = 0; i < hits; i++) {
          damage = Math.floor((damage * multiplier) / 10);
          if (!damage && multiplier) damage = 1;
          if (!multiplier) flags = (flags | NO_EFFECT) & ~(SUPER | RESISTED);
          else if (move.power && !(flags & NO_EFFECT)) {
            const [gain, lose] = multiplier === 20 ? [SUPER, RESISTED] : [RESISTED, SUPER];
            flags = flags & lose ? flags & ~lose : flags | gain;
          }
        }
      }
    if (defender.ability === "wonderguard" && !(flags & SUPER) && move.power)
      flags |= user ? MISSED : NO_EFFECT;
    return [damage, flags];
  }
  // CalculateBaseDamage for a single battle in the Frontier without a critical hit.
  baseDamage(move, user, target) {
    const k = this.k,
      half = (x) => Math.floor(x / 2),
      more = (x) => Math.floor((150 * x) / 100);
    const type = move.type;
    if (type === PHYSICAL) return 2;
    const physical = type < PHYSICAL;
    const item = this.item(user.item),
      guard = this.item(target.item);
    let power = move.power;
    let attack = user.storedStats[physical ? "atk" : "spa"];
    let defense = target.storedStats[physical ? "def" : "spd"];
    const is = (p, ...names) => names.includes(id(p.species.name));
    if (physical && ["hugepower", "purepower"].includes(user.ability)) attack *= 2;
    if (this.t.typed.get(item.effect) === type)
      attack = Math.floor((attack * (item.param + 100)) / 100);
    if (physical) {
      if (item.effect === k("HOLD_EFFECT_CHOICE_BAND")) attack = more(attack);
      if (guard.effect === k("HOLD_EFFECT_METAL_POWDER") && is(target, "ditto")) defense *= 2;
      if (item.effect === k("HOLD_EFFECT_THICK_CLUB") && is(user, "cubone", "marowak"))
        attack *= 2;
      if (user.ability === "hustle") attack = more(attack);
      if (user.ability === "guts" && user.status) attack = more(attack);
      if (target.ability === "marvelscale" && target.status) defense = more(defense);
    } else {
      if (item.effect === k("HOLD_EFFECT_DEEP_SEA_TOOTH") && is(user, "clamperl")) attack *= 2;
      if (guard.effect === k("HOLD_EFFECT_DEEP_SEA_SCALE") && is(target, "clamperl"))
        defense *= 2;
      if (item.effect === k("HOLD_EFFECT_LIGHT_BALL") && is(user, "pikachu")) attack *= 2;
      if (target.ability === "thickfat" && [k("TYPE_FIRE"), k("TYPE_ICE")].includes(type))
        attack = half(attack);
      if (
        (user.ability === "plus" && target.ability === "minus") ||
        (user.ability === "minus" && target.ability === "plus")
      )
        attack = more(attack);
    }
    const sport = (name) => user.volatiles[name] || target.volatiles[name];
    if (type === k("TYPE_ELECTRIC") && sport("mudsport")) power = half(power);
    if (type === k("TYPE_FIRE") && sport("watersport")) power = half(power);
    const pinch = {
      overgrow: "TYPE_GRASS",
      blaze: "TYPE_FIRE",
      torrent: "TYPE_WATER",
      swarm: "TYPE_BUG",
    }[user.ability];
    if (pinch && type === k(pinch) && user.hp <= Math.floor(user.maxhp / 3))
      power = more(power);
    if (move.effect === k("EFFECT_EXPLOSION") && physical) defense = half(defense);
    let damage =
      scale(attack, 6 + user.boosts[physical ? "atk" : "spa"]) *
      power *
      (Math.floor((2 * user.level) / 5) + 2);
    damage = Math.floor(damage / scale(defense, 6 + target.boosts[physical ? "def" : "spd"]));
    damage = Math.floor(damage / 50);
    if (physical && user.status === "brn" && user.ability !== "guts") damage = half(damage);
    if (target.side.sideConditions[physical ? "reflect" : "lightscreen"]) damage = half(damage);
    if (physical) return Math.max(1, damage) + 2;
    const weather = this.weather(),
      fire = type === k("TYPE_FIRE"),
      water = type === k("TYPE_WATER");
    if (weather === "raindance")
      damage = fire ? half(damage) : water ? Math.floor((15 * damage) / 10) : damage;
    if (
      ["raindance", "sandstorm", "hail"].includes(weather) &&
      move.number === k("MOVE_SOLAR_BEAM")
    )
      damage = half(damage);
    if (weather === "sunnyday")
      damage = water ? half(damage) : fire ? Math.floor((15 * damage) / 10) : damage;
    if (fire && user.volatiles.flashfire) damage = Math.floor((15 * damage) / 10);
    return damage + 2;
  }
  predicted(slot, roll) {
    const move = this.move(slot);
    let base = this.baseDamage(move, this.me, this.foe);
    if (this.me.volatiles.charge && move.type === this.k("TYPE_ELECTRIC")) base *= 2;
    const [damage] = this.typeCalc(move, this.me, this.foe, base);
    return Math.max(1, Math.floor((damage * roll) / 100));
  }
  powerful(move) {
    const ignored = [
      "EXPLOSION",
      "DREAM_EATER",
      "RAZOR_WIND",
      "SKY_ATTACK",
      "RECHARGE",
      "SKULL_BASH",
      "SOLAR_BEAM",
      "SPIT_UP",
      "FOCUS_PUNCH",
      "SUPERPOWER",
      "ERUPTION",
      "OVERHEAT",
    ].map((x) => this.k("EFFECT_" + x));
    return move.power > 1 && !ignored.includes(move.effect);
  }
  // Scores in slot order, or 0 for a move that cannot be chosen.
  scores(slots) {
    this.slots = slots.map((s) => s.id);
    const score = slots.map((s) => (s.usable ? 100 : 0));
    this.rolls = slots.map(() => 100 - (this.random() % 16));
    this.result = 0;
    for (const script of SCRIPTS)
      slots.forEach((slot, index) => {
        if (!slot.pp) {
          score[index] = 0;
          return;
        }
        this.index = index;
        this.now = this.move(slot.id);
        this.score = score[index];
        let at = this.t.labels[script];
        for (let steps = 0; ; steps++) {
          if (steps > 1000) throw Error("AI script did not end " + script);
          const [name, args] = this.t.ops[at];
          if (name === "end") break;
          const jump = commands[name](this, ...args);
          at = jump ? this.t.labels[args[args.length - 1]] : at + 1;
        }
        score[index] = this.score;
      });
    return score;
  }
}
function scale(stat, stage) {
  return stage >= 6
    ? Math.floor((stat * (10 + 5 * (stage - 6))) / 10)
    : Math.floor((stat * 10) / (10 + 5 * (6 - stage)));
}
const effectOf = (c, slot) => c.move(slot).effect;
const has = (c, who, effect) =>
  (c.k(who) === 1 ? c.slots : c.memory.used).some((m) => effectOf(c, m) === c.k(effect));
const byNumber = (c) => {
  c.t.numbers ||= new Map(Object.values(c.t.moves).map((m) => [m.number, m]));
  return c.t.numbers.get(c.result) || { type: 0, power: 0, effect: 0 };
};
const ruled = (c, label, mask) =>
  c.t.data[label].slice(0, -1).some((v) => (v & mask) === c.result);
// Each function takes the thinker, then the arguments in the script. A true
// return jumps to the final argument.
const commands = {
  goto: (c, to) => true,
  end: (c) => false,
  score: (c, n) => {
    c.score = Math.max(0, c.score + c.k(n));
  },
  if_random_less_than: (c, n, to) => c.random() % 256 < c.k(n),
  if_hp_less_than: (c, p, n, to) => c.percent(c.who(p)) < c.k(n),
  if_hp_more_than: (c, p, n, to) => c.percent(c.who(p)) > c.k(n),
  if_hp_equal: (c, p, n, to) => c.percent(c.who(p)) === c.k(n),
  if_hp_not_equal: (c, p, n, to) => c.percent(c.who(p)) !== c.k(n),
  if_status: (c, p, s, to) => (c.status1(c.who(p)) & c.k(s)) !== 0,
  if_not_status: (c, p, s, to) => (c.status1(c.who(p)) & c.k(s)) === 0,
  if_status2: (c, p, s, to) => (c.status2(c.who(p)) & c.k(s)) !== 0,
  if_not_status2: (c, p, s, to) => (c.status2(c.who(p)) & c.k(s)) === 0,
  if_status3: (c, p, s, to) => (c.status3(c.who(p)) & c.k(s)) !== 0,
  if_not_status3: (c, p, s, to) => (c.status3(c.who(p)) & c.k(s)) === 0,
  if_side_affecting: (c, p, s, to) => (c.sideStatus(c.who(p)) & c.k(s)) !== 0,
  if_less_than: (c, n, to) => c.result < c.k(n),
  if_more_than: (c, n, to) => c.result > c.k(n),
  if_equal: (c, n, to) => c.result === c.k(n),
  if_equal_: (c, n, to) => c.result === c.k(n),
  if_not_equal: (c, n, to) => c.result !== c.k(n),
  if_move: (c, m, to) => c.now.number === c.k(m),
  if_in_bytes: (c, label, to) => ruled(c, label, 0xff),
  if_not_in_bytes: (c, label, to) => !ruled(c, label, 0xff),
  if_in_hwords: (c, label, to) => ruled(c, label, 0xffff),
  if_not_in_hwords: (c, label, to) => !ruled(c, label, 0xffff),
  if_user_has_no_attacking_moves: (c, to) => c.slots.every((m) => !c.move(m).power),
  get_turn_count: (c) => {
    c.result = c.battle.turn - 1;
  },
  get_curr_move_type: (c) => {
    c.result = c.now.type;
  },
  get_user_type1: (c) => {
    c.result = c.types(c.me)[0];
  },
  get_user_type2: (c) => {
    c.result = c.types(c.me)[1];
  },
  get_target_type1: (c) => {
    c.result = c.types(c.foe)[0];
  },
  get_target_type2: (c) => {
    c.result = c.types(c.foe)[1];
  },
  get_how_powerful_move_is: (c) => {
    c.result = 0;
    if (!c.powerful(c.now)) return;
    const damage = c.slots.map((m, i) =>
      c.powerful(c.move(m)) ? c.predicted(m, c.rolls[i]) : 0,
    );
    c.result = c.k(
      damage.some((d) => d > damage[c.index])
        ? "MOVE_NOT_MOST_POWERFUL"
        : "MOVE_MOST_POWERFUL",
    );
  },
  get_last_used_bank_move: (c, p) => {
    const last = c.who(p).lastMove;
    c.result = last && c.t.moves[last.id] ? c.move(last.id).number : 0;
  },
  get_move_type_from_result: (c) => {
    c.result = byNumber(c).type;
  },
  get_move_power_from_result: (c) => {
    c.result = byNumber(c).power;
  },
  get_move_effect_from_result: (c) => {
    c.result = byNumber(c).effect;
  },
  if_target_faster: (c, to) => c.striker() === 1,
  if_user_faster: (c, to) => c.striker() === 0,
  count_usable_party_mons: (c, p) => {
    c.result = c.who(p).side.pokemon.filter((m) => m.hp > 0 && !m.isActive).length;
  },
  get_ability: (c, p) => {
    c.result = c.guess(c.who(p));
  },
  if_ability: (c, p, a, to) => {
    c.result = c.checkAbility(c.who(p), c.k(a));
    return c.result === 1;
  },
  if_type_effectiveness: (c, n, to) => {
    let [damage] = c.typeCalc(c.now, c.me, c.foe, 40);
    damage = { 120: 80, 240: 160, 30: 20, 15: 10 }[damage] ?? damage;
    return damage === c.k(n);
  },
  // The cartridge tests equality with the whole mask, which no single status meets.
  if_status_in_party: (c, p, s, to) =>
    c.who(p).side.pokemon.some((m) => m.hp > 0 && c.status1(m) === c.k(s)),
  get_weather: (c) => {
    // With no weather the previous result survives.
    const name = {
      raindance: "AI_WEATHER_RAIN",
      sandstorm: "AI_WEATHER_SANDSTORM",
      sunnyday: "AI_WEATHER_SUN",
      hail: "AI_WEATHER_HAIL",
    }[c.battle.field.weather];
    if (name) c.result = c.k(name);
  },
  if_effect: (c, e, to) => c.now.effect === c.k(e),
  if_not_effect: (c, e, to) => c.now.effect !== c.k(e),
  if_stat_level_less_than: (c, p, s, n, to) => c.stage(c.who(p), s) < c.k(n),
  if_stat_level_more_than: (c, p, s, n, to) => c.stage(c.who(p), s) > c.k(n),
  if_stat_level_equal: (c, p, s, n, to) => c.stage(c.who(p), s) === c.k(n),
  if_can_faint: (c, to) =>
    c.now.power >= 2 && c.foe.hp <= c.predicted(c.slots[c.index], c.rolls[c.index]),
  if_has_move: (c, p, m, to) =>
    (c.k(p) === 1 ? c.slots : c.memory.used).some((x) => c.move(x).number === c.k(m)),
  if_has_move_with_effect: (c, p, e, to) => has(c, p, e),
  if_doesnt_have_move_with_effect: (c, p, e, to) => !has(c, p, e),
  if_any_move_disabled: (c, p, to) => Boolean(c.who(p).volatiles.disable),
  if_any_move_encored: (c, p, to) => Boolean(c.who(p).volatiles.encore),
  get_hold_effect: (c, p) => {
    c.result = c.who(p) === c.me ? c.item(c.me.item).effect : 0;
  },
  get_gender: (c, p) => {
    c.result = c.k(
      { M: "MON_MALE", F: "MON_FEMALE" }[c.who(p).gender] || "MON_GENDERLESS",
    );
  },
  is_first_turn_for: (c, p) => {
    c.result = Number(c.who(p).activeTurns <= 1);
  },
  get_stockpile_count: (c, p) => {
    c.result = c.who(p).volatiles.stockpile?.layers || 0;
  },
  if_not_double_battle: (c, to) => {
    c.result = 0;
    return true;
  },
  get_used_held_item: (c, p) => {
    const last = c.who(p).lastItem;
    c.result = last ? c.item(last).number & 0xff : 0;
  },
  get_protect_count: (c, p) => {
    c.result = Math.round(Math.log2(c.who(p).volatiles.stall?.counter || 1));
  },
  if_level_cond: (c, n, to) =>
    [c.me.level > c.foe.level, c.me.level < c.foe.level, c.me.level === c.foe.level][c.k(n)],
  if_target_not_taunted: (c, to) => !c.foe.volatiles.taunt,
  if_target_is_ally: (c, to) => false,
};

// AI_TrySwitchOrUseItem without items. Returns a Pokemon, "suitable" or null.
function switchTarget(c, party) {
  const { me, foe } = c;
  const bench = party.filter((p) => p !== me && p.hp > 0);
  if (!bench.length) return null;
  const blocked =
    me.volatiles.partiallytrapped ||
    me.volatiles.trapped ||
    me.volatiles.ingrain ||
    ["shadowtag", "arenatrap"].includes(foe.ability) ||
    ([me.ability, foe.ability].includes("magnetpull") && me.hasType("Steel"));
  if (blocked) return null;
  const strong = (p, slot) =>
    c.typeCalc(c.move(slot.id), null, foe, 40)[1] & SUPER && c.move(slot.id).power;
  if (me.volatiles.perishsong?.duration === 1) return "suitable";
  if (foe.ability === "wonderguard" && !me.moveSlots.some((m) => strong(me, m)))
    for (const p of bench)
      for (const slot of p.moveSlots) if (strong(p, slot) && c.random() % 3 < 2) return p;
  const last = me.attackedBy.at(-1);
  const landed = last && c.t.moves[last.move] ? c.move(last.move) : null;
  const effective = me.moveSlots.some((m) => strong(me, m));
  if (landed?.power && !(effective && c.random() % 3)) {
    const ability = { 10: "flashfire", 11: "waterabsorb", 13: "voltabsorb" }[landed.type];
    if (ability && me.ability !== ability)
      for (const p of bench) if (p.baseAbility === ability && c.random() & 1) return p;
  }
  const find = (flag, modulo) => {
    if (!landed?.power) return null;
    for (const p of bench)
      if (c.typeCalc(landed, null, p, 40)[1] & flag)
        for (const slot of p.moveSlots)
          if (strong(p, slot) && c.random() % modulo === 0) return p;
    return null;
  };
  if (
    me.status === "slp" &&
    me.ability === "naturalcure" &&
    me.hp >= Math.floor(me.maxhp / 2)
  ) {
    if (!landed?.power && c.random() & 1) return "suitable";
    const p = find(NO_EFFECT, 1) || find(RESISTED, 1);
    if (p) return p;
    if (c.random() & 1) return "suitable";
  }
  for (const slot of me.moveSlots) if (strong(me, slot) && c.random() % 10) return null;
  if (Object.values(me.boosts).reduce((n, b) => n + Math.max(0, b), 0) > 3) return null;
  return find(NO_EFFECT, 2) || find(RESISTED, 3);
}

// GetMostSuitableMonToSwitchInto. It prefers the member that takes the most damage
// from the opponent's own types, among those holding a super effective move.
function suitable(c, party) {
  const { me, foe } = c;
  const bench = party.filter((p) => p !== me && p.hp > 0);
  let open = [...bench];
  while (open.length) {
    let best = null,
      most = 0;
    for (const p of open) {
      let damage = 10;
      const [a, b] = c.types(foe),
        [first, second] = c.types(p);
      for (const type of [a, b])
        for (const [attack, target, multiplier] of c.t.chart)
          if (attack === type) {
            if (target === first) damage = Math.floor((damage * multiplier) / 10);
            if (target === second && first !== second)
              damage = Math.floor((damage * multiplier) / 10);
          }
      damage &= 0xff;
      if (damage > most) {
        most = damage;
        best = p;
      }
    }
    if (!best) break;
    if (best.moveSlots.some((m) => c.typeCalc(c.move(m.id), me, foe, 40)[1] & SUPER))
      return best;
    open = open.filter((p) => p !== best);
  }
  // The fallback measures the last move used in battle with the outgoing member's stats.
  const last = c.battle.lastMove && c.t.moves[c.battle.lastMove.id];
  let best = null,
    most = 0;
  for (const p of bench)
    for (const slot of p.moveSlots) {
      const move = c.move(slot.id);
      if (move.power === 1) continue;
      const damage = c.typeCalc(move, me, foe, c.baseDamage(last || move, me, foe))[0];
      if (damage > most) {
        most = damage & 0xff;
        best = p;
      }
    }
  return best || bench[0];
}

const memories = new WeakMap();
// Public ability announcements apply to the current occupant of a battle slot.
// Reset on switch so an outgoing member cannot lend its ability to the next.
function revealedAbility(side) {
  const slot = side.foe.id + "a:";
  let ability = null;
  for (const line of side.battle.log) {
    const parts = line.split("|");
    if (!parts[2]?.startsWith(slot)) continue;
    if (["switch", "drag", "replace"].includes(parts[1])) ability = null;
    if (parts[1] === "-ability") ability = id(parts[3]);
  }
  return ability;
}
function think(tables, side, rng, options = {}) {
  let memory = memories.get(side);
  if (!memory) memories.set(side, (memory = { party: [...side.pokemon], foe: null, used: [] }));
  const c = new Thinker(tables, side, rng, memory);
  if (options.remember) c.revealed = revealedAbility(side);
  if (memory.foe !== c.foe) Object.assign(memory, { foe: c.foe, used: [] });
  const last = c.foe.lastMove?.id;
  if (last && tables.moves[last] && !memory.used.includes(last) && memory.used.length < 4)
    memory.used.push(last);
  return c;
}
function slotsOf(active, me) {
  return active.moves.map((m) => ({
    id: m.id,
    usable: !m.disabled && m.pp !== 0,
    pp: m.pp !== 0,
  }));
}
function choose(tables, side, rng, options = {}) {
  const request = side.activeRequest;
  if (!request || request.wait) return null;
  const command = (p) => "switch " + (side.pokemon.indexOf(p) + 1);
  const c = think(tables, side, rng, options);
  if (request.forceSwitch?.some(Boolean)) {
    if (!side.pokemon.some((p) => p.hp > 0 && !p.isActive)) return "pass";
    return command(suitable(c, c.memory.party));
  }
  const active = request.active?.[0];
  if (!active) return null;
  // Locked and recharging members have no decision to make.
  if (active.moves.length === 1 && c.me.moveSlots.length > 1) return "move 1";
  if (!active.trapped) {
    const target = switchTarget(c, c.memory.party);
    if (target) return command(target === "suitable" ? suitable(c, c.memory.party) : target);
  }
  const slots = slotsOf(active, c.me);
  if (!slots.some((s) => s.usable)) return "move 1";
  const scores = c.scores(slots);
  const top = Math.max(...scores);
  const best = scores.flatMap((s, i) => (s === top ? [i] : []));
  return "move " + (best[c.random() % best.length] + 1);
}
module.exports = {
  load,
  choose,
  scores: (tables, side, rng, options = {}) => {
    const c = think(tables, side, rng, options);
    return c.scores(slotsOf(side.activeRequest.active[0], c.me));
  },
};
