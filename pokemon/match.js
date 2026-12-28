"use strict";
// The one way a battle is set up and played to the end, whoever plays it.

// Battles of one simulator. `sim` is Showdown's own module.
function battles({Battle, Dex}) {
  // Cartridge opponents carry plain PP. An entrant may have used PP Ups.
  class Match extends Battle {
    start() {
      for (const side of this.sides) for (const p of side.pokemon) if (p.set.plainPP) {
        p.ppUps.fill(0);
        for (const slot of p.baseMoveSlots) slot.pp = slot.maxpp = this.dex.moves.get(slot.id).pp;
        p.moveSlots = p.baseMoveSlots.slice();
      }
      super.start();
    }
  }
  // The custom format is a debugging one, whose public log gives exact HP. With `exact` false it shows 48ths, as a player sees.
  // `rules` can also be a format of Showdown, such as gen3ou. Then its clauses hold in the battle too, such as one foe asleep at a time.
  return function begin({rules, seed, team, rival}, exact = true) {
    const book = Dex.formats.get(rules);
    if (book.exists) return new Match({formatid: book.id, seed, p1: {name: "p1", team: structuredClone(team)}, p2: {name: "p2", team: structuredClone(rival)}});
    const formatid = `gen${Dex.mod(rules).gen}customgame`;
    return new Match({formatid, format: {...Dex.formats.get(formatid), mod: rules, ...exact ? {} : {debug: false}}, seed,
      p1: {name: "p1", team: structuredClone(team)}, p2: {name: "p2", team: structuredClone(rival)}});
  };
}
// Plays on until the end or past turn `turns`. `ask(i)` gives the command of side i. Hidden trapping or Imprison appears only after a refused choice,
// so a refused side is asked again. After four refusals `refused(i, command, error)` is told, and unless it throws, the simulator chooses.
// `look` is called before each choice.
function drive(b, turns, ask, {look, refused} = {}) {
  let n = 0;
  const last = b.turn + 4 * turns;
  for (; !b.ended && b.turn <= turns; b.commitChoices()) {
    if (n++ > last + 100) throw Error("Too many requests");
    look?.(b);
    const picks = b.sides.map((s, i) => s.activeRequest && !s.activeRequest.wait ? ask(i) : null);
    b.sides.forEach((side, i) => {
      for (let tries = 1; picks[i] && !side.choose(picks[i]); tries++) {
        const error = side.choice.error;
        if (tries > 5) throw Error(`${picks[i]}: ${error}`);
        picks[i] = ask(i);
        if (tries > 3) { refused?.(i, picks[i], error); picks[i] = "default"; }
      }
    });
  }
}
module.exports = {battles, drive};
