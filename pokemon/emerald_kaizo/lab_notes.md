# Emerald Kaizo IV Lab Notes

## Purpose

This lab studies whether catching several wild Pokemon is worth the time in
Emerald Kaizo. The useful output is not a universal "good IV" percentile. It
is a decision model for a particular species, role, encounter method, and
play style.

The analysis uses the documented Gen III IV model. It reads no ROM file, and
it assumes no Kaizo-specific behavior beyond what the hack's published listing
and its creator describe.

## What the model leaves open

A target needs a species, location, acceptable natures, ability and relevant
stats. The worked Sandshrew case below supplies these, but does not establish
which stat thresholds change a battle outcome. Hidden Power would need a
separate rule based on IV bit patterns.

The cost also depends on what the player counts. Successfully caught Sandshrew,
grass encounters, ball throws and walking steps have different probabilities.
None gives minutes of play without a timing model. A Nuzlocke or an
RNG-manipulation run would need different assumptions about allowed catches.

The ROM version remains unverified. Sources may describe the published v2.1
build, the later 1.1 patch or another repack.

## Current Decision Model

The baseline treats one successfully obtained target Pokemon as one candidate.
Each of six IVs is independent and uniform on 0..31. This gives
`32^6 = 1,073,741,824` possible IV vectors.

For a success probability `p` under independent candidates:

- Expected candidates: `1 / p`.
- Probability of success by `n`: `1 - (1 - p)^n`.
- Candidates for confidence `1 - alpha`:
  `ceil(log(alpha) / log(1 - p))`.

The exact geometric result is preferable to a concentration bound when `p` is
known under the model. Clopper-Pearson is used only for a finite Monte Carlo
estimate of `p`.

## Results So Far

Under the baseline model:

| Acceptance rule | Probability | Expected candidates | 95% confidence |
|---|---:|---:|---:|
| One chosen nature | 4% | 25 | 74 |
| Either of two role-appropriate natures | 8% | 12.5 | 36 |
| Two relevant IVs >= 16 | 25% | 4 | 11 |
| Two relevant IVs >= 16 plus either of two natures | 2% | 50 | 149 |
| Previous rule plus one preferred ability of two | 1% | 100 | 299 |
| All six IVs >= 16 | 1.5625% | 64 | 191 |

The all-six rule is not automatically a sensible target. It can be easier than
a role-aware rule that also requires a useful nature and ability, while still
selecting the wrong battle profile.

## Research Findings

- Gen III IVs range from 0 through 31.
- There are 25 natures. One exact nature has marginal probability 1/25.
- A non-neutral nature raises one non-HP stat by 10% and lowers another by 10%.
- For a two-ability species, one desired normal ability is usually a 1/2
  marginal event, but Kaizo changes species data and must be checked per
  species.
- In Emerald and later Gen III games, a lead Pokemon with Synchronize gives a
  50% chance to force its nature on a wild encounter. For one desired nature,
  the marginal chance is therefore 52% before frame effects.
- Gen III Hidden Power type and power depend on IV bit patterns.
- The base Emerald wild-generation source passes `USE_RANDOM_IVS` for ordinary
  land and fishing Pokemon.
- Emerald uses a deterministic 32-bit linear-congruential RNG. Grass entry,
  movement, NPCs, lead abilities, and encounter timing change the RNG state.
- Repeating a soft reset with the same timing can repeat the same candidate.
  The independent geometric model is not a frame-accurate model.
- The Kaizo creator documents removed EV gains; this lab has not checked that
  behavior in the game's code.
- The published ROMHacking.net entry describes Emerald Kaizo v2.1, released on
  14 March 2020.
- The public SHF-Kaizo-Patches repository contains an `Emerald Kaizo 1.1.bps`
  patch described as a later update.
- RomHackDex exposes species-specific Emerald Kaizo location, method, rate, and
  level rows. This is more useful for a target-species analysis than a generic
  route summary.
- Nuzlocke Tracker summarizes encounters and boss planning, but its readable
  page did not expose complete raw slot tables or percentages for the early
  routes during this research pass.


## Validation Log

The analysis lives in `iv_analysis.py`, the parameterized role
query lives in `role_query.py`, and the generated report is
`iv_analysis.md`.

- Exact IV-sum distribution mass equals `32^6`.
- Exact IV-sum distribution is symmetric around sum 93.
- Exact mean six-IV sum is 93.
- Known threshold: all six IVs >= 16 has probability `1/64`.
- Known 95% geometric catch count for `p = 1/64` is 191.
- Clopper-Pearson beta inversion passes edge-case tests.
- Seeded simulation is reproducible.
- One million-candidate simulation produces a two-sided 95% exact interval for
  each displayed estimate.
- A separate 1,000-replicate coverage check for `p = 1/64` covered the true
  probability in 964 intervals, or 96.4%.

## Worked calculations

`role_query.py` accepts nature sets, relevant IV counts and thresholds, ability
requirements, species share, encounter-check and capture probabilities,
Synchronize, and a desired probability of finding a match. Its default example
requires two acceptable natures, two IVs at least 16 and one of two abilities.
That gives a 1% acceptance probability, 100 attempts on average and 299 attempts
for a 95% chance of success.

### Early-level stat sanity

`gen3_stats.py` uses the zero-EV Generation III stat formulas. For Kaizo
Sandshrew's base Attack 75 and Defense 85, it gives:

| Stat scenario | IV 0 | IV 31 | Difference |
|---|---:|---:|---:|
| Attack, level 6, boosted nature | 15 | 16 | 1 |
| Defense, level 6, boosted nature | 16 | 18 | 2 |
| Attack, level 22, boosted nature | 41 | 48 | 7 |
| Defense, level 22, boosted nature | 46 | 53 | 7 |

The level-6 differences are one or two stat points. Whether those points
justify more catches depends on a battle threshold, such as surviving an
extra hit. This calculation does not test those thresholds.

### Capture-adjusted Sandshrew case

`capture.py` uses the Gen III source routine's
integer rounding, ball bonuses, status multipliers, and four shake checks.

Scenario: Sandshrew with catch rate 255, maximum HP 22, an ordinary Poké Ball,
and the quality rule above.

| Capture state | Modified value | Per-ball probability | Expected balls |
|---|---:|---:|---:|
| Full HP, no status | 85 | 33.6947% | 2.97 |
| Half HP, no status | 170 | 78.4617% | 1.27 |
| 1 HP, no status | 247 | 99.9939% | 1.00 |
| 1 HP, paralysis | 370, automatic | 100% | 1.00 |

Suppose the player throws one ball per Sandshrew encounter and abandons any
failed catch. Combining the full-HP per-ball probability with the 2% quality
rule and 20% Route 102 species share gives:

- Acceptance probability per grass encounter: `0.1347787%`.
- Expected grass encounters: `741.96`.
- Grass encounters for 95% confidence: `2,222`.

At half HP, the corresponding values are approximately 0.3138468%, 318.63,
and 954. These are deliberately scenario-specific. A real playthrough can
weaken the target, inflict status, use a different ball, or lose encounters to
failed throws and battle risk.

### Grass steps versus encounter events

Question: How many steps, rather than encounter events, does this represent?

Evidence: The base Emerald source uses `MAX_ENCOUNTER_RATE = 2880` and
multiplies a map's land encounter rate by 16 before comparing it with a random
value. A base Route 102 encounter rate of 20 therefore gives `20 * 16 / 2880 =
1/9` per eligible step before bike, repel, flute, ability, and metatile effects.
The Kaizo map rate is not verified by the documented inputs used here.

Using that base-mechanics scenario with the full-HP Poké Ball probability
and the same one-ball-then-leave policy:

- Acceptance probability per eligible step: `0.0149754%`.
- Expected eligible steps: `6,677.61`.
- Eligible steps for 95% confidence: `20,003`.

At half HP, the corresponding values are approximately 0.0348719%, 2,867.64,
and 8,590. These are not claims about Emerald Kaizo's exact step rate;
they show why encounter events and walking time must remain separate units.

### Worked early target: Sandshrew

Question: What does a sensible normal-play target look like in the early game?

Evidence: RomHackDex lists Sandshrew in Route 102 grass at 20%, level 6, with
one ability, Sand Veil, and Kaizo base stats of 75 Attack and 85 Defense. It
also lists a 255 catch rate. This calculation assumes every encountered
Sandshrew is caught; the capture-adjusted case above uses a different policy.

The Route 102 grass table has 12 slots: Meowth 20%, Sandshrew 20%, Nidoran
male 10%, Electrike 10%, Hoothoot 10%, Gulpin 10%, Spinarak 5%, Spoink 5%,
Farfetch'd 4%, Ralts 4%, Minun 1%, and Pikachu 1%. All are listed at level 6
except Spinarak at level 7, Ralts at level 4, and Minun/Pikachu at level 5.

Rule: Accept Adamant or Impish, require Attack and Defense IVs >= 16, and do
not filter ability. This is a physical and defensive role example, not a claim
that those are the only good choices.

Result among successfully obtained Sandshrew:

- Acceptance probability: `2/25 * (16/32)^2 = 2%`.
- Expected Sandshrew catches: 50.
- Sandshrew catches for 95% confidence: 149.

Result among all Route 102 grass encounters, using the listed 20% species
share and assuming capture succeeds:

- Acceptance probability: `20% * 2% = 0.4%`.
- Expected grass encounters: 250.
- Grass encounters for 95% confidence: 748.

The 95% target is a stopping probability, not a recommendation to spend 748
encounters. Choosing a stopping point needs the value of the improved
Sandshrew in particular battles and the time each attempt costs. Neither is
measured here.

## Next Experiments

- Identify which published Kaizo version each source describes before combining
  encounter tables and map-specific slot weights.
- Compare the computed stats against battle thresholds rather than generic
  percentiles.
- Add Hidden Power predicates when a role depends on that move.
- Verify Kaizo's route slots and encounter rates before interpreting the
  base-Emerald step calculation as a Kaizo result.
- Compare capture policies, including repeated throws, with their time and
  battle risks.
- Add a deterministic Emerald LCG sequence model only after the ROM build and
  encounter timing are identified.

## Sources

- [Bulbapedia: Individual values](https://bulbapedia.bulbagarden.net/wiki/Individual_values)
- [Bulbapedia: Stat](https://bulbapedia.bulbagarden.net/wiki/Stat)
- [Bulbapedia: Nature](https://bulbapedia.bulbagarden.net/wiki/Nature)
- [Bulbapedia: Catch rate](https://bulbapedia.bulbagarden.net/wiki/Catch_rate)
- [Bulbapedia: Personality value](https://bulbapedia.bulbagarden.net/wiki/Personality_value)
- [Bulbapedia: Synchronize](https://bulbapedia.bulbagarden.net/wiki/Synchronize_(Ability))
- [Bulbapedia: Hidden Power calculation](https://bulbapedia.bulbagarden.net/wiki/Hidden_Power_(move)/Calculation)
- [ROMHacking.net: Emerald Kaizo v2.1](https://www.romhacking.net/hacks/4291/)
- [PokéCommunity: creator thread](https://www.pokecommunity.com/threads/pokemon-emerald-kaizo.395830/)
- [pret/pokeemerald: wild encounter generation](https://raw.githubusercontent.com/pret/pokeemerald/master/src/wild_encounter.c)
- [pret/pokeemerald: capture routine](https://raw.githubusercontent.com/pret/pokeemerald/master/src/battle_script_commands.c)
- [pret/pokeemerald: RNG implementation](https://raw.githubusercontent.com/pret/pokeemerald/master/src/random.c)
- [TASVideos: Gen 3 RNG mechanics](https://tasvideos.org/GameResources/GBA/PokemonGen3/RNG)
- [SHF-Kaizo-Patches](https://github.com/CreamElDudJafar/SHF-Kaizo-Patches)
- [RomHackDex: Emerald Kaizo Pokedex](https://romhackdex.net/emerald-kaizo/pokedex/)
- [RomHackDex: Sandshrew](https://romhackdex.net/emerald-kaizo/pokedex/sandshrew/)
- [RomHackDex: Route 102](https://romhackdex.net/emerald-kaizo/locations/route-102/)
- [Nuzlocke Tracker: Emerald Kaizo guide](https://nuzlocketracker.org/guides/emerald-kaizo)
- [Third-party itch reupload metadata](https://pokemongba.itch.io/pokemon-kaizo-emerald)
