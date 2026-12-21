# Frontier rules and validation targets

This is a source audit and proposed experiment contract. No tournament or optimization results are reported. Source inspection used pret/pokeemerald commit `6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516`.

## Recommended first ruleset

Use Generation III battle mechanics and an Emerald Level 50 acquisition scenario. The six-member candidate is an owned roster. A facility entry is a separate selection from that roster. Registration persists through the challenge. Level 50 eligibility must reject over-level specimens, rather than silently downscaling them. Open Level is a separate scenario whose opponent level has a floor of 60.

For an initial implementation, label the engine result “Emerald-inspired Dome” until facility state transitions, legal observations, opponent generation, bracket resolution and tie handling have reference tests. The alternative custom Gen IV scenario adds species and the move-specific physical/special split, changing both the battle and acquisition questions. It needs a distinct ruleset identifier, datasets and validation suite. Gen IV species cannot be inserted into authentic Emerald.

## Facility contracts

| Environment | Entry and battle contract | Main outcome | Required reference tests |
|---|---|---|---|
| Tower singles | Select three, keep registration fixed for the challenge, preserve the actual game's opponent schedule and healing boundaries | Probability of reaching a preregistered streak target | Registration, duplicate species/items, banned species, legal levels, seven-battle boundaries, opponent generation, loss/reset |
| Dome singles | Register three, choose an ordered pair per match, sixteen entrants and four elimination rounds | Tournament victory probability | All six ordered pairs, exactly four wins to title, pair selected only from registration, scouting visibility, recovery, ties and bracket advancement |
| Arena | Ordered three, switching restrictions and judgment after three turns | Challenge completion probability | Forced replacement order, move-specific switching effects, early KO, judgment timing, Mind/Skill/Body scores, tied judgment |
| Palace | Nature-dependent autonomous move selection, including low-HP behavior and unavailable categories | Challenge completion probability | All 25 natures, category boundaries, HP threshold, sleep, PP exhaustion, fallback/incapacity and player switching |

These summaries are contracts for tests, not an assertion that each mechanic has already been implemented. Shared item/species restrictions and healing should be extracted from the exact entry scripts before declaring authentic support.

### Dome details that change the experiment

`include/constants/battle_dome.h` defines two battle participants per trainer and four rounds. The registered parties use `FRONTIER_PARTY_SIZE`, three. `src/battle_dome.c` implements `SelectOpponentMons_Good`, `SelectOpponentMons_Bad` and `SelectOpponentMonsFromParty`. A policy that sees an opponent's full set, IVs or chosen pair has additional information beyond ordinary scouting. Construct observations from the displayed information, keeping hidden battle state outside the player interface.

`ResolveDomeRoundWinners` delegates NPC outcomes to `DecideRoundWinners`. Those matches use a heuristic, and the Frontier Brain always wins its NPC matches. Playing every bracket match through Showdown therefore defines a custom tournament. Keep that option as an explicit flag, with separate results. `GetPlayerSeededBeforeOpponent` exposes another tie-related ordering dependency that needs a fixture before authentic tie resolution is claimed.

### Arena judgment

`src/battle_arena.c` compares Mind, Skill and Body independently. A category win awards two points and a tie one. Body uses integer `currentHP * 100 / HP_at_start`, so maximum HP is the wrong denominator when a Pokémon enters the judged interval damaged. Preserve integer rounding. Skill scoring distinguishes failures, effectiveness and other outcomes. Exhaustively verify the scoring table against the source instead of approximating it with damage dealt.

### Palace behavior

`gBattlePalaceNatureToMoveGroupLikelihood` in `src/battle_script_commands.c` contains the nature table. `src/battle_gfx_sfx_util.c` selects Attack, Defense or Support, filters by remaining PP, then calls the battle AI. When the selected category is unavailable, it can select another move with a 50% incapacity chance. The source tracks low-HP behavior in `palaceFlags`, with sleep-related conditions. Test those transitions directly. A simple nature-weighted random move picker does not reproduce this logic.

Player strength in Palace concerns entry composition and permitted switching. P0–P3 must not override the autonomous move selector. Nature simultaneously changes stats and behavior, so acquisition acceptance rules need both effects.

## Engine comparison

| Engine approach | Benefit | Cost and limitation | Acceptance gate |
|---|---|---|---|
| Existing Showdown stream plus facility adapter | Reuses seeded battles and repository integration | Existing Gen IX datasets and damage estimator cannot certify Gen III. Facility wrapper needs new tests | Per-generation move/set legality, seeded replay and reference fixtures |
| pret source as reference, with an emulator harness | Can validate cartridge-specific rules and timing | Requires a reproducible build and much more integration work | Match the selected ROM revision, extract deterministic traces and compare observable state |
| Keep existing team simulator unchanged | Retains current reproducible study | Fails the generation, acquisition and facility requirements | Fails this project's gate |

Prefer the Showdown adapter for an explicitly limited pilot, with pret as the facility oracle. This recommendation changes if differential fixtures reveal mechanics that cannot be represented faithfully. No speed comparison has been measured. The repository's existing note explains why it uses seeded BattleStream instead of a server-mediated poke-env run. A separate current engine/API audit is still needed before implementing the adapter.

## Expansion design

Factory needs a rental-state representation, visible offers and swaps, with an acquisition cost of zero for those rentals. Pike needs room-state observations, encounter transitions and persistent health. Pyramid adds an inventory and persistent PP. Conventional singles and doubles need separate entry sizes, targets, legality clauses and action spaces. Do not report transfer between facilities until their observations, recovery boundaries and payoff definitions are fixed.

Acquisition realism requires its own legality layer. Simulator acceptance cannot establish that six legal sets can coexist on one save with its available TMs, tutors, held items, breeding parents, trade partners and legendary encounters. Record both set legality and a resource ledger for the full roster.

## Primary sources

All links identify the inspected revision.

- [Dome implementation](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_dome.c)
- [Dome constants](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/include/constants/battle_dome.h)
- [Arena implementation](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_arena.c)
- [Palace selection](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_gfx_sfx_util.c)
- [Palace probabilities and state changes](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_script_commands.c)
- [Frontier levels and opponent generation](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/battle_tower.c)
- [Party entry validation](https://github.com/pret/pokeemerald/blob/6794a61d4d2d1efdc5a8002bd0fd05ac2a06f516/src/party_menu.c)
