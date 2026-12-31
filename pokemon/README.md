# Pokémon

Dark, Electric, Fighting, Flying, Ground, Ice and Poison. With a move of each type, you can hit all 18 single types for super-effective damage. Drop any one and you lose coverage. There are ten sets of seven that work, and no set of six does. Fighting and Ground appear in all ten. What else hits Normal or Electric for double damage?

[Paper](https://github.com/arclabs561/games/releases/latest/download/pokemon.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/pokemon-phone.pdf) · [What changed in the player and team search](CHANGELOG.md)

Now face a Water/Ground Pokémon with those seven attacks. Electric cannot hurt it. Ice hits Ground for twice the damage, but Water halves it again. None of the seven is super-effective. Covering each type separately does not cover every combination.

Smogon's [threatlist guide](https://www.smogon.com/smog/issue40/identifying-threats) starts with the type chart, then checks the moves and partners of actual opponents. A Fighting-type carrying Knock Off can punish the Psychic- or Ghost-type meant to answer it. The [team study](#the-best-team-of-six) below asks how far damage models get without most of those choices.

On defense, give each attacking type one hit. Steel/Fairy takes the least total damage among typings that exist in the games. One extra Ground hit makes Steel/Flying better. The [chart note](results/chart.md#defense-depends-on-the-attacks) finds the exact point where they exchange places.

![The Generation 6 type chart: attacking types down the side, defending types across the top. Colored cells are 2 (red), 1/2 (light blue) and 0 (black); blank cells are 1.](figures/type-chart.svg)

*The Generation 6 chart, written by `figures.py`. Each row is an attacking type. Only 120 of the 324 cells are not neutral, and the table is not symmetric.*

## Rules as modeled

- **The chart.** `pokemon_types.py` holds the Generation 6 chart: 18 types, and the multiplier when each attacks each. `chart(g)` gives the chart of any generation (below). A move against a Pokémon with two types gets the product of the two multipliers, so it can be 4, 2, 1, 1/2, 1/4 or 0.
- **Typings.** A typing is one type or a pair, 171 in all. The analyses use either all 171, or those that some Pokémon or form has in a given generation (146 as of Generation 7, 162 as of Generation 9).
- **Chart and notebook only.** Base stats, abilities, moves, items, the bonus for a move of the user's own type and Terastallization are not modeled, except that the notebook's Pokémon scores use the total of the base stats. A typing attacks with its own types. The [team study](results/team-study.md) adds moves, abilities and stats.
- **Arbitrary scores.** The notebook's coverage score and its attack and defense scores are sums chosen for simplicity; its rankings of Pokémon depend on them, and are not facts about the games.

## Results

The last column links the note in [`results/`](results/README.md) with the detail.

| Result | How it is known | Detail |
|---|---|---|
| No set of six attacking types is super-effective against every type; ten sets of seven are, and Fighting and Ground are in all ten. | Exact: every set, checked a second time against the chart directly | [chart](results/chart.md) |
| Among existing typings, Steel/Fairy takes the least damage summed over the 18 attacking types: 53/4, against 18 for a type with no weaknesses or resistances. It holds from Generation 6 to 9. In Generations 2 to 5 the least is Flying/Steel's 12 of 17; in Generation 1, 14 of 15, shared by Psychic and Electric/Flying. | Exact | [chart](results/chart.md) |
| Attack game: the attacker can guarantee an average multiplier of 4158/3979 ≈ 1.045, with a unique equilibrium led by Ground (attacker) and Normal (defender). Over all 171 defending typings the value is 13207/13501 ≈ 0.978. | Exact: LP support, then fractions and a uniqueness certificate | [games](results/games.md) |
| Duel game: unique equilibrium on 11 types, led by Steel 627/2653 ≈ 0.236; the 7 types left out and every weight match Schmitz (2021) to three decimals. | Exact; agrees with a cited source | [games](results/games.md) |
| Duel over all 171 typings: unique, on 23 typings led by Electric/Flying (12.9%). Schmitz (2023) reports 27 typings led by Water/Flying; both of his leaders lose against this equilibrium. | Exact; disagrees with a cited source, cause unknown | [games](results/games.md) |
| Log-ratio game: unique at k = 1; for k = 2, 3, 4, 6 and 10 the optimal strategies form a segment, along which Ghost's weight runs from 0 to a bound such as 5/79. | Exact, with the segment proved | [games](results/games.md) |
| 16 rock-paper-scissors triangles of super-effective types, 5 of them with each type also resisting the one it hits. | Exact, by two methods | [games](results/games.md) |
| The ranking part of the chart carries 14/297 (4.7%) of its squared norm with k = 1 and 89/1701 (5.2%) with k = 2; Steel ranks first. | Exact, checked against least squares | [ranking](results/ranking.md) |
| Equilibrium weight against usage on `gen9ou`: Spearman's ρ is 0.08, against 0.40 for the number of Pokémon with each typing. The difference, Δρ, is −0.32, with interval −0.56 to −0.08, so the count ranks usage better. | Bootstrap over typings, 10,000 resamples, seed 0, 95% interval (plan P1) | [usage-test](results/usage-test.md) |
| Fighting/Ice has the most conflicting types; Ground/Ice and Fighting/Ice attack best; Ice/Rock defends worst. | Exact, given the notebook's sums | `pokemon.ipynb` |
| Keep the same 21 final starter species. The notebook's percentile sum puts Empoleon first with all forms as its reference. Using only starters for the stat percentile puts Infernape first and reverses 35 of 210 pairwise orders. | Deterministic sensitivity check, independently checked with exact midranks | [score sensitivity](results/score-sensitivity.md) |
| Teams of six from the 40 most used Pokémon of `gen9ou`, under perfect switching: the team game over all 3,838,380 teams has an equilibrium on 3, 11, 11, 15 and 11 teams at levels 1 to 5 (types, moves, abilities, stats, simulator). No team scores above 0 against it. | Exact: double oracle, then every team checked in rationals; level 5's matchups are simulated (50 battles per pair, seed 0) | [team-study](results/team-study.md) |
| The share of the Pokémon matchups that one ranking explains rises from 12.7% (types) to 22.4% (stats) and 22.0% (simulator, 21.5% to 22.3%). Rankings: τ = 0.01 between types and stats, 0.86 (0.84 to 0.86) between stats and the simulator. | Exact for levels 1 to 4; bootstrap over battles for level 5 | [team-study](results/team-study.md) |
| In full simulated battles among 63 teams, the equilibrium is unique, on 15 teams; the heaviest weighs 26.8% (20.4% to 32.2%). The six most used Pokémon, as one team, weigh 13.7%, though the perfect-switching models rank that team 55th to 62nd. | Simulated: 20 battles per pair, 39,060 battles, seed 0; bootstrap over battles | [team-study](results/team-study.md) |
| No level's ranking of Pokémon predicts their use: Spearman's ρ is between 0.02 and 0.08, every interval spanning 0. | Bootstrap over Pokémon, 1,000 resamples, seed 0 (exploratory) | [team-study](results/team-study.md) |
| Emerald Kaizo: a nature chosen in advance turns up 4% of the time, so 74 catches give a 95% chance of at least one. | Exact under the independent uniform IV model | below |

## How the results are checked

- **Covers.** `covers(k)` is compared in the tests with a search that reads the chart directly.
- **Equilibria.** The floating-point LP only finds the support. The weights are then solved exactly with fractions on that support, every equilibrium inequality is checked exactly, and uniqueness, unused types and weight ranges are proved exactly ([games.md](results/games.md)).
- **Charts by generation.** The charts agree pair by pair with PokeAPI's `type_efficacy.csv` and `type_efficacy_past.csv` and with Pokémon Showdown's per-generation chart files, for every generation from 1 to 9 (`sources.py`).
- **Usage statistics.** `scipy.stats.spearmanr` gives the same Δρ to 15 decimal places. The bootstrap code agrees with an exact enumeration of all 256 resamples on four typings.
- **Ranking part.** The scores are compared with numpy's least squares, and the absence of a harmonic part is checked exactly, not assumed.
- **Team study.** The integer program that finds a best team is compared with brute force over all teams, and the double oracle with the full game of 210 teams. In the simulator, 144,594 hits were checked against the 16 damage rolls of level 4, with no disagreement. The 39,060 full battles ran twice, on one machine and in eight slices on GitHub Actions (run 44677805668), and every result was the same.
- **Notebook and README.** CI reruns `pokemon.ipynb` and compares its text and figures, and checks that the SVGs here are what the figure scripts write. A test checks the numbers this README and the team note quote against `results/teams.json`. A separate test finds all ten minimum covers and checks that each includes Fighting and Ground.

## The type chart and its typings

Fighting is the only type super-effective against Normal, and only Ground hits Electric hard, so both are in every cover of seven. Nine of the ten typings that take the least damage include Steel. The [notebook](pokemon.ipynb) combines these attack and defense scores with base stats to rank Pokémon. Its choice of scores can determine the winner.

That scoring choice changes the answer without changing the candidates. Empoleon's base-stat total is 530 and Infernape's is 534. Their stat percentiles differ by 1.26 points among all Generation 7 forms, but 33.33 points among the 21 final starters. Hold the typing scores fixed and this alone makes Infernape first. Removing Megas or counting one base form per species preserves the original order. The [six-reference comparison](results/score-sensitivity.md) shows exactly where it breaks. Equal weights on two percentiles acquire their meaning from the comparison lists.

![Fairy/Steel: the best multiplier it deals to each type, sum 23, and the multiplier each type deals it, sum 53/4.](figures/steel-fairy.svg)

*Steel/Fairy, the typing that takes the least. The top row is what it deals with moves of its own types; the bottom row is what moves of each type deal it, with two immunities (Poison and Dragon) and one 1/4 (Bug).*

## The chart as a game

`equilibrium.py` treats the chart as a two-player zero-sum game, solves it with linear programming, and then proves the result exactly in fractions. In the **duel** of Schmitz (2021), two Pokémon that differ only in type each attack with a move of their own type. Its equilibrium is unique and matches every weight he published, and the same seven types get no weight: Normal, Fire, Poison, Psychic, Bug, Rock and Ice. His follow-up (2023) plays the duel between typings and reports 27 typings led by Water/Flying. With the model as his text describes it, the equilibrium here is unique, on 23 typings, and Water/Flying loses against it by 0.062. All 36 scores in his damage table match. Counting both orders of a pair leaves the same weights. Restricting play to the 162 typings in the Generation 9 data changes the mix but keeps Electric/Flying first. Detail, with the attack game, the log-ratio game and the charts of earlier generations: [games.md](results/games.md) and [generations.md](results/generations.md).

## Does the equilibrium predict what people play?

On Smogon's Gen 9 OU ladder, counting the available Pokémon and forms of each typing ranks usage better. Plan P1 compared two rankings separately over the same 147 typings, pooling twelve months. The equilibrium assigns weight 0 to 126 typings, including Fighting/Ground, the most used. The other 21 typings account for 11.0% of available Pokémon and forms but 20.3% of usage. The model picks out a group used disproportionately often while ranking individual typings poorly. This secondary comparison leaves open whether the weights add information beyond the count. [Study](results/usage-test.md) and [full results](results/p1.md).

| Correlation with usage share, over 147 typings | ρ | 95% interval |
|---|---|---|
| Duel equilibrium weight | 0.08 | −0.10 to 0.25 |
| Number of Pokémon available | 0.40 | 0.25 to 0.53 |
| Highest base-stat total among them (secondary) | 0.59 | 0.46 to 0.69 |
| **Δρ, equilibrium minus availability (primary)** | **−0.32** | **−0.56 to −0.08** |

## Does weighting by usage fix the defense score?

The same opponent usage gives different winners depending on how opponents choose attacks. Across the 147 typings in the pooled Gen 9 OU data at cutoff 1500, equal weights favor Steel/Fairy. Usage weights favor Electric/Flying when each opponent chooses its strongest native-type attack, and Steel/Flying when it chooses randomly between its types. Ground/Ice leads attack under either weighting. These are type-multiplier models. Smogon's usage counts team inclusion, so it cannot tell us which attacks were actually received. The [comparison](results/weighted-chart.md) checks all twelve months and four cutoffs and gives a one-opponent example of the ambiguity.

## How much of the chart is a ranking

`hodge.py` splits the chart into a ranking part, one score per type, and a cyclic part, following Jiang, Lim, Yao and Ye (2011). With immunities assigned finite log scores of −1 or −2, the ranking part carries 4.7% or 5.2% of the squared log-ratio flow. The remaining 95.3% or 94.8% is cyclic. These are shares of that chosen mathematical representation, not percentages of battle outcomes explained. It ranks Steel first on every chart since Generation 2, for its defense. Detail: [ranking.md](results/ranking.md).

## The best team of six

Give each of the 40 most used Pokémon of `gen9ou` four damaging moves, no item and no Terastallization. The chosen moves overlap the players' four most used moves by only 1.25 on average. Recovery, hazards and setup are absent. These restrictions remove much of what a competitive team is built to do.

Choose your team first and let the opponent see it. In the type-only game with free switching, **three teams can never lose**. Start with Raging Bolt, Iron Treads, Zapdos and Primarina. Pick any two of Kingambit, Dragonite and Ting-Lu. Give each Pokémon four fixed moves and every team can lose. [How we checked all 3,838,380 teams](results/team-study.md#can-a-fixed-team-go-unbeaten).

Even here, changing the battle rules changes the verdict. Allow each side its best answer to every opponent, with no cost to switching, and the team of the six most used Pokémon ranks 55th to 62nd among 63 teams. Play whole battles where neither side switches voluntarily, and that team gets the second-largest equilibrium weight, 13.7%. Adding damage detail alone does not explain this reversal. The [five-model comparison](results/team-study.md) follows the same fixed sets from the type chart through the Showdown simulator. [Tables](results/teams.md).

The [archived switching study](results/p2.md) tests the same 63 teams with voluntary switching. The published full-battle mixture is easier to exploit by 0.232 payoff units (95% interval 0.101 to 0.349). A [replay](results/p2-forensics.md) traced five damage-check disagreements to burn after switching. Separately, the fixed challenger that won 77.6% against the simulated-duel mixture wins 75.2% in the archived damage-only replicate and 70.6% with switching. Those latter comparisons are exploratory archival checks.

| Level | Ranking share of M | Teams in the equilibrium | The six most used, against it |
|---|---:|---:|---:|
| 1. Types | 12.7% | 3 | −0.240 |
| 2. Moves | 14.3% | 11 | −0.228 |
| 3. Abilities | 14.2% | 11 | −0.235 |
| 4. Stats | 22.4% | 15 | −0.251 |
| 5. Simulator | 22.0% | 11 | −0.340 |

![Six cards, one per Pokémon of a team: Raging Bolt, Iron Treads, Ting-Lu, Zapdos, Moltres and Primarina, each colored by its types, with its ability and four moves colored by move type.](figures/teams-cards.svg)

*The heaviest team (26.8%) of the full-battle equilibrium, drawn by `teams_figures.py`. Each card shows the set that every model uses.*

## What can one replacement buy?

In a [Dome pilot](results/dome.md), six generations of replacements raised the best selection score from 30 to 39 wins in 48 battles. On fresh opponents the evolved roster won 74 of 96 and random search won 64. The paired 95% interval for the difference ran from −2.1 to +22.9 percentage points. This one box of 16 imperfect specimens leaves the search advantage uncertain. Both sides used the same scripted player.

The viewer accepts optional local [PokeAPI portraits](https://github.com/PokeAPI/sprites) from Generation III Emerald. Artwork rights are separate from the code and no artwork is committed. The [Emerald source audit](results/frontier-rules.md) cites pret/pokeemerald for mechanics only. Data and art licenses are unknown.

## Replay an Emerald battle from a checkout

Why did Dragonite stay in against Ice Punch? In the [Silver replays](results/silver-replays.json),
our player had seen no attack yet. [The player](emerald_player.js) reads
`const seen = foe.lastMove ? [battle.dex.moves.get(foe.lastMove.id)] : [];`
and falls back to an 80-power attack of each opposing type. Alakazam is
Psychic. The player estimated 145 damage against 322 HP and chose Dragon Claw.
[Our opponent](p20_ai.js) chose Ice Punch. The [worker](emerald_worker.js)
passed both choices to Pokémon Showdown and called `b.commitChoices()`.
Alakazam moved first and knocked Dragonite out. The estimate came from our
code. The knockout came from the local Generation III simulator.

From the games repository root, use Git, just, uv, Node and npm.
We verified Node 22.23.5 and npm 10.9.9. Choose a dedicated folder outside
the checkout. Setup fetches two pinned upstream repositories and runs
`npm ci` there. It checks the built simulator against the rematch checksum.
The worker extends Battle to use base PP. The upstream sources stay unchanged.

```sh
deps="$HOME/.cache/games-frontier"
just frontier-setup "$deps"
just frontier-check "$deps"
just frontier-editions "$deps"
```

Open `dist/index.html` to read the interactive edition of
[`pokemon.typ`](pokemon.typ). Try Ice and then Grass against Swampert.
The paper's contents link to the numbered sections. In section 7.5,
choose a lead and compare the six starting orders. The print and phone
PDFs use the same text and recorded results.

The same command builds a separate [figure supplement](figure_book.typ).
Open `dist/plots.html#figures` for the seven pilot figures, their values
and the phone and print PDFs. Every drawing uses the same numbers in
the browser and in print. A study listed in [the directory](reader.py)
inherits links to and from its paper section without adding its results
to the manuscript.

For the registered private gallery, run
`just frontier-editions "$deps" "$gallery"` with `gallery` set to its
existing archive folder. This includes the completed 20,000 rounds and
publishes all 32 figures with the papers in one update. Neither command
starts a new team search. The older `frontier-site` command calls the
portable build.

[Which teams kept winning?](winner_identity.py) adds four figures to both
editions. Open `dist/identity.html` to compare any two successive winners
in a block of 100 rounds. The input records one winning trio per method
and round. The full build checks every entry against the original selection
archive. These exploratory counts describe practice winners. They do not
test whether any one change helped a team win.

Open `dist/trios.html` for the [illustrated Tower guide](trio_guide.py).
Compare the 50 leading trios by average streak, or rank all entries
by how often they reached Silver. The browser, phone PDF and print
spreads use the same recorded teams and [radar drawing](trio_radar.typ).
The [visual reference notes](VISUALS.md) describe the artwork sources,
layout and checks for future edits.

Open `dist/studies.html` for the experiment directory, `dist/story.html`
for the four replays or `dist/moves.html` for the level-50 teaching catalog.
The portable site includes the audit and the games papers.
These pages need no private run folders. The [study index](results/frontier-studies.md)
identifies larger historical archives kept separately. A passing replay
check covers four battles. Three additional tests need historical traces.
Set `P11_ARCHIVE` to the folder containing `scale-run` and `plot-review`.
Set `P14_ARCHIVE` to the run folder containing `battles.jsonl.gz` and
`frozen.json`. Then repeat `just frontier-check "$deps"`. The archives
stay outside Git.

For the [trainer rematch](results/p15-rematch.md), use a new output folder.
This comparison uses two processes and checks every seed against the original
15,047-game run. The opponent reads three trainer scripts from Emerald.
Its interpreter still approximates revealed information and random draws.
The original Silver experiment used our earlier hand-written opponent.

```sh
uv run --locked --group pokemon python -m pokemon.emerald_rematch \
  --root "$deps/pokeemerald" --sim "$deps/showdown/dist/sim" \
  --out "$deps/rematch-1" --verify
```

### Submit a team locally

Copy the [example recipe](submissions/emerald.json) to change species,
catch locations, seeds, move choices or vitamin counts. The command writes
a receipt with every accepted encounter's random draws, the trained sets,
teaching routes, rival, choices and battle log.

```sh
uv run --locked --group pokemon python -m pokemon.submission \
  pokemon/submissions/emerald.json --deps "$deps" > "$deps/example.json"
```

The first matching Bagon appears on encounter three. Keep it unevolved
through Crunch at 41 and Dragon Claw at 49, then evolve twice by 50.
The recipe keeps the first matching Electrike too, even with a Speed IV of
zero. Each encounter starts at a uniformly sampled RNG phase once the game
triggers an encounter on land. That models ordinary uninterrupted H1 encounters.
We have no measured distribution of human catch times. Picking favorable
seeds can bias a comparison.

Version 1 supports Emerald Tower singles at level 50. It assumes successful
captures, maximum friendship from walking, Move Reminder access, repeatable
Rare Candies from Pickup and no held items. The example needs 98 candies
and 90 vitamins. This is an expensive training route. The planner allows
one copy per TM and checks direct routes jointly. The Tower entry check
rejects repeated species and bans Rayquaza even once. Showdown also checks
the resulting sets. One fixed opening match tests the integration. It
cannot establish team strength.

New game and format pairs register a runner in [submission.py](submission.py).
Each runner owns its acquisition rules, entry checks, opponent schedule
and engine. Unknown pairs fail before battle. The move browser includes
all 386 species, including ones outside this solo save. A teaching route
alone cannot certify a whole team.

## Can the best team lose every game to one opponent?

Yes. In our [Generation III tournament](results/p48.md), Alakazam,
Nidoqueen and Heracross earned 71.9% of the available points against
the other fourteen teams. That led the field. Tyranitar, Swampert and
Registeel beat that lineup in all 32 games. Yet Gengar, Milotic and
Walrein beat the Tyranitar lineup every time and lost every game to
the Alakazam lineup.

Open `dist/decisions.html#cycle` after `just frontier-site "$deps"` to
inspect each matchup. The [exact solver](team_equilibrium.py) uses the
same method as the type-chart game. It finds probabilities for choosing
a team in secret. The worst opponent in the recorded table scores at
most half against this mixture. The check uses rational arithmetic.
Rebuild it with `python -m pokemon.team_equilibrium`.

The guarantee is conditional on the scores. Fitting the mixture on half
the paired seeds and testing it on the other half reduced its worst
Generation III score to 44.3%. Reversing the halves gave 36.8%. Each
half uses the same fifteen teams. The worst opponent is chosen on the
evaluation half, a deliberately pessimistic check.

We checked all 420 pairs across generations I–IV. Four of the 165 observed
cycles passed the [adjustment for multiple comparisons](cycle_uncertainty.py).
All four were in Generation III. We tested directions by paired seed,
omitting ties, then applied Holm's procedure at 5%. This exploratory
analysis does not establish a population ranking or convergence. The
[finite certificates](results/team-equilibrium.json) include both halves,
the exact weights and the observed cycles.

### What changed in the player?

- **Rules.** [P42](results/p42.md) mutated at most three ordered rules.
  The conditions and actions are handwritten. A rule can say to try Reflect
  when healthy. It cannot invent a new test for a likely physical attack.
  Evolved programs won 83 of 320 against the original player's 92.
- **Weights.** [P21](p21_net.py) trained five networks with 1,408 weights
  each. Each legal action had 43 features and 32 hidden units. NumPy
  trained the scorer with Adam, initially copying demonstrations and then
  favoring actions that won a sampled continuation over ones that lost.
  JavaScript picked the highest score. The later 126-feature encoder was
  not used for the archived [weights](results/p21-models.json).
- **Lookahead.** [P19](../experiments/plans/P19.md) gave the controller
  full information for two decision layers. The ordinary player won 10
  of 15 games, pure maximin won eight and mixing opening actions won
  nine. These [results](results/p19.json) describe a first move only.
- **Team selection.** [P46](results/p46.md) held the player fixed and
  changed trios. Its equal-budget comparison is more informative than
  [P43](results/p43.md), which allowed repeated items and compared with
  a single founder. None of four gains passed the [five-search sensitivity
  check](results/uncertainty.md). Teams are hypothetical level-100
  candidates, without acquisition witnesses.

Our [opponent](emerald_script.js) interprets scripts from a community
reconstruction of retail Emerald. The tower schedule changes trainer pools,
IVs and bosses. Ordinary trainer logic stays fixed. No player learns while
we score a streak. The [difficulty diagnostic](results/p47.md) continued
playing after losses so the later rounds still had all 64 trios.
The first-loss curve alone ran out of observations before battle 29.

### What if I keep the species and change everything else?

[Build evolution](results/p69.md) tested 4,620 different builds for
210 fixed lineups. The strongest starting build usually beat the
weakest on fresh schedules. Evolution and equal-budget random search
finished almost level, behind the earlier presets. Open `dist/builds.html`
to inspect every starting build, crossover and mutation.

[Player corrections](results/p70.md) changed move estimates on 210
unchanged random teams. [Preset trials](results/p71.md) then used the
corrected player to edit stronger starting builds. Open
`dist/refinement.html` to compare the original and edited teams
against each trainer in a saved attempt.

[Bigger populations or more rounds?](results/p73.md) compares two ways
to spend 61 builds per trio. The section on population size in
`dist/refinement.html` shows how the early gains held up on new opponents.

### Can I try my own teams and players?

In the private guide open **Simulate your own matchups**. Pick a recorded
trio or paste a Showdown export. Check two programs for one team to see how
the player changes a battle. Check the same program for each team to hold
the player fixed. Practice never changes the Tower rankings.

The guide gives all entrants the same fresh opponents by default.
In [24,576 simulated battles](results/p95.md) we compared the first
and tenth teams by average streak. When a planner replaced the Tower
script on the opposing side, the gap in win rates changed by −1.12
percentage points (95% interval −3.91 to +1.64). We found no clear
change. The test could detect a change of about 3.92 points.

To have the entries play each other instead, select round robin.
For a bigger round robin, run this from the repository root after setup.

```sh
uv run --locked --group pokemon python -m pokemon.practice --deps "$DEPS" \
  --team p80:1 --team p80:10 --player plan --player gen3 \
  --repeats 100 --seed 981 --workers 3 --out practice.json
```

Each team plays under each program. Four entries give six pairs. Every
pair plays 100 seeds from each side, for 1,200 battles. A seed fixes a
battle stream and separate draws for the two players. Swapping sides
reuses those draws. Count paired seeds when assessing uncertainty.

Use **Save request** to choose different programs for different teams.
Pass that JSON file in place of the team and player flags. See the
[practice rules and player interface](results/tournaments.md#practice).

### Can I play the Tower myself?

After setup, run `just frontier-play "$DEPS"` and open
[the local Tower](http://127.0.0.1:17435/). Pick a level-50 trio
and choose the lead. For the 210 preset lineups you can play any of 22
builds and choose one of 12 saved attempts. Keep the first Pokémon
in front to match the study. Click a move or switch each turn. The trainer
uses reconstructed Emerald scripts. Pokémon Showdown resolves battles.
A new fight restores health and PP. Losses and draws end the attempt.
The simulator stops after 70 wins. No ROM or account is needed.
The server binds to loopback. Inactive sessions expire after 15 minutes.
The banner is read from `~/Data/Pokemon/Assets/tower-reference.png`.
It isn't in the repository, and the pages work without it.

The [team comparison](results/p66.md) includes high, middle and low
examples. In the [Tower](results/p67.md) those groups stayed separated
on fresh schedules. The [predictors](results/p68.md) compressed the
differences and overestimated scores. Open `dist/landscape.html`
to see every sampled trio.

On those 210 teams, raising every IV to 31 [added 2.65 wins](results/tower-review.md)
per attempt. Looking up the opponent's possible sets showed no clear gain.

To shortlist trios, [add up scores for their members](results/p90.md). That
set won 6.41 more battles per attempt than one chosen by each trio's own
streaks. The best teams still [lose one battle in four](results/p91.md) late
in a run, and [planning the first turn](results/p92.md) showed no clear gain.
A search that [copies good members](results/p93.md) beat one that mates
winning teams by 3.42 wins, each with 600 attempts. One table sums up
[every test of evolution](results/evolution-research.md#what-have-our-own-tests-shown).

### Can a battle log tell us which player rule to change?

Open `dist/evolution.html` for [program evolution](results/p61.md).
The model proposed changes between rounds. In the [matched comparison](results/p65.md)
we gave each random child the same number of actual changes. The
advantage remained uncertain. The [Tower study](results/p64.md)
also found no clear improvement in streak length.

### Does a better player change which team wins?

Yes, in some games. Our team search found trios that beat a hand-written
Emerald team by 8.8 wins when a player that only hits hard used them. With
[a player that looks ahead](results/p94.md) they trailed that team by 2.0,
though that gap could be luck. In Gold the found team trailed by 4.0. Looking
ahead won about 3 more battles per climb in Emerald and Platinum. We could not
confirm a gain in Blue or Gold. When that player [chose the teams itself](results/p97.md),
it found better ones than before, but none we could show beat the hand-written
teams. [Asking a trained critic](results/p96.md) who is
winning showed no gain. These climbs follow one
[tournament definition](results/tournaments.md) that works for any game.

An earlier [player comparison](results/p55.md) also found ranking reversals.
Our [shared neural player](results/p58.md) improved during training
but trailed the original script in all five runs. See the
[question tree](results/frontier-foundations.md) for the difference
between team selection, battle planning and learning.

### Does winning in practice predict wins against new opponents?

Open `dist/optimizer.html` to inspect every finalist in [P53 and P54](results/p53.md).
Neither changing how we replace a Pokémon nor rotating practice opponents
gave a clear gain against fresh teams.

### How stable are those teams?

Open `dist/challengers.html` to see the [256 paired searches](results/p49.md).
The five champions per generation earned 79.84% against random starting
trios, 56.99% against teams trained on fixed opponents and 55.94%
against teams trained on evolving opponents. The last difference was
−1.05 percentage points for champions (95% interval −4.77 to +2.81).
All three scores use the original greedy players. The [longer runs](results/p50.md)
ask a different question. Does the average over many populations describe
the path of one population?

In `dist/decisions.html#teams`, choose Generation I and the first search.
The [smaller edits](results/p51.md) tell two stories. Redrawing Hypno’s
inherited stats changed the win count by at most one game in 32, yet
changed the rank four times in twelve. One move change cost up to five
wins. [Changing only the reserves](results/p52.md) in team C also
reversed the counterexample above. Its original order beat A 62 times
in 64 new games. Tyranitar, Registeel and Swampert won 24 of 64.
The three species were unchanged. The greedy player sends the first
available reserve after a knockout.

### Run the simulations and check the evidence

Run these commands in the games root after setup. Each output path must
be new. The first command uses the submitted recipe for six buildings.
The Factory draws rentals. The receipts state each model's limitations.
The Dome, Arena and Palace use substitute trainer pools. The Pike and
Pyramid simplify exploration and resources. These runs are demonstrations,
not calibrated probabilities of earning a symbol.

```sh
just frontier-island "$deps" "$deps/island-1.json"
uv run --locked --group pokemon python -m pokemon.generation_tower --deps "$deps" --generation all --rounds 2
uv run --locked --group pokemon python -m pokemon.replay_forks --deps "$deps" --p42 --workers 6 --out "$deps/forks-1"
```

The cross-generation demonstration uses the same three species under
nine different battle engines with different opponent IV ranges. The
[early-generation searches](results/p46.md) use much wider pools.
Bite is physical in Generation I, special in II and III, and physical
in IV. We checked all 354 Emerald base categories and types against the
[simulator data](results/move-split.json). Hidden Power and Weather Ball
can change category. New island demonstrations opt into these estimates,
fixed damage and screens. Earlier comparisons retain their original player.

The [opening audit](results/p44.md) repeated every opening four times.
The [later audit](results/p45.md) changed one action per replay. Repeats
share opponents, so a branch count is not an independent sample size.
For one game append `--panel 2 --match 0` to the replay command.
On the registered gallery host, `just frontier-live "$deps" "$deps/live-1"`
runs the full replay with aggregate progress. It checks the paired commands
and outcomes against P44 and P45. The browser polls counts every five
seconds. Raw logs remain local. Place a STOP file in the run folder to stop.

To inspect the original games, run `just frontier-sources "$deps/sources"`.
The [catalog](game_sources.py) pins ten public source reconstructions for
generations I–IV. Its optional projects cover parts of V–VII. List the
revisions and upstream README links with `python -m pokemon.game_sources`.
These are community projects with differing levels of completion. The
scripts neither fetch nor build game ROMs. Emerald Kaizo is a separate study.

The archive exporter copies only the evidence files needed by the historical
checks. It hashes each file. Keep the exported directory private.

```sh
python -m pokemon.frontier_archives export NEW --p11 P11_BASE --p14 P14_RUN
python -m pokemon.frontier_archives verify NEW
P11_ARCHIVE=NEW/p11 P14_ARCHIVE=NEW/p14 just frontier-check "$deps"
```

## Which Tower team should we try next?

If you already have three Pokémon, [who should go first?](results/p87.md)
On 81,900 level 50 trios, fastest first averaged 8.122 wins in a row.
Choosing by earlier results for each species averaged 8.163. That gap
amounts to 4.1 wins across 100 attempts (95% interval 0.5 to 7.9).
It fell short of our target of ten. Each trio faced one trainer list
in all six orders. Another trial asked how to choose the trio itself.

With 6,500 trainer battles per method, predicting promising teams did not
clearly beat tweaking winners. Across 20 paired runs the finalists averaged
27.09 and 26.89 wins before losing. The difference was +0.20 wins
(95% interval −0.77 to +1.16). Random picks averaged 26.60.
The earlier Latios, Tyranitar and Dragonite lineup averaged 34.17 on
the same 64 fresh schedules. It was tested separately.

These are simulated level 100 singles with one fixed player. Each run
offered 128 trios with four builds each. Seven runs picked identical
builds for prediction and tweaking. A larger gain could emerge with
more than two initial streaks per build or a different candidate pool.
See the [plan](../experiments/plans/P31.md) and [results](results/p31.json).
The detectable difference was 1.11 wins. No earlier study used this test.

## How far should we change a team?

In [20 paired runs](results/p32.json), changing one thing at a time
averaged 33.65 wins. Mixing one, two and three edits averaged 33.03.
The paired difference was −0.62 wins (95% interval −2.41 to +1.21).
We could detect about 2.23 wins. Model-guided mixed edits averaged 32.67.
All three methods started with earlier finalists and had 3,600 battles
per run to choose a team. We tested each on 48 fresh schedules.

The best observed team changed Tyranitar’s Earthquake to Brick Break
and shifted training from Special Attack to HP. On [256 new schedules](results/p34.json)
the original averaged 35.50 wins. Brick Break alone averaged 36.13.
Both edits averaged 36.62. The gain of 1.12 wins remains uncertain
(95% interval −0.16 to +2.42, detectable difference 1.86).

Can we predict results for unfamiliar trios? On [6,173 earlier builds](results/p33.json),
an eight-dimensional representation had a root mean squared error of
4.77 wins. A weighted sum scored 4.74 and the overall mean scored 7.79.
Five folds held out entire runs and removed matching trios from training.
The targets were two-attempt averages. Predictions can miss interactions
between teammates. See the plans for [mutations](../experiments/plans/P32.md),
[embeddings](../experiments/plans/P33.md) and [the retest](../experiments/plans/P34.md).

## Does learning matchups change which team to bring?

In [16 groups of eight new trios](results/p35.json), the two models
picked the same team 14 times. The model that learned teammate pairs
and opponent matchups averaged 22.73 wins before a loss. Adding up
individual strengths gave 22.53. The paired gain was 0.20 wins
(95% interval −0.55 to +1.12, detectable difference 1.05).
We tested every team on 24 fresh schedules with the same tactical player.

What if they disagree? We offered 153 new groups of four high-stat teams.
In the [first 32 disagreements](results/p36.json), the full model led
17 times. Its picks averaged 21.73 wins on 32 new schedules against
21.56 for the simpler model. The paired gain was 0.17 wins (95% interval
−1.44 to +1.81, detectable difference 2.10). Neither result establishes
a reliable improvement in team selection.

Each fit stopped at 70 steps before convergence. The full model began
from the simpler fit. Giving the simpler model 70 more steps reduced
its streak prediction error from 2.51 to 2.33 wins on the first panel.
The full model scored 2.30. This extra check reused the first panel.
See the [model comparison](../experiments/plans/P35.md) and
[disagreement protocol](../experiments/plans/P36.md).

In a [larger repeat](results/p37.json) we started every model from
scratch and allowed 1,200 steps each. The simpler model converged at
634 steps. All 15 interaction fits reached the limit. The full and
simpler models chose the same trio in 28 of 32 groups of eight.
Over 32 fresh schedules, their picks averaged 22.92 and 22.97 wins.
The difference was −0.05 wins (95% interval −0.35 to +0.21,
detectable difference 0.17).

We also screened 290 groups of four high-stat trios. In the first 64
disagreements, each model picked the longer-lasting team 32 times.
The full model gained 0.35 wins on average (95% interval −0.66 to
+1.36, detectable difference 1.22). The model with only opponent
interactions had the lowest streak forecast error, 2.23 wins, but
changed just one of the simpler model’s 32 main picks. See the
[repeat protocol](../experiments/plans/P37.md).

## Would seeing the other team help?

With full scouting, the [matchup model](results/p38.json) picked a
winning trio 6,369 times in 8,192 decisions. With only the round known
it won 6,221. The gain was 1.81 percentage points (paired 95% interval
+0.49 to +3.20, detectable change 1.95). Of 3,022 changed picks,
522 turned losses into wins and 374 turned wins into losses.
We used 64 groups of four trios and 128 trainers from rounds 4–7.
All five frozen fits from P37 had reached their training limits.

Ordinary Tower singles gives no such preview. In a separate test we
chose a lead in advance for each of 64 trios and held the order fixed.
Over 32 fresh schedules per trio, the original orders averaged 19.292
wins and the chosen orders averaged 19.296 (difference +0.004 wins,
95% interval −0.54 to +0.53). Original orders earned Silver 51 times
and chosen orders 47 times. No reliable gain appeared in this
[fixed-lead test](../experiments/plans/P38.md).

## How often did luck change the better pick?

We [replayed every changed pick](results/p39.json) 16 times with fresh
battle randomness. Scouting gained wins in all 16 repeats. Across
8,192 decisions the mean gain was 1.87 percentage points (paired 95%
interval +0.88 to +2.91, detectable difference 1.44). In 1,175 of
the 3,022 changed matchups, each choice won while the other lost
at least once. We kept the same teams and opponents.

Requiring a five-point predicted edge cut switches from 3,022 to 1,507
and retained 146 of 153 net wins per repeat. This descriptive comparison
uses the same matchups. It cannot establish the best cutoff.

The [replay plan](../experiments/plans/P39.md) also checks fixed leads.
We resampled the 32 original schedules together for all three orders.
Only 13 of 64 trios had a lead ranking first in at least 90% of redraws,
splitting ties equally. This checks sensitivity to the schedules sampled.

## Did the five-point rule hold up?

On [32,768 new scouting decisions](results/p40.json), the rule cut
team changes from 11,826 to 6,633. It kept 89% of the observed gain
from scouting, down from 95% on the original panel. Per 1,000 decisions,
always switching to the top pick gained 23.04 wins over no scouting.
The five-point rule gained 20.55. The difference was −2.49 wins
(95% interval −5.41 to +0.34, detectable difference 4.10).
We could not rule out the [prespecified loss](../experiments/plans/P40.md)
of five wins per 1,000. Full scouting is hypothetical in Tower singles.

We also tested all three leads for each earlier trio on 32 new schedules.
Only 29 of 64 original winners stayed first, including one tie.
Among 13 leads that ranked first in at least 90% of the original redraws,
eight stayed first. Moltres led 98% of redraws against the old schedules.
On the new ones Snorlax averaged 18.97 wins, Articuno 18.50 and
Moltres 17.84. The old schedules overstated how consistently Moltres led.

## Does a wider Tower search win more?

The widest search and random sampling selected the same five trios and players. All five won every selection game before mutation began. In [Tower singles](results/frontier.md), each search tested 2,048 combinations from 209 species at level 50. Width 1,024 averaged 51.4 wins in 56 fresh games against 42.2 at width 16. The paired 95% interval for the difference runs from +2.5 to +32.5 percentage points. The 14-game selection panel could no longer separate candidates after a perfect score.

## Emerald Kaizo

Emerald Kaizo is a ROM hack of Pokémon Emerald. Its question: how many wild Pokémon of a species are worth catching to get one that fits a role? With six IVs uniform on 0 to 31 and 25 uniform natures, one chosen nature turns up with chance 1/25 = 4%, so a player expects 25 catches, and 74 give a 95% chance of at least one. Two IVs of 16 or more, with one of two acceptable natures, have chance 2%: 50 catches expected, 149 for 95%. Exact under the model; the game's generator is deterministic, so the model is a marginal approximation. `emerald_kaizo/iv_analysis.md` has the table and a simulation as a check.

## Data

| Source | What it is | License | Committed |
|---|---|---|---|
| [PokeAPI](https://github.com/PokeAPI/pokeapi) CSV files, commit `e98f2ad8` | forms, typings, base stats, moves and abilities | BSD-style for the code; no license grants the data | yes, facts only |
| Kaggle, [Pokemon with stats](https://www.kaggle.com/datasets/abcsds/pokemon) (version 2) | `Pokemon.csv`, 800 forms through Generation 6 | CC0 1.0 | yes |
| Smogon [usage statistics](https://www.smogon.com/stats/) | monthly "chaos" files for `gen9ou` and `gen1ou`, 2025-11 to 2026-10 | unknown | no; only derived shares |
| Pokémon Showdown, at a pinned commit | chart files, names, moves, learnsets, and the simulator | MIT | no |

[data.md](results/data.md) quotes each license and says what was verified.

### How people really play

`online.py` downloads public records of human battles, and `online_extract.py`
turns the logs into tables of battles, actions and complete four-move sets.
Neither the downloads nor the tables are in this repository, because most of the
collections state no licence.

```bash
uv run python -m pokemon.online list
uv run python -m pokemon.online fetch replays teams usage parsed pick3
uv run python -m pokemon.online_extract
```

The first command shows each collection and its size. Everything goes to
`~/Data/Pokemon/Online` unless `--out` says otherwise. The tables keep only what a
battle showed. An action is missing when its Pokémon fainted or slept before it
could act, so the recorded actions are not a fair sample of every choice.

## Related work

- Schmitz, ["The Objectively Best Pokemon Type, According to Game Theory"](https://quantimschmitzcom.wordpress.com/2021/07/30/the-objectively-best-pokemon-type-according-to-game-theory/) (2021) and ["The best Pokemon type combinations according to game theory"](https://quantimschmitzcom.wordpress.com/2023/08/12/the-best-pokemon-type-combinations-according-to-game-theory/) (2023): the duel over single types is reproduced exactly; the duel over typings is not, and the cause is open.
- Jiang, Lim, Yao and Ye, ["Statistical ranking and combinatorial Hodge theory"](https://doi.org/10.1007/s10107-010-0419-x), *Mathematical Programming* 127 (2011) 203–244, give the ranking split used by `hodge.py`; Candogan, Menache, Ozdaglar and Parrilo, ["Flows and decompositions of games: harmonic and potential games"](https://doi.org/10.1287/moor.1110.0500), *Mathematics of Operations Research* 36 (2011) 474–503, give a related split of whole games.
- H. B. McMahan, G. J. Gordon and A. Blum, "Planning in the presence of cost functions controlled by an adversary", ICML 2003: the double oracle method used by `teams.py`.
- Pokémon Showdown (smogon/pokemon-showdown) is the simulator of level 5; its damage agrees with level 4's formula on every hit checked.

## Can players and teams evolve together?

Yes, from a random start, though not yet in every run. Each entity is a small program with a team, and whoever gets far in tournaments breeds.
[How players and teams evolve](evolve/README.md) explains the loop, and the [changelog](CHANGELOG.md) says what worked, what failed and what is open.

## Questions left open

- **Schmitz's typing duel.** The scoring table agrees, but the leaders differ. Which typings and damage multipliers went into his matrix? The [checks so far](results/games.md) rule out duplicating reversed pairs as the explanation.
- **Actual attacks.** Usage weighting changes the chart's defense winner, but the result still depends on how opponents choose moves. What attack frequencies and switching choices would a battle-based score need? The [weighted chart](results/weighted-chart.md) makes the remaining assumptions explicit.
- **Sets beyond damage.** Setup moves, recovery, hazards, items and Terastallization. The [archived P2 study](results/p2.md) adds voluntary switching. The six most used Pokémon do far better in full battles than under perfect switching.
- **Beyond 63 teams.** A double oracle whose best response is searched in the simulator would say whether some other team beats the full-battle equilibrium.
- **Level 4 played out**, through six-against-six battles with the level-5 policy, to separate perfect switching from Showdown's mechanics; and **a larger pool** of 60 or 80 Pokémon.
- **Emerald Kaizo encounters.** How often each species appears, and the generator's timing.

## Usage

```bash
uv run --group pokemon --with jupyter jupyter lab pokemon/pokemon.ipynb
uv run --group pokemon python -m pokemon.figures       # the SVGs in figures/
uv run python -m pokemon.graph                         # writes display/graph.json, serves the page on port 8000
uv run --group pokemon python -m pokemon.graph_analysis
uv run --group pokemon python -m pokemon.equilibrium   # the games above, in about a minute
uv run --group pokemon python -m pokemon.hodge         # the ranking and cyclic parts, in seconds
uv run --group pokemon python -m pokemon.sources       # rebuilds the data files from PokeAPI
uv run python -m pokemon.usage build                   # downloads Smogon's files, writes results/usage-typings.json
uv run --group pokemon python -m pokemon.p1            # plan P1 from that table, in about 30 seconds
uv run python -m pokemon.emerald_kaizo.iv_analysis     # regenerates emerald_kaizo/iv_analysis.md
uv run --group pokemon python -m pokemon.teams_usage    # Smogon's files to results/usage-pokemon.json (on Actions)
uv run --group pokemon python -m pokemon.teams_data     # PokeAPI and Showdown to teams_moves.csv and teams_pokemon.csv
uv run --group pokemon python -m pokemon.teams_showdown play --duels 40 --games 50 --showdown /tmp/sd --out runs/
uv run --group pokemon python -m pokemon.teams summarize runs/ --out pokemon/results/teams-duels.json
uv run pytest tests/test_pokemon_teams.py -k committed_team_equilibria  # check the saved mixes
uv run --group pokemon python -m pokemon.teams --out /tmp/team-search   # a fresh search
uv run --group pokemon python -m pokemon.teams_figures  # the three teams-*.svg
```

A fresh search may find a different equilibrium. Only the original 63 teams have archived battle results. The script includes those results only for a matching pool.

The one-on-one battles (39,000) took 132 seconds on one core, and the 39,060 full battles 981 seconds; on GitHub Actions, in eight slices of four processes, the full battles took 35 to 71 seconds per slice. The full battles take `--teams pokemon/results/teams-pool.json --games 20` in place of `--duels 40 --games 50`, with their summary in `teams-battles.json`. A run on GitHub Actions splits them with `--slice` and `--slices`.

## Files

| File | Contents |
|---|---|
| `pokemon_types.py` | the Generation 6 chart, and `chart(g)` for every generation |
| `scoring.py`, `figures.py` | covers, attack and defense scores, and the pictures; used by `pokemon.ipynb` |
| `score_sensitivity.py` | the same starter candidates scored against six reference choices; writes `results/score-sensitivity.md` |
| `weighted_chart.py` | usage-weighted chart scores under two choices of attack, over every archived month and cutoff |
| `pokedex.py`, `sources.py` | reading and building the PokeAPI files |
| `equilibrium.py`, `hodge.py` | the chart as a game, and its ranking split |
| `usage.py`, `p1.py` | plan P1 |
| `graph.py`, `graph_analysis.py`, `display/` | the chart as a directed graph, with PageRank and betweenness |
| `teams_usage.py`, `teams_data.py`, `teams_model.py` | per-Pokémon use, the moves and abilities, sets and matchups at levels 1 to 4 |
| `teams.py` | the team game, double oracle, the cross-level tournament; writes `results/teams.json` and `results/teams.md` |
| `teams_showdown.py`, `teams_showdown.js`, `teams_figures.py` | level 5 in Pokémon Showdown; the team pictures |
| `evolve/` | players and teams that evolve together; `entities.py` is the loop, and `bank.py` an earlier one |
| `emerald_kaizo/` | IV and catch odds for Emerald Kaizo |
| `results/` | results files, and notes with the detail behind each section ([index](results/README.md)) |
