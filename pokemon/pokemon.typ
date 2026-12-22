#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "A weakness for everything", game: "Pokémon")

#let ground = json("results/ground-defense.json")
#assert(ground.typings == 146)
#assert(ground.steel_fairy == ("53/4", "2"))
#assert(ground.steel_flying == ("27/2", "0"))
#assert(ground.other_typings_minimum_intercept == "57/4")
#let teams = json("results/teams.json")
#assert(teams.common.battles.games == 20)
#assert(teams.common.battles.equilibrium.len() == 15)

Pokémon battle using moves. Each move has a type, such as Fire or Water, and each creature has one or two types. Water attacking Fire deals double damage from the type chart. Fire attacking Water deals half. A multiplier above one is called super-effective.

Can a collection of attack types find every defender's weakness? Seven suffice against the eighteen single types. But the same seven can fail against a creature with two types, and a chart-perfect attack collection need not belong to a useful team. This paper follows that gap from an exact covering problem to the practical question of what a team score measures.

The chart throughout is the Generation 6 chart, also used in the later generations considered here. Unless stated otherwise, abilities, move power, stats, items and battle state are absent. These omissions define the mathematical question. They are not harmless approximations to every question a player might ask.

= Seven attacks, with a proof

A *cover* is a set of attack types such that every defender in a specified collection has at least one super-effective weakness in the set. For single-type defenders, the following seven rows give a lower bound.

#table(columns: (1fr, 1.7fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Defender], [All its weaknesses]), table.hline(),
 [Normal], [Fighting], [Electric], [Ground],
 [Water], [Electric, Grass], [Psychic], [Bug, Ghost, Dark],
 [Bug], [Fire, Flying, Rock], [Dragon], [Ice, Dragon, Fairy],
 [Fairy], [Poison, Steel], table.hline())

*Proposition 1.* Covering all eighteen single types requires at least seven attack types.

*Proof.* Each row needs an attack from its right-hand list. No attack appears in two lists, so one chosen attack cannot serve two of these seven defenders. At least seven choices are necessary. In particular, Fighting and Ground are compulsory. $qed$

A lower bound is not yet a construction. Choose Fighting, Ground, Electric, Dark, Flying, Ice and Poison. They cover the seven rows above. The remaining eleven defenders can be checked in six groups.

#table(columns: (1fr, 2fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Attack], [Other defenders it covers]), table.hline(),
 [Fighting], [Ice, Rock, Dark, Steel],
 [Ground], [Fire, Poison], [Electric], [Flying],
 [Dark], [Ghost], [Flying], [Grass, Fighting], [Ice], [Ground], table.hline())

Thus seven is both necessary and sufficient. Exhaustively checking sets of seven yields ten covers. The seven rows and one working cover prove the minimum without enumerating the other covers.

This is an instance of *set cover*. Each attack supplies a set of vulnerable defenders. The goal is to choose few attacks whose sets together contain all defenders. The disjoint weakness lists act as a certificate of difficulty. Anyone can inspect them independently of the search that found a solution.

= Two types change the problem

Against a dual typing, multiply the two chart entries. Ice against Water/Ground gives

$ (1/2) times 2 = 1. $

Electric against that typing gives $2 times 0 = 0$. Neither attack is super-effective. In fact, none of the seven attacks constructed above hits Water/Ground super-effectively. Grass, omitted from that cover, gives $2 times 2 = 4$.

Let $m(a,t)$ be the multiplier of attack type $a$ against typing $t$. For a pair of types $u,v$, the rule is

$ m(a,(u,v)) = m(a,u) m(a,v). $

Covering each component separately does not cover their product. Resistance can cancel weakness, and immunity can erase it completely. This is why a single-type coverage chart cannot certify coverage of dual typings.

There are $18 + 18 times 17 / 2 = 171$ theoretical typings, counting singles and unordered pairs of distinct types. The word theoretical matters. The collection includes typings for which the selected generation has no Pokémon. Requiring coverage of all of them is a stronger chart puzzle than requiring coverage of available creatures.

The same lower-bound method now gives ten rows.

#table(columns: (1.15fr, 1.5fr), stroke: none, inset: 4pt,
 table.hline(), table.header([Defender], [All its weaknesses]), table.hline(),
 [Normal], [Fighting], [Electric], [Ground],
 [Normal/Ghost], [Dark], [Water/Ground], [Grass],
 [Bug/Steel], [Fire], [Ghost/Dark], [Fairy],
 [Ghost/Fairy], [Ghost, Steel], [Ground/Flying], [Ice, Water],
 [Water/Flying], [Electric, Rock], [Water/Grass], [Bug, Flying, Poison], table.hline())

*Proposition 2, with a finite chart check.* The minimum cover of all 171 theoretical typings has ten attack types.

*Proof.* The weakness lists are pairwise disjoint, so ten choices are necessary. Six are forced by singleton lists. At the minimum size, choose one attack from each remaining list. This leaves only $2 times 2 times 2 times 3 = 24$ possible sets. Checking their multipliers against all 171 typings leaves nine covers. One is Fighting, Ground, Dark, Grass, Fire, Fairy, Ghost, Water, Rock and Poison. This supplies the matching upper bound. $qed$

The lower bound is a hand proof from the chart. The upper bound and count of nine use a finite check. Testing twenty-four candidates is sufficient because the ten witness rows exclude every other candidate of minimum size. Larger covers are irrelevant to the minimum.

== Who needs the tenth attack?

Set aside all eighteen single types. Can we cover the 153 pairs with nine attacks?

#let dual = json("dual-cover.json")
#assert.eq(dual.attacks.len(), 9)
Take #dual.attacks.join(", ", last: " and "). Multiply the chart entries for each pair. Every pair has a weakness on that list. Now bring back the eighteen single types. Only one of them escapes. Which one?

*Plain Normal.* Every pairing with Normal has a weakness we can hit. On its own, Normal requires Fighting.

Could eight attacks cover the pairs? Keep the eight dual typings in the table and add Electric/Poison. Its entire weakness list is Ground and Psychic. Neither occurs in the other eight lists. The nine lists are disjoint, so nine is exact. Adding Fighting to the example covers all 171 typings.

The #link("https://github.com/arclabs561/games/blob/main/tools/prove_book.py")[independent chart check] also asks a constraint solver for smaller covers. It treats a typing as covered only if at least one chosen attack has a product greater than one.

Ten attack types do not mean ten Pokémon. A Pokémon can carry moves of different types, but a legal move set has only four slots and each species has a particular move pool. Six Pokémon offer at most twenty-four move slots. The inequality $10 <= 24$ shows only that the slot count does not rule out a cover. It proves neither legality nor usefulness. A team may need recovery, setup or other moves that contribute nothing to this coverage test.

= A score should respect the choice it models

For an attack set $A$ and a defender $t$, define the best available multiplier

$ b(A,t) = max_(a in A) m(a,t). $

For any nonnegative defender weights $w_t$, an attack score can be

$ O(A) = sum_t w_t b(A,t). $

*Proposition 3.* Adding an available attack cannot lower $O$ if the weights stay fixed and the player remains free to choose the best attack.

*Proof.* For every defender, taking the maximum over a larger set cannot reduce it. Multiplication by a nonnegative weight preserves this inequality, and summation preserves it again. $qed$

A historical score in the notebook instead gives two points per type hit super-effectively, subtracts one per type resisted and subtracts two per type immune. These sets can overlap. Ground alone scores six. Adding Normal drops the score to two, despite giving a neutral answer to Flying, which Ground cannot hit at all. No defender's best available multiplier became worse.

This is a diagnostic counterexample, not a prohibition against penalties. An extra move could cost a slot that would otherwise hold recovery. A model that charges that opportunity cost can legitimately reduce a team's score. But penalizing an option merely because it can be used badly does not represent a player who may decline to use it.

= The best defender changes after one extra hit

For defense, suppose that one hit of each attack type arrives, each with one unit of damage before the chart. Add the eighteen resulting multipliers. Lower is better. Restrict the candidates to the #ground.typings typings represented among Generation 7 forms.

The recorded exact sums put Steel/Fairy first at $53/4 = 13.25$ and Steel/Flying second at $27/2 = 13.50$. Every other candidate starts at $57/4 = 14.25$ or more. Steel/Fairy's advantage is only a quarter point.

Now add $x$ extra Ground hits per round of eighteen attacks, allowing $x$ to be a nonnegative average frequency. Steel/Fairy takes double damage from Ground. Steel/Flying is immune. Their scores become

$ D_("Fairy/Steel")(x) = 53/4 + 2x, $
$ D_("Flying/Steel")(x) = 27/2. $

They meet when $2x = 1/4$, or $x = 1/8$.

#table(columns: (1.3fr, .85fr, .85fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Eight rounds], [Steel/Fairy], [Steel/Flying]), table.hline(),
 [Original damage], [106], [108],
 [One Ground hit], [+2], [+0],
 [Total], [108], [108], table.hline())

*Proposition 4, using the recorded chart sums.* Steel/Fairy is the unique winner below $x=1/8$. The two typings tie there. Steel/Flying is the unique winner above it.

*Proof.* The two lines cross as calculated. Every other candidate has intercept at least 14.25 and nonnegative slope, since damage multipliers cannot be negative. Such a candidate always stays above Steel/Flying's constant score of 13.50. Below the crossing, Steel/Fairy is better still. $qed$

One extra Ground hit in eight rounds erases the advantage. This is sensitivity to an explicit opponent distribution. Dividing all sums by $18+x$ converts them into average damage per hit without changing which typing wins.

Real opponents choose moves. A usage count records how often a Pokémon appears on teams, not which attacks it lands. In the archived usage-weighted chart analysis, choosing the opponent's best native-type attack favors Electric/Flying on defense. Choosing randomly between the opponent's types favors Steel/Flying. The same usage weights support different answers because the attack policy differs.

= Percentiles do not remove judgment

The notebook also ranks Pokémon by adding a base-stat percentile to a typing percentile. The typing component combines separately rescaled attack and defense sums. A percentile describes position in a comparison list. Changing that list can change the importance of a fixed numerical difference.

Keep the same twenty-one final starter species from Generations 1 through 7, always using their base forms. Empoleon has total base stats 530 and Infernape 534. Across all Generation 7 forms, their stat percentiles differ by 1.26 points. Among the starters alone, the difference is 33.33 points. The four-point stat advantage has not changed. Its contribution to the score has grown about 26.5 times.

#table(columns: (1.7fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Stat reference], [Winner]), table.hline(),
 [All forms], [Empoleon], [Exclude Megas], [Empoleon],
 [One base form per species], [Empoleon], [Only starters], [Infernape], table.hline())

With typing scores held fixed, the starter-only stat reference reverses 35 of the 210 pairwise candidate orders. The number 210 is $21 times 20 / 2$. This is a deterministic change in scoring, not sampling noise and not a change in opponents.

There is no general reason to prefer either reference as battle value. The useful conclusion is narrower. Equal numerical weights on percentiles do not establish equal importance in play. They import the spacing of the reference populations. A claim about the highest score is complete only when it names those populations and the objective the score is intended to represent.

= From individual matchups to six-member teams

The team study fixes forty frequently used Pokémon and chooses six without repetition. There are

$ binom(40,6) = "3,838,380" $

possible teams. Each species receives one fixed set. The comparison excludes items and Terastallization and uses four damaging moves. Those four moves overlap players' four most-used moves by only 1.25 on average. Recovery, hazards and setup are missing.

Let $M(p,q)$ be the signed fraction of HP retained by the winner of an individual matchup, positive when $p$ wins. For teams $A$ and $B$ of six, define

$ H(A,B) = 1/6 sum_(q in B) max_(p in A) M(p,q), $
$ G(A,B) = H(A,B) - H(B,A). $

Each side gets its best answer to every opposing member. The difference is antisymmetric, meaning $G(A,B)=-G(B,A)$, and a team ties itself. This gives a clean zero-sum game. It does not describe a sequence of legal switches. The same answer may be used repeatedly, with no cost or loss of HP carried between its assignments.

The type-only model contains three teams that never score below zero against any team in the pool. Each contains Raging Bolt, Iron Treads, Zapdos and Primarina, plus any two of Kingambit, Dragonite and Ting-Lu. Adding fixed moves eliminates every unbeaten pure team, and none reappears after abilities, stats or simulated duels enter the model.

An equilibrium mixture randomizes over teams so that no opponent has positive expected payoff against it. In an antisymmetric finite game its value is zero. For an intuitive justification, any mixture ties an identical mixture, preventing either player's guaranteed value from lying strictly on its favorable side of zero. The finite minimax theorem supplies a mixture attaining the bound.

There is a useful certificate for an unbeaten team. If a mixture holds every team to expected payoff at most zero, an unbeaten team must tie every opponent assigned positive probability. Otherwise its nonnegative payoffs, including a positive one, would average to a positive number. This necessary condition sharply reduces the candidates needing a full check.

At the type-only level, 76 teams tie the equilibrium average, only nine tie each supported opponent, and checking those nine leaves the three unbeaten teams. The recorded checker covers the entire team pool with exact rational checks after conservative numerical screening. At the simulated-duel level, exactness refers to the recorded payoff matrix, not to unknown true battle probabilities.

= Whole battles are a different experiment

The archived whole-battle study uses 63 selected teams, not all 3,838,380 possibilities. Each pair plays twenty seeded Showdown battles, totaling $binom(63,2) times 20 = "39,060"$. The policy chooses damaging moves, never switches voluntarily, and brings in a favorable replacement after a faint.

Its empirical equilibrium is unique and uses fifteen teams. The team made of the six most-used Pokémon receives 13.7% of the equilibrium weight. Under perfect-switching models, that same team ranks 55th to 62nd among the 63. A weight of 13.7% is a sampling probability in a particular mixture, not a win rate or a grade of competitive quality.

The reversal matters because more detailed damage alone did not repair the abstraction. A team judged by separately choosing an ideal answer to each opponent need not excel when health and move order persist through a battle. Conversely, a damage-only policy with no voluntary switching remains far from human competitive play.

The archived extension with switching reports increased exploitability of the fixed full-battle mixture by 0.232 payoff units, with a 95% interval from 0.101 to 0.349. A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p2-forensics.md")[replay] traced all five flagged hits to a checker that forgot burn after switching. The affected pairs have zero weight against this fixed mixture, so changing their outcomes cannot change its reported exploitability. It is evidence that policy assumptions matter, with an explicit implementation caveat, rather than a settled prescription for play.

Actual use supplies another check. Across 147 typings in pooled Gen 9 OU data, the correlation of duel-equilibrium weight with usage is 0.08. Counting available Pokémon and forms gives 0.40. The primary difference is −0.32, with bootstrap interval −0.56 to −0.08. This comparison does not show that type matchups are irrelevant. It shows that the equilibrium ranking did not predict usage as well as a simple availability ranking in that study.

== Can one replacement beat a fresh draw?

#let dome = json("results/dome-summary.json")
#assert(dome.wins.T49 == 74 and dome.wins.T30 == 64 and dome.battles == 96)
A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/dome.md")[Generation III pilot] gave both searches the same sixteen level 50 specimens with imperfect IVs. Split six into two trios. Each trio sees three opponents and picks two to fight. Score each roster on 48 battles. One search keeps the best two rosters and replaces one member per child. The other draws fresh rosters. Each tries 28, including four shared starters.

After six generations, the evolved roster won #dome.wins.T49 of #dome.battles fresh battles. The best random draw won #dome.wins.T30. Resampling the 48 opposing trios together with both results per roster gives a 95% interval of −2.1 to +22.9 percentage points for the difference (10,000 draws, seed 0). That interval allows a reversal even before varying the specimens or repeating the search. This exploratory comparison isolates a Dome selection decision. It leaves preparation time and elimination tournaments open.

== What did the move catalog leave out?

#let tower = json("results/p14.json").results
#let dragon = tower.contrasts.Salamence
#let steel = tower.contrasts.Metagross
#assert(tower.games == 8464 and tower.caps == 0 and dragon.games == 1400 and steel.games == 1400)
Metang can learn Meteor Mash at level 50 and then evolve on that level. Looking only at the final species' level-up moves misses this route. Bagon can learn Dragon Claw at 49 and still evolve twice by 50.

A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p14.md")[paired Generation III pilot] changed only the lead's moves, keeping its imperfect specimen, training, item, player and two backups fixed. Against #dragon.games fresh late Tower draws, Salamence improved from #dragon.stock to #dragon.alternative wins. Metagross improved from #steel.stock to #steel.alternative. Resampling 20 paired panels of 70 encounters gave 95% intervals of +5.64 to +12.00 and +17.07 to +21.57 percentage points respectively.

In 20 separate streak attempts per team, revised Metagross defeated Silver Anabel five times and revised Salamence twice. Neither won Gold. These results depend on the chosen specimens and heuristic trainer behavior. They compare complete movesets and cannot assign the gains to one attack.

= What to take to a team builder

A cover answers whether a weakness can be reached. It does not answer whether the attacker survives, moves first, can enter safely or has room for the necessary move. A defense sum answers an average under specified attacks. It does not identify the attacks a real opponent will choose. An equilibrium protects against the modeled opponent pool and payoff, not against omitted teams or different battle policies.

These distinctions suggest useful questions before accepting a score. Which defenders are included? Does the player choose the move or receive a random one? Are resources carried between matchups? What legal sets and battle mechanics are represented? What observation would show that the score fails its intended use?

*Exercise.* Keep the eighteen-hit baseline but add Fire attacks instead of Ground attacks. Both Steel/Fairy and Steel/Flying take double damage from Fire. Can this perturbation reverse their order? Their score difference stays $1/4$, so it cannot. A different typing could eventually beat both, which would require checking all other candidates. This separates a pairwise comparison from a global optimum.

*Open question.* Can a simulator-based best-response search find a team outside the 63-team pool that exploits its empirical equilibrium? The current finite tournament cannot answer that question. Enlarging the team pool changes the guarantee even if every archived battle and equilibrium calculation is correct.

= Sources and reproducibility

The repository's #link("https://github.com/arclabs561/games/tree/main/pokemon")[Pokémon study] retains the chart, scoring functions, data and tests. The minimum single-type cover is independently enumerated in the scoring tests. The defense proof reads the retained Ground sensitivity JSON at build time and asserts its key fractions. The team section reads the retained team JSON to check the battle count per pair and equilibrium support size.

The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/score-sensitivity.md")[score sensitivity note] fixes the candidates and lists all six reference choices. The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/team-study.md")[team study] specifies sets, policies, exact certificates and simulation limitations. The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/usage-test.md")[usage comparison] gives the bootstrap design. These are archived analyses, not new experiments for this paper.

Schmitz's #link("https://quantimschmitzcom.wordpress.com/2021/07/30/the-objectively-best-pokemon-type-according-to-game-theory/")[2021 type-game article] motivates the duel model. The repository reproduces its single-type equilibrium. His #link("https://quantimschmitzcom.wordpress.com/2023/08/12/the-best-pokemon-type-combinations-according-to-game-theory/")[2023 typing extension] disagrees with the repository's dual-typing equilibrium despite matching the published damage examples. The cause remains open.

The team search uses the double-oracle approach of McMahan, Gordon and Blum, “Planning in the presence of cost functions controlled by an adversary,” ICML 2003. #link("https://github.com/smogon/pokemon-showdown")[Pokémon Showdown] supplies the battle simulator. #link("https://github.com/PokeAPI/pokeapi")[PokeAPI] supplies recorded facts about typings, stats and moves. #link("https://www.smogon.com/stats/")[Smogon usage statistics] describe team inclusion rather than attacks received. The repository's data note distinguishes code licenses from the permissions for the underlying data.
