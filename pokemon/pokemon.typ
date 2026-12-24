#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "A weakness for everything", game: "Pokémon")
#import "field_graphics.typ": sea, ink, mint, gold, matchup, crossing, gauge, ring-match
#show heading: set text(fill:sea)
#set table(fill:(x,y) => if y == 0 {mint} else if calc.odd(y) {rgb("f2f8f5")} else {white})
#show table: set text(fill:ink)
#show figure.caption: set text(fill:ink)
#show math.equation.where(block:true): set text(fill:sea)

#let ground = json("results/ground-defense.json")
#assert(ground.typings == 146)
#assert(ground.steel_fairy == ("53/4", "2"))
#assert(ground.steel_flying == ("27/2", "0"))
#assert(ground.other_typings_minimum_intercept == "57/4")
#let teams = json("results/teams.json")
#assert(teams.common.battles.games == 20)
#assert(teams.common.battles.equilibrium.len() == 15)

Pokémon battle using moves. Each move has a type, such as Fire or Water, and each creature has one or two types. Water attacking Fire deals double damage from the type chart. Fire attacking Water deals half. A multiplier above one is called super-effective.

Pick seven attack types. Try to leave no single-type defender without a weakness you can hit. Plain Normal forces you to take Fighting. Which six would you put beside it?

Seven can do the job. Yet the same collection can fail against one Water/Ground Pokémon. Later, even a team with the right attack loses before it can use it. The questions change from “Have I brought an answer?” to “Will I get a turn?”

#figure(visb(matchup),caption:[Grass hits both types for double damage. Multiply across each row. A zero cancels a weakness.])

The proofs use the Generation 6 type chart alone. To see why an attack may never land, turn to Dragonite at the 35th trainer in §7.3. There we use Emerald’s Generation III rules, where a move’s type decides whether it uses Attack or Special Attack.

= Seven attacks, with a proof

Normal has already claimed one of your seven places. Can you make six more defenders demand a place each?

A *cover* is a set of attack types such that every defender in a specified collection has at least one super-effective weakness in the set. For single-type defenders, the following seven rows give a lower bound.

#table(columns: (1fr, 1.7fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Defender], [All its weaknesses]), table.hline(),
 [Normal], [Fighting], [Electric], [Ground],
 [Water], [Electric, Grass], [Psychic], [Bug, Ghost, Dark],
 [Bug], [Fire, Flying, Rock], [Dragon], [Ice, Dragon, Fairy],
 [Fairy], [Poison, Steel], table.hline())

*Proposition 1.* Covering all eighteen single types requires at least seven attack types.

*Proof.* Each row needs an attack from its right-hand list. No attack appears in two lists, so one chosen attack cannot serve two of these seven defenders. At least seven choices are necessary. In particular, Fighting and Ground are compulsory. $qed$

*Try your seven.* Choosing one attack from each row is necessary, but your choices must also handle the eleven defenders missing from the table. Fighting, Ground, Electric, Dark, Flying, Ice and Poison work. Check them in six groups.

#table(columns: (1fr, 2fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Attack], [Other defenders it covers]), table.hline(),
 [Fighting], [Ice, Rock, Dark, Steel],
 [Ground], [Fire, Poison], [Electric], [Flying],
 [Dark], [Ghost], [Flying], [Grass, Fighting], [Ice], [Ground], table.hline())

Thus seven is both necessary and sufficient. Exhaustively checking sets of seven yields ten covers. The seven rows and one working cover prove the minimum without enumerating the other covers.

This is an instance of *set cover*. Each attack supplies a set of vulnerable defenders. The goal is to choose few attacks whose sets together contain all defenders. The disjoint weakness lists act as a certificate of difficulty. Anyone can inspect them independently of the search that found a solution.

= Two types change the problem

Put a Water/Ground defender in front of your seven attacks. Electric handled Water. Ice handled Ground. Before adding an eighth attack, try those two. Against a dual typing, multiply the two chart entries. Ice gives

$ (1/2) times 2 = 1. $

Electric against that typing gives $2 times 0 = 0$. Neither attack is super-effective. In fact, none of the seven attacks constructed above hits Water/Ground super-effectively. Grass, omitted from that cover, gives $2 times 2 = 4$.

Let $m(a,t)$ be the multiplier of attack type $a$ against typing $t$. For a pair of types $u,v$, the rule is

$ m(a,(u,v)) = m(a,u) m(a,v). $

Covering each component separately does not cover their product. Resistance can cancel weakness, and immunity can erase it completely. This is why a single-type coverage chart cannot certify coverage of dual typings.

There are $18 + 18 times 17 / 2 = 171$ theoretical typings, counting singles and unordered pairs of distinct types. The word theoretical matters. The collection includes typings for which the selected generation has no Pokémon. Requiring coverage of all of them is a stronger chart puzzle than requiring coverage of available creatures.

Water/Ground forces Grass. Bug/Steel forces Fire. The table collects ten defenders whose weakness lists never share an attack. Each row therefore demands a separate place in the collection.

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

Suppose you have a Ground attack and gain a Normal attack without giving anything up. Against a Flying defender, you can now deal neutral damage instead of none. Against any other defender you can still choose Ground. A score for available attacks should respect that choice.

For an attack set $A$ and a defender $t$, define the best available multiplier

$ b(A,t) = max_(a in A) m(a,t). $

Give each defender a nonnegative weight $w_t$, representing how much its matchup counts. Equal weights count every defender equally; encounter frequencies can make common defenders matter more. The score adds each defender's best available multiplier:

$ O(A) = sum_t w_t b(A,t). $

*Proposition 3.* Adding an available attack cannot lower $O$ if the weights stay fixed and the player remains free to choose the best attack.

*Proof.* For every defender, taking the maximum over a larger set cannot reduce it. Multiplication by a nonnegative weight preserves this inequality, and summation preserves it again. $qed$

A historical score in the notebook instead gives two points per type hit super-effectively, subtracts one per type resisted and subtracts two per type immune. These sets can overlap. Ground alone scores six. Adding Normal drops the score to two, despite giving a neutral answer to Flying, which Ground cannot hit at all. No defender's best available multiplier became worse.

Now suppose the Normal move must replace recovery. Losing that recovery could legitimately lower the team's score. Proposition 3 applies to gaining an option for free, with fixed weights. The historical penalty instead charges for an attack the player could simply decline to use.

= The best defender changes after one extra hit

Would you rather have Steel/Fairy's resistances or Steel/Flying's immunity to Ground? The answer depends on which attacks arrive. To make that dependence visible, suppose that one hit of each attack type arrives, each with one unit of damage before the chart. Add the eighteen resulting multipliers. Lower is better. Restrict the candidates to the #ground.typings typings represented among Generation 7 forms.

The recorded exact sums put Steel/Fairy first at $53/4 = 13.25$ and Steel/Flying second at $27/2 = 13.50$. Every other candidate starts at $57/4 = 14.25$ or more. Steel/Fairy's advantage is only a quarter point.

Now add $x$ extra Ground hits per round of eighteen attacks, allowing $x$ to be a nonnegative average frequency. Steel/Fairy takes double damage from Ground. Steel/Flying is immune. Their scores become

$ D_("Fairy/Steel")(x) = 53/4 + 2x, $
$ D_("Flying/Steel")(x) = 27/2. $

*How many extra Ground hits would change your pick?* Steel/Fairy begins a quarter point ahead and loses two points per added hit. They meet when $2x = 1/4$, or $x = 1/8$.

#figure(visb(crossing(8*53/4,8*27/2)), caption:[At the gold dot both defenders take 108 damage. Steel/Fairy starts at 106 and takes two more points per Ground hit. Steel/Flying stays at 108. Lower is better.])

*Proposition 4, using the recorded chart sums.* Steel/Fairy is the unique winner below $x=1/8$. The two typings tie there. Steel/Flying is the unique winner above it.

*Proof.* The two lines cross as calculated. Every other candidate has intercept at least 14.25 and nonnegative slope, since damage multipliers cannot be negative. Such a candidate always stays above Steel/Flying's constant score of 13.50. Below the crossing, Steel/Fairy is better still. $qed$

One extra Ground hit in eight rounds erases the advantage. This is sensitivity to an explicit opponent distribution. Dividing all sums by $18+x$ converts them into average damage per hit without changing which typing wins.

Real opponents choose moves. A usage count records how often a Pokémon appears on teams, not which attacks it lands. In the archived usage-weighted chart analysis, choosing the opponent's best native-type attack favors Electric/Flying on defense. Choosing randomly between the opponent's types favors Steel/Flying. The same usage weights support different answers because the attack policy differs.

= Percentiles do not remove judgment

Can a starter become the highest-scoring choice without changing its stats, moves or opponents? The notebook ranks Pokémon by adding a base-stat percentile to a typing percentile. Base stats are the species' built-in values for HP, Attack, Defense, Special Attack, Special Defense and Speed; the score uses their total. The typing component combines separately rescaled attack and defense sums. A percentile describes position in a comparison list: a higher percentile means that more entries rank below the candidate. Changing that list can change the importance of a fixed numerical difference.

Keep the same twenty-one fully evolved starter species from Generations 1 through 7, always using their ordinary forms. The reference lists can also contain alternate forms, including Mega Evolutions, even though the candidates never change. Empoleon has total base stats 530 and Infernape 534. Across all Generation 7 forms, their stat percentiles differ by 1.26 points. Among the starters alone, the difference is 33.33 points. The four-point stat advantage has not changed. Its contribution to the score has grown about 26.5 times.

#table(columns: (1.7fr, 1fr), stroke: none, inset: 5pt,
 table.hline(), table.header([Reference list], [Winner]), table.hline(),
 [All forms], [Empoleon], [Exclude Megas], [Empoleon],
 [One base form per species], [Empoleon], [Only starters], [Infernape], table.hline())

The table changes the reference list, not the twenty-one candidates. In its last row, only the stat reference becomes starter-only. With typing scores held fixed, that change reverses 35 of the 210 pairwise candidate orders. The number 210 is $21 times 20 / 2$. This is a deterministic change in scoring, not sampling noise and not a change in opponents.

Would you replace Empoleon with Infernape because the comparison list got shorter? No battle condition has changed. Neither reference has been established as battle value. Equal weights on percentiles import the spacing of their reference populations. They do not establish equal importance in play. Name those populations and the intended objective when reporting the winner.

= From individual matchups to six-member teams

Imagine your one answer to an opponent wins with half its HP left. The next opponent needs that same answer. Does it enter fresh, or must it fight with the health it has left? The score below gives it a fresh assignment each time. Switching costs and damage carried between fights come later.

The Generation 9 team study fixes forty frequently used Pokémon and chooses six without repetition. There are

$ binom(40,6) = "3,838,380" $

possible teams. Each species receives one fixed set of moves, stats and ability. The comparison excludes items and Terastallization and uses four damaging moves. Those four moves overlap players' four most-used moves by only 1.25 on average. Recovery, hazards and setup are missing.

Imagine one member wins a duel with half its HP left. Give it a matchup score of $+0.5$ and its opponent $-0.5$. Each team then picks its best member separately against every opposing Pokémon and averages those scores. Subtract the opposing team's average to compare the teams.

Let $M(p,q)$ be the signed fraction of HP retained by the winner of an individual matchup, positive when $p$ wins. For teams $A$ and $B$ of six, define

$ H(A,B) = 1/6 sum_(q in B) max_(p in A) M(p,q), $
$ G(A,B) = H(A,B) - H(B,A). $

Each side gets its best answer to every opposing member. The difference is antisymmetric, meaning $G(A,B)=-G(B,A)$, and a team ties itself. This gives a clean zero-sum game. It does not describe a sequence of legal switches. The same answer may be used repeatedly, with no cost or loss of HP carried between its assignments.

The type-only model contains three teams that never score below zero against any team in the pool. Each contains Raging Bolt, Iron Treads, Zapdos and Primarina, plus any two of Kingambit, Dragonite and Ting-Lu. Adding fixed moves eliminates every unbeaten pure team, and none reappears after abilities, stats or simulated duels enter the model.

If every fixed team has a counter, committing to one team can give an informed opponent a target. Randomly choosing among several teams can remove that advantage. An *equilibrium mixture* randomizes over teams so that no opponent has positive expected payoff against it. In an antisymmetric finite game its value is zero. For an intuitive justification, any mixture ties an identical mixture, preventing either player's guaranteed value from lying strictly on its favorable side of zero. The finite minimax theorem supplies a mixture attaining the bound.

There is a useful certificate for an unbeaten team. If a mixture holds every team to expected payoff at most zero, an unbeaten team must tie every opponent assigned positive probability. Otherwise its nonnegative payoffs, including a positive one, would average to a positive number. This necessary condition sharply reduces the candidates needing a full check.

At the type-only level, 76 teams tie the equilibrium average, only nine tie each supported opponent, and checking those nine leaves the three unbeaten teams. The recorded checker covers the entire team pool with exact rational checks after conservative numerical screening. At the simulated-duel level, exactness refers to the recorded payoff matrix, not to unknown true battle probabilities.

= Whole battles are a different experiment

Does the ranking survive when Pokémon must take turns and carry their remaining health into the next matchup? The archived whole-battle study uses 63 selected teams, not all 3,838,380 possibilities. Each pair plays twenty seeded Showdown battles, totaling $binom(63,2) times 20 = "39,060"$. The policy chooses damaging moves, never switches voluntarily, and brings in a favorable replacement after a faint.

Its empirical equilibrium is unique and uses fifteen teams. The team made of the six most-used Pokémon receives 13.7% of the equilibrium weight. Under perfect-switching models, that same team ranks 55th to 62nd among the 63. A weight of 13.7% is a sampling probability in a particular mixture, not a win rate or a grade of competitive quality.

Keep the common team and change how it must fight. Its ideal answers no longer arrive independently at full health. Health and move order persist, and the ranking reverses. More detailed damage alone did not repair the earlier abstraction. The new damage-only policy, with no voluntary switching, still remains far from human competitive play.

What happens if the player can switch voluntarily? *Exploitability* measures the best expected score an opponent can obtain against a fixed team mixture. The archived extension with switching reports increased exploitability of the fixed full-battle mixture by 0.232 payoff units, with a 95% interval from 0.101 to 0.349. A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p2-forensics.md")[replay] traced all five flagged hits to a checker that forgot burn after switching. The affected pairs have zero weight against this fixed mixture, so changing their outcomes cannot change its reported exploitability. It is evidence that policy assumptions matter, with an explicit implementation caveat, rather than a settled prescription for play.

Does the type model at least rank the typings people use most often? The usage study pools twelve months of Generation 9 OverUsed, a competitive singles format on Showdown. Across 147 typings, the rank correlation of duel-equilibrium weight with usage is 0.08. Counting available Pokémon and forms gives 0.40. The primary difference is −0.32, with bootstrap interval −0.56 to −0.08. A correlation near zero means little agreement between the two rankings. More available species can make a typing common even when its equilibrium weight is small. This comparison does not show that type matchups are irrelevant. It shows that the equilibrium ranking did not predict usage as well as a simple availability ranking in that study.

#let tower-search = json("results/p80.json")
#let podium = tower-search.summary.ranked.slice(0, 3)
#let comparison = tower-search.summary.primary
#assert(comparison.candidate_index == 0 and comparison.reference_index == 128 and not comparison.advance)

*Would you replace Dodrio with Ursaring?* In the Emerald Battle Tower you take three Pokémon. The first opens each battle. The team heals between victories. A loss ends the streak. Which third Pokémon would you bring behind Metagross and Latios?

#context if target()=="html" { html.elem("span",attrs:(id:"tower-podium")) }
#figure(block(fill: rgb("f5f1e6"), inset: 10pt, radius: 3pt)[
  #set text(fill: rgb("233c34"))
  #text(weight: "bold", size: 10.5pt)[EMERALD  /  BATTLE TOWER  ·  LEVEL 50]
  #v(5pt)
  #table(columns: (auto, 1fr, auto), stroke: none, inset: 5pt,
    table.header([Rank], [Lead → reserves], [Mean wins]),
    ..podium.map(r => ([#r.rank], [#r.names.join(" → ")], [#calc.round(r.mean, digits: 2)])).flatten(),
  )
], caption: [The three longest average streaks among #tower-search.teams.len() entries. Each faced the same #tower-search.scores.first().len() simulated trainer lists. We chose the Ursaring lineup before this test. The ranking is exploratory.])

Ursaring’s team lasted longer on #comparison.longer paired attempts, tied on #comparison.equal and stopped sooner on #comparison.shorter. Its mean gain was #calc.round(comparison.mean, digits: 3) wins, with a 95% interval from #calc.round(comparison.interval.first(), digits: 3) to #calc.round(comparison.interval.last(), digits: 3). The paired sign-flip test gave $p = #calc.round(comparison.p, digits:5)$. Neither team reached 70 wins.

*Keep the old team under the planned rule.* The gain had to exceed one win, with a positive lower interval bound and $p < 0.05$. It missed the first condition. We also changed the other two Pokémon. Metagross lost Shadow Ball. Latios traded Dragon Claw for Psychic. The Lum Berry and Leftovers also traded places. The new catalog allowed only repeatable teaching routes. The search screened one of six orders for each of 1,499,784 species trios, with one fixed build per species. The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p80.md")[P80 record] gives the full comparison, including 10,000 paired bootstrap redraws and 100,000 sign flips with seed 80. The comparison tells us what happened to the whole lineup.

#import "trio_radar.typ": route, wheel
#let finalists = podium.slice(0,2)
#assert(finalists.map(r => r.names.last()) == ("Ursaring","Dodrio"))
#let passages = finalists.map(r => {
  let scores = tower-search.scores.at(r.index)
  (0,7,14,21,28,34,35).map(k => scores.filter(s => s >= k).len())
})
#let (bear,bird) = passages
#let beat(c) = calc.round(100*c.last()/c.at(5),digits:1)
#assert(beat(bird) > beat(bear) and bear.last() > bird.last())

*Who would you take if you could start at battle 35?* Anabel guards the Silver Symbol. Dodrio’s team won #bird.last() of its #bird.at(5) meetings with her (#beat(bird)%). Ursaring’s team won a smaller share, #bear.last() of #bear.at(5) (#beat(bear)%). How did it earn more Silver Symbols?

You have to get there first. Look at battles 29–34. Of the #bear.at(4) streaks that reached battle 29 with Ursaring, #bear.at(5) survived all six opponents. With Dodrio, #bird.at(5) of #bird.at(4) made it through.

Multiply the fraction that reached Anabel by the fraction that beat her once there. The number of meetings cancels.

#for (i,r) in finalists.enumerate() {
  let (starts,met,won) = (0,5,6).map(k => str(passages.at(i).at(k)))
  $ #r.names.last() quad frac(#met,#starts) times frac(#won,#met) = frac(#won,#starts) $
}

Ursaring’s lineup finished #(bear.last() - bird.last()) Silver wins ahead. The teams reached Anabel on different subsets of the original #bear.first() lists. To answer the question about starting there, we would have to play her on every list.

#figure(visb(block(width:if phone {170pt} else {352pt},[
  #grid(columns:if phone {(170pt,)} else {(170pt,170pt)},gutter:10pt,
    ..finalists.enumerate().map(((i,r)) => block(fill:rgb("#f7faf1"),[
      #block(width:100%,inset:4pt,fill:rgb("#352f60"),align(center,text(fill:white,weight:"bold",r.names.last()+"’s trio")))
      #route(passages.at(i))
      #block(width:100%,fill:rgb("#eae6f6"),inset:4pt,align(center,text(fill:ink,size:10pt)[#passages.at(i).at(5) met Anabel · #passages.at(i).last() won]))
    ])))
])), caption:[Ursaring’s team got #(bear.at(5) - bird.at(5)) more chances at Silver. Read clockwise from battles 1–7. A spoke gives the share of attempts that finished that stretch among those that started it. Rings mark 20% steps. Only the last spoke covers one battle.])

#let opening-trio = tower-search.teams.at(podium.first().index)
#let tower-bases = json("results/width.json").details
#let attack-stats(m) = {
  assert(m.nature in ("Adamant", "Calm"))
  ("hp","atk","def","spa","spd","spe").map(k => {
    let core = calc.floor((2*tower-bases.at(m.species).base.at(k) + m.ivs.at(k) + calc.floor(m.evs.at(k)/4))*m.level/100)
    if k == "hp" { core + m.level + 10 } else {
      let raised = if m.nature == "Adamant" { "atk" } else { "spd" }
      let lowered = if m.nature == "Adamant" { "spa" } else { "atk" }
      calc.floor((core+5) * (if k == raised {110} else if k == lowered {90} else {100}) / 100)
    }
  })
}
#let metagross = opening-trio.at(0)
#let latios = opening-trio.at(1)
#let portraits = (metagross,latios)
#assert(metagross.species == "Metagross" and latios.species == "Latios")

#figure(visb(block(width:if phone { 170pt } else { 352pt },[
  #grid(columns: if phone { (170pt,) } else { (170pt,170pt) }, gutter: 10pt,
    ..portraits.map(m => block(fill:rgb("#f7faf1"),[
      #block(width:100%,fill:rgb("#184951"),inset:4pt,align(center,text(fill:white,weight:"bold",m.species)))
      #wheel(attack-stats(m))
    ])))
])), caption: [The two teammates favor different attacks. Each ring adds 50 points, up to 250. These are level 50 stats before items and battle effects.])

Compare the top right spoke (Attack) with the top left (Special Attack). Metagross has #attack-stats(metagross).at(1) Attack. Latios has only #attack-stats(latios).at(1), yet its Special Attack reaches #attack-stats(latios).at(3). In Emerald, Earthquake uses Attack and Psychic uses Special Attack. The two Pokémon give you different ways through a tough defense.

== Can one replacement beat a fresh draw?

#let dome = json("results/dome-summary.json")
#assert(dome.wins.T49 == 74 and dome.wins.T30 == 64 and dome.battles == 96)
Can repeatedly improving a roster beat trying equally many unrelated rosters? This is a question about how to search, not proof that the winning roster is best.

A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/dome.md")[Generation III pilot] gave both searches the same sixteen level 50 specimens with imperfect IVs, the individual stat values that distinguish two Pokémon of the same species. Choose six specimens and split them into two groups of three. Each group sees an opposing team of three Pokémon and selects two of its own members for the battle. Score each roster on 48 battles. One search keeps the best two rosters and replaces one member per child. The other draws fresh rosters. Each tries 28, including four shared starters.

After six generations, the evolved roster won #dome.wins.T49 of #dome.battles fresh battles. The best random draw won #dome.wins.T30. Resampling the 48 opposing trios together with both results per roster gives a 95% interval of −2.1 to +22.9 percentage points for the difference (10,000 draws, seed 0). That interval allows a reversal even before varying the specimens or repeating the search. This exploratory comparison isolates a Dome selection decision. It leaves preparation time and elimination tournaments open.

== What did the move catalog leave out?

#let tower = json("results/p14.json").results
#let dragon = tower.contrasts.Salamence
#let steel = tower.contrasts.Metagross
#assert(tower.games == 8464 and tower.caps == 0 and dragon.games == 1400 and steel.games == 1400)
Before comparing teams, check which moves they can legally bring. Evolution can hide a useful route: a move learned by an earlier stage may remain available after it evolves. Metang can learn Meteor Mash at level 50 and then evolve on that level. Looking only at the final species' level-up moves misses this route. Bagon can learn Dragon Claw at 49 and still evolve twice by 50.

In Emerald's Battle Tower, three Pokémon face a succession of opposing trios. Winning 35 trainers in a row earns Silver; winning 70 earns Gold. The lead is the Pokémon sent out first.

A #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p14.md")[paired Generation III pilot] changed only the lead's moves, keeping its imperfect specimen, training, item, player and two backups fixed. Against #dragon.games fresh late Tower draws, Salamence improved from #dragon.stock to #dragon.alternative wins. Metagross improved from #steel.stock to #steel.alternative. Resampling 20 paired panels of 70 encounters gave 95% intervals of +5.64 to +12.00 and +17.07 to +21.57 percentage points respectively.

In 20 separate streak attempts per team, revised Metagross defeated Silver Anabel five times and revised Salamence twice. Neither won Gold. Checking the learning routes changed which movesets the search could try, and those replacements won more of these battles. These results depend on the chosen specimens and heuristic trainer behavior. They compare complete movesets and cannot assign the gains to one attack.

== The 35th trainer

#let tries = json("results/p24.json")
#let again = json("results/p28.json")
#let clips = json("results/silver-replays.json")
#let opening = clips.first().battles.first().opening
#let dr = tries.lengths.first()
#let la = tries.lengths.at(1)
#let silver = xs => xs.filter(x => x >= 35).len()
#let only = (a,b) => a.enumerate().filter(p => p.at(1) >= 35 and b.at(p.first()) < 35).len()
#let plus = only(la, dr)
#let minus = only(dr, la)
#let both = silver(la) - plus
#assert(tries.teams.first().rev() == tries.teams.at(1))
#assert(tries.teams.slice(0,2) == again.teams.slice(0,2))
#assert(dr.len() == la.len() and silver(dr) == minus + both)
#assert(clips.first().game.trainer == 1022 and opening.choice == "move 1")
#let turn = clips.first().index
#let other = clips.last().index
#let player = read("emerald_player.js")
#let gate = "risk >= switchRisk * me.hp"
#assert(player.contains(gate))

You have won 34 consecutive trainer battles without losing. That is a streak of 34. Your three Pokémon heal between trainer battles, but damage and fainting persist while you fight one trainer’s team. Anabel sends out Alakazam. One more win earns the Silver Symbol. Lose and you start over.

Earlier we multiplied two entries from the type chart. Here the multiplication might end a streak. Ice hits both Dragon and Flying for double damage. Dragonite takes four times the usual damage. Latios is Dragon and Psychic. It takes twice the usual damage. Which would you send out first?

The catch is that you had to choose before the first trainer. In a simulation of Emerald's Battle Tower we tried Dragonite, Tyranitar and Latios in that order, then reversed it. We used level 100 and allowed trades. Every Pokémon retained its moves, ability, nature, item, IVs and EVs when we reversed the order. The player program also stayed fixed. Both orders reached Anabel on attempt #(turn + 1).

*What did the player know?* Our program could see the opposing Alakazam’s species but had yet to see it use a move. In that case it assumes a #{opening.threat.basePower}-power attack of the opponent's own type. It expects a Psychic attack because Alakazam is Psychic. This Alakazam knew Thunder Punch, Fire Punch, Ice Punch and Disable. None was Psychic.

*Whose estimate is it?* We wrote two decision programs, one controlling our trio and one approximating Anabel’s choices. Each submits its own move or switch. We run Pokémon Showdown locally as the battle engine. Showdown knows the actual moves and stats of both sides. The player used in this experiment estimates the active opponent’s stats from its species and level. Its threat estimate uses only the last revealed move, falling back to a type-based guess when none is available.

#let level-factor = 2 * opening.level / 5 + 2
#let risk = (level-factor * opening.threat.basePower * opening.attack / opening.defense / 50 + 2) * 1.5 * 0.925
#assert(calc.abs(risk - opening.risk) < 0.00001)
#block(breakable:false)[
The decision turns on estimated damage: did Dragonite look likely to survive one hit? Try the arithmetic. Our player guessed #opening.attack for Alakazam's Special Attack and knew Dragonite's Special Defense was #opening.defense. Its level factor was #level-factor. It allowed a factor of 1.5 for an attack matching Alakazam's type and used 0.925 for the damage roll.

$ (#level-factor times #opening.threat.basePower times #opening.attack / (#opening.defense times 50) + 2) times 1.5 times 0.925 approx #calc.round(risk). $
]

#block(breakable:false)[
Here is one condition in the player's rule for switching out.

#raw(gate, block: true, lang: "js")

For this player, `switchRisk` is one. Dragonite had #opening.hp hit points. The program estimated that the incoming hit would cost about #calc.round(opening.risk). The condition failed. Dragonite stayed in.
]

#figure(table(
  columns: (1fr,auto,auto), align: (left,right,right), inset: 4pt,
  table.hline(), table.header([Attack],[Slot],[Estimated hit]),table.hline(),
  ..opening.moves.map(m => ([#m.name], [#m.slot], [#calc.round(m.estimate,digits:1)])).flatten(),
  table.hline(),
),caption:[Dragon Claw ranked first. Each estimate is the damage in hit points the player expected to deal if Dragonite got to attack.])

*Who chose Ice Punch?* We wrote the move selector in `p20_ai.js`. It starts each move at 100 points. Here it added four for a predicted knockout. These are two lines from the selector.

#let trainer = read("p20_ai.js")
#let tie = "const tied=rows.filter(r=>r.score===best);"
#let high = "const best=Math.max(...rows.map(r=>r.score));"
#assert(trainer.contains(high) and trainer.contains(tie))
#block(breakable:false)[
#set text(size: 10pt)
#raw(high + "\n" + tie,block:true,lang:"js")
]

#let ai = clips.first().battles.map(b => b.trainer.rows)
Ice Punch scored #ai.first().at(2).score against Dragonite. Against Latios, Ice Punch and Disable both scored #ai.last().at(2).score. The program draws at random among the highest scores. This time it chose Disable.

*Who moved first?* The player submitted #raw(opening.choice), meaning the first move in its own list. Anabel's program submitted #raw(clips.first().battles.first().commands.first().last()), Ice Punch. Our battle loop passes the two choices to Showdown with `b.commitChoices();`. The engine resolves the turn under Generation III rules. Alakazam was faster.

#let log = clips.first().battles.first().log
#let hit = log.find(line => line.starts-with("|-damage|p1a: Dragonite|"))
#let faint = log.find(line => line.starts-with("|faint|p1a: Dragonite"))
#assert(hit.ends-with("0 fnt"))
#block(breakable:false)[
Here are two lines from Showdown's replay.

#raw(hit + "\n" + faint, block:true)

The first line says that our active Pokémon (`p1a`) has zero hit points left. The second records the faint. You can find Dragon Claw in our command list but you won't find Dragonite using it on this turn.
]

#figure(visb(gauge(opening.hp,calc.round(risk))),caption:[The player expected Dragonite to survive. The lower bar shows the recorded result. The first bar subtracts the rounded estimate from its starting HP.])

Snorlax eventually knocked out Latios, ending the streak at #dr.at(turn).

With Latios first, Alakazam tried Disable and missed. Latios survived the next turn's Ice Punch and knocked out Alakazam with its second Dragon Claw. Tyranitar finished the battle. That order won #la.at(turn) consecutive trainer battles before its first loss.

On attempt #(other + 1), Ice Punch knocked out Dragonite on the first turn again. This time Tyranitar defeated all three Pokémon on Anabel’s team and won the battle. The order with Latios first lost to Snorlax. We chose these two examples because they disagree.

#figure(table(
  columns: (1fr,auto), inset: 4pt, align:(left,right),
  table.hline(),table.header([Who earned Silver?],[Pairs]),table.hline(),
  [Only Latios first],[#plus],
  [Only Dragonite first],[#minus],
  [Both orders],[#both],
  [Neither order],[#(dr.len() - plus - minus - both)],
  table.hline(),
),caption:[Latios first earned Silver on #(plus - minus) more attempts. Within a pair, both orders faced identical trainer teams and starting random seeds at each battle. Different attempt pairs used different schedules.])

Check the subtraction. Both orders get credit for the #both shared successes. Only the #plus and #minus one-sided results matter to the difference. In a second set of #again.lengths.first().len() new attempts, Latios first earned Silver #silver(again.lengths.at(1)) times and Dragonite first #silver(again.lengths.first()) times.

The search actually selected for average streak length. Five runs tried changing members, moves, training, items and order. We chose the challenger before playing the #dr.len() test pairs. Latios first averaged #calc.round(tries.primary.difference,digits:1) extra wins before a loss, with a 95% interval from #calc.round(tries.primary.interval.first(),digits:1) to #calc.round(tries.primary.interval.last(),digits:1) from resampling whole pairs. Only the order changed in this comparison. A player who remembers Anabel's moves might switch immediately and get a different answer.

== Can the best team lose every time?

#let cross = json("results/p48.json").generations.at(2)
#let cert = json("results/team-equilibrium.json").at(2)
#let cycle = (2, 11, 12)
#assert(cert.corrected_cycles.contains(cycle))
#assert(cert.leader == cycle.first() and cert.minimum == "1/2")
#let trio(i) = cross.teams.at(i).team.map(m => m.species).join(", ")
#for i in range(3) {
  assert(cross.matrix.at(cycle.at(i)).at(cycle.at(calc.rem(i+1,3))) == 1)
}

*Cover the last column and pick A, B or C.* Your opponent sees your choice and may choose either of the other two. Would you take the team with the best tournament average?

#figure(visb(ring-match(cycle.map(trio))),caption:[A beat B, B beat C and C beat A. Each matchup recorded 32 wins in 32 games. We found this loop after playing the tournament.])

Team A, Alakazam with Nidoqueen and Heracross, earned #calc.round(100 * cert.average,digits:1)% of the available points against the other 14 teams. Each opponent team contributed equally to this average, which led the table. Team C, Tyranitar with Swampert and Registeel, nevertheless beat A in all 32 recorded battles. No single number can put A above B, B above C and C above A. This is called *nontransitivity*.

These are level-100 Generation III singles, with three Pokémon per team and one active at a time. Both sides use the same fixed decision program, which usually chooses the move with the largest estimated immediate damage. We sampled sets from Showdown, gave them imperfect stats and required distinct species and held items. For each of five searches we kept the first random team, the best of 32 random trials and the winner of an equal-budget evolutionary search. These teams need not be obtainable on one Emerald save.

For each pair of teams we ran 16 starting random seeds twice, swapping the two teams’ sides for the second battle. That gives 32 battles, grouped into 16 paired repetitions. Of #cert.raw_cycles.len() majority loops in this generation, #cert.corrected_cycles.len() passed a stricter check. Each edge needed a two-sided sign test on the paired seeds, omitting tied seeds. We applied Holm's correction at 5% across 420 matchups in four generations. This exploratory check assumes independent seeds and equally likely directions under the null. The teams, opponents and player still limit the conclusion.

Return to the type-chart game. Replace each type with a trio, and put its share of points against each opponent in the table. A draw earns half. For a random choice of team with probabilities $p_i$, the score against column $j$ is $sum_i p_i M_(i j)$. Can we make every column pay at least half? Here $M_(i j)$ is team $i$'s recorded share of points against team $j$, rather than the HP-based score used earlier.

Yes, for this measured table. The same solver used for types found a distribution on #cert.weights.filter(x => x != "0").len() of the 15 entries. We checked every column with exact fractions. Since opposite entries sum to one, an opponent using the same distribution also holds us to half. The guarantee requires choosing in secret. It applies to the recorded scores, and a new opponent or a different player can break it.

A different question asks whether the final team lost to its own starting team. Across all four generations none of the 20 finalists lost a majority to the first randomly drawn team from its own search. That starting team was the comparison reference and need not have been the finalist’s genetic ancestor. Testing only those pairs would have missed the loop.

#let advice = json("results/p87.json")
#let lead-example = advice.learned.examples.first1
#let members = lead-example.members
#let scores = lead-example.scores
#assert(advice.orders == ((0,1,2),(0,2,1),(1,0,2),(1,2,0),(2,0,1),(2,1,0)))
#assert(scores.at(0) == scores.at(1) and scores.at(2) == scores.at(3) and scores.at(4) == scores.at(5))
#assert(members.first().speed == calc.max(..members.map(m => m.speed)))
#let lead-count(n) = str(n).clusters().enumerate().map(((i,c)) => if i > 0 and calc.rem(str(n).len()-i,3) == 0 { "," + c } else { c }).join()
#let lead-round(n) = calc.round(n, digits: 3)
#let lead-percent(n, total) = calc.round(100 * n / total, digits: 1)

#context if target() == "html" { html.elem("span", attrs: (id: "lead-advice")) }
#block(breakable: false)[
== Should your fastest Pokémon go first? <lead-advice>

Now choose a lead without seeing the next trainer. Keep the three Pokémon and all their moves, items and stats. In an Emerald level-50 test, the second recorded trio gave the following scores. A score counts consecutive trainer victories before the first loss, draw or timeout, capped at 70. The team heals between trainers.

#figure(table(
  columns: (1fr, auto, auto), inset: 4pt, align: (left, right, right),
  table.hline(), table.header([First Pokémon], [Speed], [Wins]), table.hline(),
  ..members.enumerate().map(((i,m)) => ([#m.name], [#m.speed], [#scores.at(2*i)])).flatten(),
  table.hline(),
), caption: [The fastest lead finished between the other two. Each order faced the same trainer list. Both reserve orders gave the same score for each lead in this example.])
]

Starting with #members.last().name, sending the fastest Pokémon first adds #(scores.first() - scores.last()) win and clears the first seven battles. Starting with #members.at(1).name, the same advice costs #(scores.at(2) - scores.first()) win. The reference order determines the sign.

We compared fastest first with a learned rule. Each species earned its average difference between the two streaks it led and the average of all six orders of its training trios. The species with the highest score got the lead. Five versions learned from separate groups of earlier teams. They then faced the same #lead-count(advice.trios) other trios across #advice.lists new trainer lists. Each trio played all six orders on one list. A random order means the average of those six scores.

#figure(table(
  columns: (1fr, auto, auto), inset: 4pt, align: (left, right, right),
  table.hline(), table.header([Lead rule], [Mean wins], [Over random]), table.hline(),
  [Random order], [#lead-round(advice.random)], [0],
  [Highest Speed], [#lead-round(advice.random + advice.fastest.gain)], [+#lead-round(advice.fastest.gain)],
  [Learned species score], [#lead-round(advice.random + advice.learned.gain)], [+#lead-round(advice.learned.gain)],
  table.hline(),
), caption: [Mean streaks over every test trio, including zero wins. The learned row also averages all #advice.fits fitted rules. Tied lead choices split the weight equally.])

Learned minus fastest was #lead-round(advice.primary.mean) wins per attempt. Across 100 attempts that is #calc.round(100 * advice.primary.mean,digits:1) extra wins, with a 95% interval from #calc.round(100 * advice.primary.interval.first(),digits:1) to #calc.round(100 * advice.primary.interval.last(),digits:1). The planned target was ten extra wins with the interval above zero. This result fell short. The interval resamples whole trainer lists and fitted rules, preserving the paired comparisons.

How often did following the advice hurt? Start in each of the six orders equally often and swap the recommended Pokémon into first place. The learned rule shortened #lead-percent(advice.learned.shorter,advice.learned.units)% of streaks, lengthened #lead-percent(advice.learned.longer,advice.learned.units)% and left #lead-percent(advice.learned.equal,advice.learned.units)% unchanged. One third of starts already had its chosen lead. Among actual swaps, #lead-percent(advice.learned.shorter,advice.learned.units - advice.learned.no_swap)% shortened the streak.

Return to the three leads in the first table. The fastest Pokémon helps from one starting order and hurts from another. A positive mean can contain both experiences. It cannot promise a better next attempt for this trio. Moving complete Pokémon also cannot isolate the value of an extra Speed point. These are exploratory results for the recorded builds and one computer player.

= What to take to a team builder

Use the chart to find a missing answer, then check that an actual Pokémon can learn the move and use it in the intended battle. Compare complete builds under the same opponents and player rules before treating a score increase as improvement.

A cover answers whether a weakness can be reached. It does not answer whether the attacker survives, moves first, can enter safely or has room for the necessary move. A defense sum answers an average under specified attacks. It does not identify the attacks a real opponent will choose. An equilibrium protects against the modeled opponent pool and payoff, not against omitted teams or different battle policies.

Before changing a team, write down the decision the score is supposed to help with. Adding an attack, replacing recovery and choosing a lead are different decisions. Name the defenders, legal sets, battle mechanics and player choices. Check whether health carries between matchups. Then look for one battle that would expose a wrong recommendation, as Ice Punch did for Dragonite.

*Exercise.* Keep the eighteen-hit baseline but add Fire attacks instead of Ground attacks. Both Steel/Fairy and Steel/Flying take double damage from Fire. Can this perturbation reverse their order? Their score difference stays $1/4$, so it cannot. A different typing could eventually beat both, which would require checking all other candidates. This separates a pairwise comparison from a global optimum.

*Open question.* Can a simulator-based best-response search find a team outside the 63-team pool that exploits its empirical equilibrium? The current finite tournament cannot answer that question. Enlarging the team pool changes the guarantee even if every archived battle and equilibrium calculation is correct.

= Sources and reproducibility

#set text(size: 10.6pt)
#set par(leading: .38em)

The repository's #link("https://github.com/arclabs561/games/tree/main/pokemon")[Pokémon study] retains the chart, scoring functions, data and tests. The minimum single-type cover is independently enumerated in the scoring tests. The defense proof reads the retained Ground sensitivity JSON at build time and asserts its key fractions. The team section reads the retained team JSON to check the battle count per pair and equilibrium support size.

The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/score-sensitivity.md")[score sensitivity note] fixes the candidates and lists all six reference choices. The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/team-study.md")[team study] specifies sets, policies, exact certificates and simulation limitations. The #link("https://github.com/arclabs561/games/blob/main/pokemon/results/usage-test.md")[usage comparison] gives the bootstrap design. These are archived analyses, not new experiments for this paper.

Schmitz's #link("https://quantimschmitzcom.wordpress.com/2021/07/30/the-objectively-best-pokemon-type-according-to-game-theory/")[2021 type-game article] motivates the duel model. The repository reproduces its single-type equilibrium. His #link("https://quantimschmitzcom.wordpress.com/2023/08/12/the-best-pokemon-type-combinations-according-to-game-theory/")[2023 typing extension] disagrees with the repository's dual-typing equilibrium despite matching the published damage examples. The cause remains open.

The team ranking and the six stretches to Silver use the final scores from #link("https://github.com/arclabs561/games/blob/main/pokemon/results/p80.json")[P80]. The individual stat charts combine the saved specimens with base stats from `results/width.json`.

The Tower replay uses studies P24 and P28, with 10,000 paired redraws and seed zero for the first interval. The file `results/silver-replays.json` records the two battles in each order. Replaying the archived inputs with `tower_story.py` checks the commands, winner and turn count. The estimates and scores were reconstructed during replay. Showdown checks whether the attacker has fainted in `sim/battle.ts`, in `runAction`. The player rule is in `emerald_player.js`. Our trainer scripts approximate Emerald. We did not measure the time to obtain the team.

The lead advice comparison reads `results/p87.json`. Its #link("https://github.com/arclabs561/games/blob/main/experiments/plans/P87.md")[P87 plan] was committed before comparing the rules on these trainer lists. Earlier live summaries had already counted unsigned score gaps from the same orders. Reproduce the estimates from the compact archive with #box[`python -m pokemon.p87`]. The experiment fits no rule on the test trios. It still gives each trio only one trainer list, which limits advice for any particular team.

The three-team loop uses the P46 selections and P48 crossplay. The file `results/team-equilibrium.json` contains the exact weights and the multiple-comparison check. Rebuild it with `python -m pokemon.team_equilibrium`.

The earlier six-member team search uses the double-oracle approach of McMahan, Gordon and Blum, “Planning in the presence of cost functions controlled by an adversary,” ICML 2003. #link("https://github.com/smogon/pokemon-showdown")[Pokémon Showdown] supplies the battle simulator. #link("https://github.com/PokeAPI/pokeapi")[PokeAPI] supplies recorded facts about typings, stats and moves. #link("https://www.smogon.com/stats/")[Smogon usage statistics] describe team inclusion rather than attacks received. The repository's data note distinguishes code licenses from the permissions for the underlying data.
