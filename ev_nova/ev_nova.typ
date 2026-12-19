#import "/tools/study.typ": study
#import "/tools/editions.typ": phone, fitw, visb, vis
#show: study.with(title: "A profitable jump is not a profitable circuit", game: "Escape Velocity Nova")

#assert(247 + 187 == 2 * 217)
#assert(337 + 247 + 225 == 809)
#assert(334 * (4 * 77 + 3 * 167) == 809 * 2 * 167)
#assert(809 * (6 * 304 + 2 * 943) == 742 * (4 * 304 + 3 * 943))

In Escape Velocity Nova, a ship can earn its next upgrade by carrying freight between planets. Buy Equipment at Port Kane for 440 credits per ton, sell it at Altia for 687, then bring Medical Supplies back from 750 to 937. Two jumps earn 434 credits per ton. A full ten-ton hold earns 4,340 credits per circuit before other expenses.

One jump elsewhere earns more. Medical Supplies bought at Joccika for 600 sell at Vella for 937, a gain of 337 per ton. But the best return cargo earns only 87. The round trip averages 212 per jump, below Port Kane and Altia's 217. A route recommendation needs the trip home.

This paper asks which repeatable circuit earns most under fixed prices, how charging for landings changes the answer, and exactly what an optimality proof says when the pilot has missions, a limited wallet, and a fleet to pay. The numerical results concern the initial visible galaxy in EV Nova 1.1.1. They are resource-data calculations, not timed flights or advice for every stage of a playthrough.

= The unit of success

A system is a location on the hyperspace map. A stop is a planet or station where the ship lands. Different stops can share a system. Earth and Europa both lie in Sol. Trading between them requires a landing but no hyperspace jump.

Let $x$ be a positive charge for a landing, measured in jump-equivalent units. A circuit with profit $G$ credits per ton, $J$ jumps, and $S$ trading landings has rate
$ R(x) = G / (J + S x). $
One landing is charged at each destination, including the return to the starting stop. Buying the first cargo and initially traveling to the circuit are setup costs outside this repeated-circuit calculation. A finite expedition must include them.

The assumptions are fixed buy and sell prices, identical prices for buying and selling at each stop, ample cash, a full hold, and no wages or cargo losses. Every leg uses a shortest path in the visible jump graph. A commodity must be traded at both endpoints. The best available cargo maximizes its sale price minus its purchase price, with an empty hold allowed if every difference is negative.

*Why one commodity suffices here.* Suppose that the hold contains $H$ tons and commodity $i$ earns $d_i$ per ton. For quantities $q_i >= 0$ with total at most $H$, profit is $sum_i q_i d_i$. If $d$ is the largest positive difference, each term is at most $q_i d$, so total profit is at most $H d$. Filling with a maximizing commodity attains the bound. This argument uses the ample-cash assumption. It does not apply merely because a ship has empty space.

At zero landing charge, a profitable circuit between two stops in one system has positive gain and zero cost. There is no finite rate bound. The separate “jumps only” result therefore permits only one landing per system visit. Returning to another stop in the same system then requires leaving and coming back. This model is not the limit as $x$ approaches zero.

= Four circuits and a misleading crossover

Four circuits expose the decisions. The local circuit visits Ver’ar Shan and Ver’ar Sho. The triangle visits Earth, Port Kane, and Europa. New Ireland is the two-stop circuit from Earth to New Ireland and back.

#table(columns: (1fr, auto, auto, auto), stroke: none, inset: 5pt,
 table.hline(), table.header([Circuit], [$G$], [$J$], [$S$]), table.hline(),
 [Port Kane–Altia], [434], [2], [2],
 [Ver’ar local], [334], [0], [2],
 [Earth triangle], [809], [4], [3],
 [New Ireland], [742], [6], [2], table.hline())

Compare only the first two. Their rates coincide when
$ 434 (2 x) = 334 (2 + 2 x), $
which gives $x = 167/50 = 3.34$. Both pay exactly 50 credits per ton per unit of cost. Yet New Ireland pays $742/12.68 approx 58.52$. The pairwise crossover is correct and strategically irrelevant. Neither contender wins there.

The triangle provides another instructive comparison. Carry Medical Supplies from Earth to Port Kane for 337 per ton over two jumps. Carry Equipment back to Europa for 247 over two jumps. Return to Earth with Luxury Goods for 225 and no jumps. Total profit is 809 over four jumps and three landings.

New Ireland earns less and requires more jumps. It nevertheless becomes preferable when avoiding a landing matters enough. At $x=3$, the triangle pays $809/13 approx 62.23$, while New Ireland pays $742/12 approx 61.83$. At $x=4$, the triangle pays $809/16 = 50.5625$, while New Ireland pays $742/14 = 53$.

These are gross rates. The charge $x$ is a declared preference or calibrated travel-cost approximation. It is not a measured constant of the game. If different ships or systems have different travel times, a single $x$ may be inadequate.

= What rules out every longer circuit?

A directed graph gives one vertex to each trading stop and one edge to each legal trade leg. Write $g(a,b)$ for its gain per ton and $c(a,b)>0$ for its travel cost. For positive $x$, the cost is shortest-path jumps plus $x$. For jumps only, the one-landing-per-visit restriction makes every allowed leg cost positive.

A circuit can revisit stops. That appears to leave infinitely many competitors. The following reduction makes the search finite.

*Lemma 1. Some best circuit is simple.* A simple circuit repeats no stop except its starting stop at the end. Whenever a closed walk repeats another stop, split it there into two shorter closed walks. Repeat until all pieces are simple. If piece $i$ has gain $G_i$ and positive cost $C_i$, the original rate is
$ (sum_i G_i)/(sum_i C_i)
 = sum_i (C_i/(sum_j C_j)) (G_i/C_i). $
The coefficients are nonnegative and sum to one. Thus the original rate is at most the largest piece's rate. There are finitely many simple circuits in a finite graph, so one attains the maximum. This proves existence without making enumeration economical.

The practical alternative is a certificate. Assign each stop an accounting allowance $A(a)$, which may be negative. The allowance is not money in the pilot's account.

*Theorem 2. A certificate proves global optimality.* Suppose that a proposed rate $r$ and allowances satisfy, for every allowed edge,
$ g(a,b) <= r c(a,b) + A(b) - A(a). $
Suppose also that an exhibited circuit has rate $r$. Then no circuit has greater rate.

*Proof.* Add the inequalities around a circuit. Every allowance occurs once positively on arrival and once negatively on departure. The allowance terms cancel, leaving total gain at most $r$ times total cost. Division by the positive total cost bounds the circuit's rate by $r$. The exhibited circuit reaches this bound, proving optimality. The argument covers repeated stops and arbitrary mixtures of circuits. ∎

A high-paying individual jump can exceed $r$ because it also changes the allowance. For the 217 certificate, Port Kane has allowance zero and Altia has allowance 30. The outward inequality is $247 <= 217+30$, with equality. The return inequality is $187 <= 217-30$, also with equality. Joccika has allowance zero and Vella has allowance 120. Its outward gain 337 exactly uses $217+120$. The return gain 87 falls below $217-120=97$. That ten-credit slack explains the ten-credit disadvantage per circuit.

The retained export test supplies the complete allowance assignment. Tekel and Vella receive 120, Feret receives 38, and New Babylon and New England receive 8. Alala Prime, Altia, Aurora, Dani, Kel’ar Iy, Moash, Palein, Tre’a Ca, Tre’ar Teschesch, and Ver’ar Sho receive 30. Every other stop receives zero. System qualifiers resolving names are retained in the test.

The finite premise is that all 19,740 directed legs among the 141 exchange stops satisfy the inequality with these allowances in the jumps-only model. The test checks every leg. Combined with the hand proof above and Port Kane–Altia's equality, this establishes 217 as a global bound, conditional on the decoded resource data and price rule. Forticus–Dani and Forticus–Palein also attain it. Searching only round trips would have found witnesses, but would not have proved the bound.

= Certifying a range of landing costs

The retained study computes the exact envelope on $1/10 <= x <= 10$. Within that interval the optimal rate is $167/x$ for the local circuit up to $x=167/77$. It is $809/(4+3x)$ for the triangle from there to $x=943/304$. From that boundary through $x=10$, it is $742/(6+2x)$ for New Ireland. The argument below extends the local winner to every $0<x<1/10$. No claim beyond $x=10$ follows from the retained sweep alone.
Neighboring formulas agree at their shared endpoints. The first boundary is about 2.169 and the second about 3.102. Ver’ar local wins first, then the Earth triangle, then New Ireland. These results compare every circuit, within the stated range of charges. Merely equating the three displayed rates would establish only their relative order.

There is an exact way to certify intervals instead of testing a dense grid. For circuits $C$ and $D$, let their gain, jumps, and landings be $G_C,J_C,S_C$ and $G_D,J_D,S_D$. Positive denominators make $C$ at least as profitable as $D$ precisely when
$ G_C (J_D+S_D x) - G_D (J_C+S_C x) >= 0. $
The left side is linear in $x$. If it is nonnegative at both ends of an interval, it is nonnegative throughout. Consequently, a circuit globally optimal at both endpoints is optimal at every intermediate charge. This argument applies separately to every competitor.

The repository's exact sweep starts with globally certified winners at interval endpoints. If they differ, it computes their crossover and solves the full graph at that charge. If a third circuit wins there, the sweep splits around that new contender. If neither is beaten, each endpoint winner remains optimal up to their common crossover by the linear argument. This is the step that our misleading 3.34 crossover omitted.

*Proposition 3. The local winner extends down to every positive charge below the sweep.* Let $a=1/10$. The recorded endpoint result says that every circuit with gain $G$, jumps $J>=0$, and landings $S>0$ satisfies $G/(J+S a)<=167/a$. For any $0<x<=a$, this gives
$ G <= 167 (J/a+S) <= 167 (J/x+S). $
Divide by $J+S x$ to obtain $G/(J+S x)<=167/x$. The local circuit attains equality. Thus its optimality at the lower endpoint proves its optimality all the way toward zero, without checking another galaxy instance. The conclusion relies on nonnegative jump counts and the winning circuit's zero jump count. ∎

*What would certify the upper tail?* New Ireland has gain per landing $742/2=371$. Suppose that a separate certificate proved $G<=371 S$ for every circuit. For any competitor, New Ireland's rate is at least as large exactly when
$ 742 J-6 G+(742 S-2 G)x >= 0. $
The retained endpoint result makes this expression nonnegative at $x=10$. The proposed gain-per-landing bound makes its slope nonnegative. It would then stay nonnegative for every $x>=10$, completing the upper-tail proof.

That extra premise has not been verified here. It could be checked on the same trade graph by assigning unit cost to every trading leg and certifying a maximum cycle mean of 371. In allowance form, check $g(a,b)<=371+A(b)-A(a)$ for every leg and exhibit New Ireland's equality. A further crossover above ten is not excluded by a finite sweep. The paper therefore establishes the displayed winners for $0<x<=10$ and leaves the upper tail conditional on this explicit additional check.

At the second boundary, mixing the two Earth circuits preserves the optimum. Suppose that their common rate is $r$ and costs are $C_1,C_2$. Flying the first $m$ times and the second $n$ times gives gain $r(m C_1+n C_2)$ at cost $m C_1+n C_2$. Any nonempty mixture therefore has rate $r$. Because both return to Earth, there is no connecting trip to charge. Arbitrary mixtures of cycles in different systems may need such a trip.

= A mission changes the feasible graph

*Wild Geese story spoilers.* On the branch where Michaleen dies, “Free Eiric” sends the player to board a prison ship in NGC-1894. Completing that ship objective sets control bit 850. The data then replace the visible Tuatha system record. New Ireland remains a location but loses its commodity exchange.

The reconstruction follows mission records 634 through 639. It starts with the relevant earlier mission flags, chooses the death branch, and compares the visible resources immediately before and after boarding. Only Tuatha changes in this comparison. Other story flags are clear, and the comparison precedes New Ireland's recovery. It has not been replayed in a saved game.

At $x=4$, the optimal rate before the objective is 53, witnessed by Earth–New Ireland. Afterward it is $809/16$, witnessed by the Earth triangle. Both graphs receive fresh certificates in the export-dependent test. The decrease is $39/16 = 2.4375$ credits per ton per cost unit, about 4.6% of the former rate.

The old certificate's logic remains valid for its old graph. The profitable witness is no longer a legal trading circuit in the new graph. Deleting options cannot increase the optimum if all other gains and costs stay fixed, but it does not tell us which surviving circuit is best. That requires another witness and bound. A story change that also creates routes or alters prices needs a broader comparison.

= A hold is not a wallet

A new pilot's ten-ton Shuttle and 25,000 credits can fill the modeled hold. A larger ship can make the capital constraint binding. The study's 125-ton Terrapin example at $x=1$ earns a capped rate of 10,004.5 credits per cost unit with 25,000 credits available for purchases on every leg, compared with 20,875 at a 100,000-credit cap. These calculations restrict loads to one commodity and reset the spending cap on each leg. They do not solve mixed loading or reinvestment.

Here is a deliberately constructed market showing why that distinction matters. A ship holds two tons and has ten credits. At the departure stop, commodity A costs six per ton and B costs four. They sell at the destination for thirteen and eight. One A earns seven, while two B earn eight. But one A and one B cost ten and earn eleven. The best single-commodity choice misses the best legal load.

In general, integer-ton mixed loading chooses nonnegative integers $q_i$ to maximize
$ sum_i q_i (s_i-p_i) $
subject to $sum_i q_i <= H$ and $sum_i p_i q_i <= B$. Here $p_i$ and $s_i$ are the purchase and sale prices, $H$ is capacity, and $B$ is cash. This is a bounded resource allocation problem. Fractional-ton cargo would give a different optimization problem.

Now let the pilot reinvest. The mixed load turns ten credits into twenty-one. After an empty return with no other expenses, two A become affordable and earn fourteen next time. The same edge has different attainable gains on different visits. Fixed edge gains and a single allowance per stop no longer encode the problem.

A finite-horizon formulation can retain the richest achievable wallet for each stop and remaining travel budget, provided all other state is identical and greater wealth never removes an option. The richer arrival can copy any poorer arrival's purchases, which proves this dominance rule. Fuel, cargo already aboard, mission flags, or fleet composition must be included in the state when they change the available actions. “Richest at the same stop” alone is insufficient.

= What pilots actually pay for

A #link("https://mackys.livejournal.com/768899.html")[2009 trading diary by mackys] describes renting six used heavy shuttles and retaining a cash reserve for escorts. The account's last 2,000 credits matter because spending the reserve on cargo can leave wages unpaid before the return. #link("https://lparchive.org/Escape-Velocity-Nova/Update%2026/")[Decoy Badger's playthrough] tries the Earth routes and returns to Earth–Europa trading, where avoiding hyperspace time reduces fleet expenses. These are situated player accounts, not controlled measurements of route rates.

Let a fleet carry $H$ tons and pay total wages $W_C$ on circuit $C$. Its net profit is $H G_C-W_C$. At the same modeled travel costs, the triangle beats New Ireland exactly when
$ (809 H-W_T)/(4+3x)
 >= (742 H-W_N)/(6+2x). $
The wage totals can differ because the circuits take different numbers of game days. At $x=4$, simplifying this inequality gives
$ 16 W_N - 14 W_T >= 546 H. $
Without wages, New Ireland wins. Sufficiently greater wages on its longer flight reverse the comparison. The formula is a conditional threshold, not an estimate of actual fleet wages.

The wiki's #link("https://evnova.miraheze.org/wiki/Nova:Hyperspace#Jump_Time")[jump-time table] says that the heaviest ship determines fleet days per jump. Hiring cargo capacity can therefore alter both earnings and duration. Profit per game day, profit per minute at the keyboard, and money available before a deadline are different objectives. An escort calculation needs purchase or hiring costs, wages, travel days, and reserve requirements. The optimum above answers none of those missing measurements by itself.

Fuel adds another state constraint. In the study's fuel model a trade landing can refuel in a system with a fuel seller. A stop solely for fuel adds a landing. The local optimum at $x=1$ needs no jump fuel, but that observation does not establish the feasibility of every longer route for every ship. Rank discounts, attacks, special commodities, hypergates, and later story states also lie outside the basic certificate.

= Evidence and reproducibility

The #link("https://github.com/arclabs561/games/tree/main/ev_nova")[repository study] reads a ConText export of version 1.1.1. The initial state exposes 398 of 545 system records. It includes 141 exchange stops, of which 128 trade at least one of the six standard commodities and thirteen trade none. The copyrighted game data are not distributed with this paper. The README identifies the pinned #link("https://github.com/vasi/evnova-utils/blob/134baed0706c360c9100a1efa622b331fd233538/Context/NovaConText.txt")[export published by vasi/evnova-utils] and its copyright qualification.

The base commodity prices come from the resource records. The conversion from price levels to numbers uses the wiki's #link("https://evnova.miraheze.org/wiki/Commodities")[commodity table], with low prices at 80% and high prices at 125% of base, rounded down. Ambrosia's Nova Bible resource documentation supplies field meanings but does not state that price rule. Thus a valid certificate also depends on an empirically appropriate price decoder. Rank-dependent exceptions remain a reason to check actual prices in play.

The study compares 33 published standard-commodity routes without hypergates. Published routes include an optimum at every tested charge, although Forticus–Palein is an unlisted tie. Two price-level discrepancies occur on Tekel Kymon/Eguit, and Aria–Dani Fort takes four jumps in the decoded initial graph rather than the guide's five. These discrepancies do not establish errors for all later galaxy states.

The route solver implements Howard's policy iteration, credited to Cochet-Terrasson, Cohen, Gaubert, McGettrick, and Quadrat's 1998 work on max-plus spectral elements. It searches in floating point and settles the result in exact fractions, then checks every certificate inequality. Karp's 1978 cycle-mean algorithm supplies a second formulation using unit-cost transitions. The retained tests compare Howard, brute-force simple-cycle enumeration, and Karp on 400 generated galaxies at four landing costs. Such tests validate implementations on those cases. The original-export certificate supplies the finite premise for the actual galaxy result.

To reproduce the resource-backed claims, supply a lawful local ConText export to the study command in the README, and set the environment variable `EV_NOVA_CONTEXT` when running the game test module. Without that file, export-dependent tests skip. The source files named “routes,” “evnova,” and “guides” respectively contain the graph optimization, resource reader, and published-route transcription. This paper also asserts its central circuit sums and crossover equalities during typesetting, so an arithmetic edit cannot silently break them.

= Questions worth taking back to the cockpit

*Exercise.* At $x=4$, suppose that a ten-ton fleet pays 100 credits in wages on the triangle. What wage bill on New Ireland makes the two net rates equal? Substitution gives $16 W_N-1400=5460$, so $W_N=428.75$ credits. The result illustrates what must be measured before applying the threshold.

*Exercise.* Add a one-time cost of reaching the local circuit from the pilot's current location. Does its long-run superiority imply that it earns most before the next mission deadline? Construct a two-circuit example where one has a greater recurring rate but a setup cost too large to recover in the available time. This does not contradict Theorem 2, which compares completed recurring circuits on its specified graph.

The next empirical question is narrow enough to test. On a fixed save and fleet, record both cargo prices and elapsed game days for one triangle and one New Ireland circuit. Record wages and cash before each purchase, not merely the final balance. That observation would decide whether the fixed-price, ample-cash model captures this pilot's choice, and which additional state belongs in the next calculation.
