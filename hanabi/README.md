# Hanabi

In the hanab.live sample, 287 two-player games ended on 23. How many of those deals could have scored 25? A search with both hands and the deck visible found a path to 25 on 282 of those 287 games. In 68 cases [people made 25 on the same cards](results/matched.md) in another game.

[Paper](https://github.com/arclabs561/games/releases/latest/download/hanabi.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/hanabi-phone.pdf)

At the table, your partner can see your cards and you can see theirs. Neither of you sees the next draw. In [one endgame](results/forced-choice.md), a discard leaves you guessing which of five cards to play. A clue instead changes who draws last. Both players can then finish perfectly on every one of the 120 deals.

![The start of a two-player game: two hands of five cards, five empty piles, eight hint tokens, three lives, and the 40 cards of the deck in draw order.](figures/deal.svg)

*Two-player deal 161 of plan H1, before the first turn, drawn by `figures.py`. Each player sees the other hand but not their own, and no one sees the deck. Even with every card in view this deal reaches at most 24 (exact): it is one of the 276 lost two-player deals.*

## Could I have known what I threw away?

Your partner hints about twos. Only your newest card is marked. Your oldest
card could be a spare yellow 1 or the only green 5. The hint, your partner's
hand and every other part of your view are identical in these two deals:

| Oldest card, hidden from you | Ceiling before discarding | Ceiling after discarding |
|---|---:|---:|
| Green 5 | 25 | 24 |
| Yellow 1 | 25 | 25 |

Start with two-player seed 1 and swap deck positions 5 and 10 (counting from
zero): your oldest card and the next draw. Both decks have the standard card
counts. Give the rank-2 hint, then discard your oldest card. The rules engine
accepts both actions. The solver replays a path to each reachable ceiling;
losing the only green 5 also proves by hand why 25 becomes impossible.
[The result](results/hidden-fork.json) is reproduced by:

```sh
uv run python -m hanabi.hidden_fork
```

Both histories give the player the same hints, visible cards and deductions.
An agreed way of playing could distinguish them. In [H-Group's save
conventions](https://hanabi.github.io/level-1#save-clues), a partner would
normally save a critical card before letting it be discarded. Leaving the
oldest card untouched can therefore carry information. We have checked that
both histories obey the rules. We have not shown that a team following those
conventions would produce both. The example measures no frequency of human
mistakes.

There is a safe alternative in both deals. Give your partner a red hint and
a perfect continuation still exists in each. Those continuations may differ.
Uncertainty about the discard alone does not force a loss on this turn.

## Can every choice risk a point?

One turn remains. Four piles are complete and blue needs its five. You hold
five cards facing away from you. Card counting tells you exactly which five
cards remain, but every ordering fits your entire observation history.
Here are two of the 120 possibilities.

| Deal | Card 1 | Card 2 | Card 3 | Card 4 | Card 5 | Only move reaching 25 |
|---|---|---|---|---|---|---|
| A | Green 2 | Yellow 1 | Red 1 | White 1 | Blue 5 | Play card 5 |
| B | Green 2 | Yellow 1 | Red 1 | Blue 5 | White 1 | Play card 4 |

The other cards are all used up on their piles. Playing one loses a life
and leaves the score at 24. A hint spends your last turn. All eight hint
tokens are available, so discarding is illegal. The partner who can see
your cards has no turn left to help.

All 120 orderings fit the [same 59 moves](results/forced-choice.json).
At each of your thirty turns, the cards you saw and the hints you heard
were identical. Remembering the whole game still leaves all five slots in play.

Whatever rule you use, one of the five slots has at most a one-in-five
chance of being chosen. The blue five could be in that slot. Choosing
uniformly among all five slots guarantees one chance in five in every
deal, and no rule can guarantee more.

This example says nothing about how often people face such a guess.

**Two turns earlier, the team can still save every deal.** With one card
left to draw, the score is 23. Blue and white both need their fives. Give
your partner a five clue instead of discarding. Their white five is now
marked, and the draw pile stays untouched. If they see the blue five in
your hand, they clue it back. If they don't, they play their white five
and draw the last card, which must be the blue five. You can then clue it.
In either case, both fives get played in time. The checker finishes all
120 orders using only each player's view.

This is why experienced teams sometimes spend a clue to delay a draw.
[H-Group's endgame guide](https://hanabi.github.io/level-8#burning-end-game-stalling)
describes deliberately repeating information to preserve turns. Here the
five clue identifies a useful card as well. Wait until after the last
draw and there are two points to score in two turns. Spending either turn
on a clue then makes 25 impossible.

Read the [proof and reproduction details](results/forced-choice.md).
The command below replays and checks the witness.

```sh
uv run python -m hanabi.forced_choice
```

## What can you deduce without a hint?

In Hanabi you see your partner's cards and hold your own facing away.
On turn 54 of two-player game 7811, the yellow pile is up to four, red to
one and blue to three. Here is what past hints and visible cards tell you
about three of your cards, counting from the oldest. **Can you play one
safely without another hint?**

| Card | Possible fives |
|---|---|
| First | Red or blue |
| Second | Red or blue |
| Fourth | Red, blue or yellow |

There is just one five of each color. The hints leave open which of the
first two is red. Yet between them they take both red and blue. **The fourth
is yellow.** It goes on the four. The player did play it, with ten cards
still in the deck.

In [Boggle](../boggle/README.md#can-cup-and-cake-share-their-dice), four letters of CUPCAKE compete
for three dice. Hall's marriage theorem rules out the word. Here two slots
have *exactly* two cards between them. Putting either card in the fourth
slot would leave the first two competing for one. You can know what to
play by proving that a different part of your hand would be impossible.

How often does the extra work buy a play? Before each recorded move, first
use the hints and visible cards, striking out copies as you identify
individual cards. Repeat until this tells you nothing more. Then count
groups of slots together. A slot is safe if **every** remaining possibility
can be played now.

| Players | Turns | Possibilities narrowed | New safe play | Played one |
|---|---:|---:|---:|---:|
| Two | 121,597 | 3,227 | 44 | 17 |
| Three | 70,650 | 2,047 | 34 | 18 |
| Both | 192,247 | 5,274 | 78 | 35 |

Of those 78 turns, 59 unlock the first safe play in the hand: 34 in
two-player games and 25 in three-player games. On the other 19 turns,
you already had a safe alternative. These are turn counts, not separate
games: the 78 turns occur in 63 games, and the 59 in 46 games.

On 5,196 of the 5,274 turns where you learn something, you gain no new
safe play. That does not make the deduction useless: ruling out a card
could change what you discard or which hint you give. This survey tests
only immediate safe plays along the recorded games. These counts ignore conventions. The records tell us which
card was played. They cannot tell us why, or whether a different move
would have scored more.

To reproduce [the counts and the hand](results/deductions.json), use
the [four AH2AC2 files](results/matched.md#reproduce) and run
`uv run python -m hanabi.deductions data/ah2ac2`. This replay of human
games is separate from the H2 model experiment.

## Can a clue do two jobs?

Your partner holds a red one, yellow one, green three, white four and blue
four. No piles have started. Your convention calls for a rank clue. Name
fours as the usual rule does, or name ones? Both send the same coded message.
Only one of them identifies two cards your partner can play right away.

Choosing the value for its literal effect gained 1.05 points per two-player
deck and 0.61 with three players. It also hurt on 399 of 1,328 two-player
decks. The [replay](results/matched.md) shows why counting every recorded
game gives a different answer from counting each deck once. It corrects
an error in how our smaller tables decoded clues.

## Rules as modeled

`rules.py` follows the official rule sheet and the Hanabi Learning Environment (Bard et al., 2020):

- Five colors; each has three 1s, two 2s, two 3s, two 4s and one 5. Hands hold five cards with two or three players and four with four or five.
- The team starts with 8 hint tokens and 3 lives. A hint names a color or a rank to another player and must touch at least one of their cards. It costs a token.
- A discard returns a token and is not allowed while all 8 tokens are on the table. A played 5 also returns a token.
- A card that does not fit its pile costs a life. Losing the third life ends the game with score 0.
- The game also ends at 25, or one round after the last card is drawn, so that every player, including the one who drew it, has one more turn.

`Rules` has switches for other readings: discards with all tokens on the table (as HanSim allows), keeping the board when the last life is lost, and smaller decks with fewer colors or ranks. A deal is reproducible: `seeded_deck(rules, seed)` shuffles with `random.Random(seed)`. HanSim's reading of discards changes the information strategy's score by nothing measurable ([information.md](results/information.md)).

## Results

Intervals are 95% intervals. The last column links the note in [`results/`](results/README.md) with the detail.

| Result | How it is known | Detail |
|---|---|---|
| The information strategy scores 24.680 ± 0.004 with five players, 76.31% ± 0.26% perfect; the paper gives 24.68 and 76% | Simulated, 100,000 games on HanSim's decks; game by game equal to HanSim on its first 10,000 | [information](results/information.md) |
| With three and four players (a generalization made here) it scores 21.998 ± 0.032 and 24.564 ± 0.016 | Simulated, 10,000 seeded deals each | [information](results/information.md) |
| Winnable orderings of small decks, such as 5,934 of 75,600 for one color, one player and a hand of one card | Exact, every deal; matches van den Bergh's Appendix A to all four digits | [open-game](results/open-game.md) |
| Two-player deals that can reach 25: 0.9862 (0.9845 to 0.9877); 276 of 20,000 lost | Two solvers on seeded deals 0 to 19,999 (plan H1), with certificates added after the plan; Wilson interval | [h1](results/h1.md) |
| Three, four and five players: 0.9988 to 0.9992, 0.99965 to 0.99985 and 0.99935 to 0.99995; 23 deals still undecided | Same | [h1](results/h1.md) |
| On the sampled deals the mean score is at most 24.9838 ± 0.0021 with two players; 24.9990, 24.9998 and 24.9999 with three to five | Same | [h1](results/h1.md) |
| Human two-player games: the deal ruled out 0.013 (0.007 to 0.019) of 1.63 points below 25; 19 of 1,858 games had ceilings below 25, and none of 1,221 three-player games did | Exact search of each deal; bootstrap over games including repeats, 10,000 resamples, seed 0 | [humans](results/humans.md) |
| Choosing the value within a clue gains 1.05 (0.89 to 1.21) with two players and 0.61 (0.44 to 0.79) with three | Paired simulation on 1,328 and 480 distinct orders | [matched](results/matched.md) |
| gpt-oss-120b in self-play plays 18.63 (16.70 to 20.57) points below the ceiling; DeepSeek-V3.2 loses every game | Plan H2: 30 seeded deals, one game each; bootstrap over deals | [h2](results/h2.md) |
| Listing candidates for each slot separately changes gpt-oss-120b's gap by −0.79 (−3.71 to 2.25) | Plan H2, paired on 24 deals | [h2](results/h2.md) |
| A larger entropy bonus raises cross-play of independent PPO by 1.12 (0.83 to 1.41) points in a two-color game | Plan H4: 8 seeds an arm, 2,000 deals; bootstrap over deals and seeds | [h4](results/h4.md) |

## How the results are checked

- **The rules.** The rules engine has tests for each rule above. The information strategy matches HanSim, compiled from its repository, game by game on 10,000 decks, which checks the rules from outside.
- **Two solvers.** Solver A (`solver.py`) and Solver B (`dfs_solver.py`) share no code except the rules engine. On every deal of four small decks both agree with brute force, and each certificate is checked against it: no deal with a certificate is won. On the full game they agree on every one of the 79,396 deals both decide. Every win of either solver is replayed by the rules engine.
- **Published counts.** The one-player rows of the small decks match van den Bergh's Appendix A. Quuxplusone's [CheatBot](https://github.com/Quuxplusone/Hanabi), which sees its own cards but not the deck, wins fewer games than the winnable shares, as it must.
- **Human games.** Every one of the 3,079 games replays in `rules.py` with every action legal and ends on its recorded score; the mean scores, 23.37 and 23.25, match the challenge paper's Table 1. No game scores above its deal's ceiling.
- **Two engines for H4.** JaxMARL's two-color game and `rules.py` agree on legal moves, game length and score in 4,000 random games, and on the score of each of the 1,024,000 games of plan H4's evaluation.
- **The README.** A test checks that the picture is what `figures.py` draws. Another checks the opening counts against the certified scores and ceilings of recorded human games.

CI runs the tests; the runs on GitHub Actions and Hugging Face Jobs do not. Every check is listed in [checks.md](results/checks.md).

## Can the information strategy's numbers be reproduced?

Yes. A hint is read as a number from 0 to 7, and each player learns which of eight sets holds a targeted card of their own: the hat-guessing trick. `information.py` follows HanSim's code, quirks included, and plays the same decks: on the first 10,000 it scores exactly what HanSim scores, game by game. Detail: [information.md](results/information.md).

| Five players | Mean score | Perfect games | How it is known |
|---|---:|---:|---|
| Cox et al. (2015), Figure 8 | 24.68 | 76% | their simulation, 10⁶ games |
| HanSim, compiled from their repository | 24.668 | 75.44% | its first 10,000 games |
| This implementation, the same decks | 24.680 ± 0.004 | 76.31% ± 0.26% | 100,000 games |

## Which deals can reach 25?

With every card in view, a hint only passes the turn and costs a token. Van den Bergh (2015) calls this the open game and shows that a deal can be won in the real game only if it can be won in the open game. Search decides each deal here. A lost deal comes with a certificate based on too few turns, too few hand slots, or failure in an easier game that relaxes tokens or hand ownership. A won deal comes with a line of play that the rules engine replays to 25. Baffier et al. (2017) prove NP-completeness for a growing solitaire model with different drawing and ending rules. That theorem gives no running-time lower bound for our fixed deck. [A three-card example](results/open-game.md#what-does-the-hardness-theorem-tell-us) shows why the models can disagree. The same note explains the solvers, certificates and exact counts on small decks.

Plan H1 ([plan](../experiments/plans/H1.md)) fixed the full-game measurement before it was run: seeded deals 0 to 19,999 for each number of players, the official rules, and two solvers. The table includes the certificates and third search added after the plan, which settle every two-player deal; the plan's own table, the departures from it and the 23 undecided deals are in [h1.md](results/h1.md).

| Players | Lost | Undecided | Winnable share | 95% interval | Mean score at most |
|---:|---:|---:|---|---|---|
| 2 | 276 | 0 | 0.9862 | 0.9845 to 0.9877 | 24.9838 ± 0.0021 |
| 3 | 17 | 7 | 0.9988 to 0.9992 | 0.9982 to 0.9995 | 24.9990 ± 0.0005 |
| 4 | 3 | 4 | 0.99965 to 0.99985 | 0.9993 to 0.9999 | 24.9998 ± 0.0002 |
| 5 | 1 | 12 | 0.99935 to 0.99995 | 0.9989 to 1 | 24.9999 ± 0.0001 |

The mean bounds apply to these sampled deals. The ± values estimate sampling error from the sample standard deviation. With only one known loss at five players, use the winnable-share interval to judge how rare a loss might be on fresh deals. The bound is optimistic, since real players do not see the deck. For scale, this deck-only shortfall is 1.7% of the published 0.92-point gap for SAD with an auxiliary task (Hu and Foerster, 2020), and 4.1% of the 0.39-point gap for SAD with SPARTA search (Lerer et al., 2020). Those agents used different deals. The comparison does not separate avoidable mistakes from the cost of hidden information.

## Human games: the deal or the table?

Of the 1,858 two-player games from hanab.live that the AH2AC2 challenge released (Dizdarević et al., 2025), 19 were dealt a deck whose best possible score is below 25; of its 1,221 three-player games, none. Two-player teams averaged 1.63 points below 25. The deal ruled out 0.013 of those points (0.007 to 0.019). The other 1.62 (1.54 to 1.70) were lost to hidden information or to play, and these games cannot say how much to each. In two-player games, 30% of the traced points below the ceiling went on discards of a card whose other copies were gone. [Which plays cost points?](results/humans.md) · [What changes if each deck counts once?](results/matched.md#does-the-deal-explain-less-than-one-percent)

![Two grids of games, one per number of players, counted by the deal's best possible score (rows 22 to 25) and the team's score (columns 13 to 25). Nearly all games sit in the top row, ceiling 25, with the largest counts at 25, 24 and 23 points.](results/humans-ceiling.svg)

*Games counted by their deal's ceiling and their score. Few games lie below the top row: nearly all of the spread in scores is the team's distance from 25.*

`ceiling.py` prints a deck's ceiling with its certificates, or replays a hanab.live export:

```
$ uv run python -m hanabi.ceiling --players 5 --seed 18105
Best possible score: 24 (exact).
  time: the turns that draw the first 16 cards of the deck can play only cards dealt or drawn before the 16th draw (R1), and those allow 5 plays; then come 14 more draws and 5 final turns, so at most 5 + 14 + 5 = 24 cards are played.
  pooled game: even one player holding every hand at once, with no turn order and no hint tokens, cannot reach 25 with these draws.
```

## Language-model players

With three players in [H5](results/matched.md), only two replies hit the longer cap. The model still lost five of 30 games on strikes. Its average was 10.70 against 22.03 for the corrected information strategy on the same seeds.

Plan H2 ([plan](../experiments/plans/H2.md), with two dated amendments) seats the same hosted model in both chairs of a two-player game on seeded deals 0 to 29, all with ceiling 25. `llm.py` writes everything one player may know as text; with deduction on, the tested aid listed candidates for each slot separately. A card known to occupy another slot could still appear on the list. With deduction on, 24% of gpt-oss-120b's turns reached the 4,096-token cap before writing a move and fell back to a default move. DeepSeek-V3.2 wrote a legal move in 1,545 of its 1,546 replies and lost its lives to misplays. A later note, [h2-harness.md](results/h2-harness.md), finds that the cap limits gpt-oss-120b's numbers. The ten runs, pilot included, cost $3.60 by the providers' listed prices, against a cap of $4. Detail: [h2.md](results/h2.md).

| Two players | Deals | Gap to the ceiling | Mean score | Lost all lives |
|---|---:|---|---:|---:|
| gpt-oss-120b, deduction on | 30 | 18.63 (16.70 to 20.57) | 6.37 | 12 |
| gpt-oss-120b, deduction off | 24 | 18.46 (16.58 to 20.46) | 6.54 | 8 |
| DeepSeek-V3.2, deduction on | 30 | 25 | 0 | 30 |
| DeepSeek-V3.2, deduction off | 30 | 25 | 0 | 30 |

## Independent PPO in a two-color game

Plan H4 ([plan](../experiments/plans/H4.md), with two dated amendments) asks whether a larger entropy bonus makes policies trained apart play well together, as Forkel et al. (2025) report for the full game. H4 makes the same comparison on a game of two colors, top score 10, in JaxMARL, with 8 seeds an arm trained for 1.999 × 10⁸ steps each. Of the 2,000 test deals, 1,957 reach 10 with every card in view. The larger bonus raises cross-play, and also self-play, but self-play still beats cross-play at α = 0.05. The training curves had not flattened. The four GPU jobs cost $2.21 against a cap of $6.40. Detail, with behavior per seed: [h4.md](results/h4.md).

| Greedy play, 2,000 deals | α = 0.01 | α = 0.05 | α = 0.05 minus α = 0.01 |
|---|---:|---:|---:|
| Cross-play: seeds of one arm, paired with each other | 7.74 (7.52 to 7.96) | 8.86 (8.66 to 9.06) | **1.12 (0.83 to 1.41)** |
| Self-play: each seed with itself | 8.43 (8.22 to 8.62) | 9.20 (9.07 to 9.33) | 0.77 (0.53 to 1.01) |
| Self-play minus cross-play | 0.69 (0.48 to 0.95) | 0.34 (0.22 to 0.45) | |

Would you replace one partner with a policy from the stronger group? With
one policy from each group, the mean falls to **7.15**, below even the
low-bonus group's 7.74. These averages exclude matching training seeds and
give both seats equal weight. If partners are drawn uniformly from the
eligible seeds within either group, choosing the high-bonus group helps
only when about **26% or more** of partners also come from it. The
[calculation](results/h4.md#which-partners) uses the saved matrix. It shows
compatibility within a training setup and leaves compatibility with
unfamiliar training setups or people unresolved.

## Data

| Source | What it is | License | Committed here |
|---|---|---|---|
| [`ah2ac2/datasets`](https://huggingface.co/datasets/ah2ac2/datasets) on Hugging Face (Dizdarević et al., 2025) | 1,858 two-player and 1,221 three-player games from hanab.live: deck, actions, score | The dataset card's metadata reads `license: apache-2.0`; the card has no other text. The games were played on hanab.live, which publishes no terms for its game records (its code is under the GPL 3.0). | No. Only numbers derived from each game (`results/humans-games.jsonl`): no deck and no action list. |
| hanab.live `/export/<id>` pages | Two games used to test `ceiling.py`'s reader | No terms published | No |

Because the dataset's license comes from a metadata tag alone and the site states no terms, this folder keeps derived numbers only.

## Sources

- C. Cox, J. De Silva, P. DeOrsey, F. H. J. Kenter, T. Retter, J. Tobin, "How to Make the Perfect Fireworks Display: Two Strategies for Hanabi", *Mathematics Magazine* 88(5), 2015. Code: github.com/rjtobin/HanSim (GPL; not copied here).
- M. van den Bergh, "Hanabi, a co-operative game of fireworks", bachelor thesis, Leiden University, 2015.
- J.-F. Baffier, M.-K. Chiu, Y. Diez, M. Korman, V. Mitsou, A. van Renssen, M. Roeloffzen, Y. Uno, "Hanabi is NP-hard, even for cheaters who look at their cards", *Theoretical Computer Science* 675, 2017.
- B. Bouzy, "Playing Hanabi Near-Optimally", *Advances in Computer Games*, 2017. He relaxes the hint rule (a hint may touch no card) and reports 24.74 for his "hat information" player with five players and 81.30% perfect games, and 92% perfect games with a depth-one search.
- N. Bard et al., "The Hanabi Challenge: A New Frontier for AI Research", *Artificial Intelligence* 280, 2020 (arXiv:1902.00506).
- H. Hu, J. Foerster, "Simplified Action Decoder for Deep Multi-Agent Reinforcement Learning", ICLR 2020; A. Lerer, H. Hu, J. Foerster, N. Brown, "Improving Policies via Search in Cooperative Partially Observable Games", AAAI 2020; H. Hu et al., "Off-Belief Learning", ICML 2021.
- J. Forkel, C. Ruhdorfer, M. Beukman, A. Bulling, J. Foerster, "High entropy leads to symmetry-equivariant policies in Dec-POMDPs", arXiv:2511.22581 (v5, 2026-05-05): Table 1, and Appendix F for their settings.
- M. Ramesh et al., "Sparks of Cooperative Reasoning: LLMs as Strategic Hanabi Agents", arXiv:2601.18077; F. Liang et al., "LLM-Hanabi", arXiv:2510.04980; T. Dizdarević et al., "Ad-Hoc Human-AI Coordination Challenge", ICML 2025, arXiv:2506.21490, with its open dataset and documentation (docs.ah2ac2.com).
- hanab.live: the game format's description and the changelog of github.com/Hanabi-Live/hanabi-live, for the deal order and the starting player.
- W. D. Harvey, M. L. Ginsberg, "Limited Discrepancy Search", IJCAI 1995.
- A. Rutherford et al., "JaxMARL: Multi-Agent RL Environments and Algorithms in JAX", NeurIPS 2024 Datasets and Benchmarks; `jaxmarl` 0.2.0 (Apache 2.0), whose IPPO baseline builds on PureJaxRL (C. Lu et al., "Discovered Policy Optimisation", NeurIPS 2022).

## Open questions

- Can an H-group strategy improve on the [two clue rules](results/matched.md) on these same decks? How much of the difference holds with unfamiliar partners?
- Settle the 23 deals still undecided ([h1.md](results/h1.md) lists them). No certificate proves any of them lost, and 13 are won in the free-order game.
- How close to the open-game ceiling can one strategy get on average when it must play every deal with only the information at the table?
- Whether the gap between self-play and cross-play at α = 0.05 closes with more training, as in Forkel et al.

[open-questions.md](results/open-questions.md) has the full list, with tokens, endgames and the clusters of low-entropy seeds.

## Usage

Most of the code uses only the standard library; [usage.md](results/usage.md) has every command, with the dependency groups and times.

```bash
uv run python -m hanabi.information -n 2000               # five players, about 1 min
uv run python -m hanabi.upper_bound --exact --check 200   # small decks (about 5 min)
uv run python -m hanabi.upper_bound --sample 2 2000       # about 1 min; 4 or 5 players take 2
uv run python -m hanabi.ceiling --players 2 --seed 161    # one deck's ceiling, under a second
uv run python -m hanabi.figures                           # the picture of a deal
```

## Files

| File | Contents |
|---|---|
| `rules.py` | Cards, decks, the rules as small functions, seeded deals, HanSim's shuffle |
| `information.py`, `hansim_check.py` | The information strategy of Cox et al.; the game-by-game comparison with HanSim |
| `solver.py`, `dfs_solver.py`, `solver_cp.py` | Solver A, Solver B with the last-card and free-order certificates, and a constraint model for small decks |
| `upper_bound.py`, `h1.py` | Exact counts on small decks, sampled verdicts on the full game, plan H1's summary |
| `humans_data.py`, `humans.py`, `ceiling.py`, `matched.py` | The human games, their ceilings and the command line |
| `hidden_fork.py`, `forced_choice.py` | Two hidden discard consequences and a last turn with no shared winning move |
| `llm.py`, `hosted.py`, `h2.py` | Plan H2: text observations, hosted models with a cost meter, the games and the report |
| `jax_bridge.py`, `ippo.py`, `h4.py` | Plan H4: JaxMARL beside `rules.py`, recurrent IPPO, and the evaluation |
| `figures.py`, `figures/` | The picture of a deal; a test checks it is current |
| `results/` | Each experiment's results files, and notes with the detail behind each section ([index](results/README.md)) |
