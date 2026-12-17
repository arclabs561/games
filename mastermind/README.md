# Mastermind

How much does it cost to guarantee a win in five guesses? Play once against each of the 1,296 possible codes. The strategy with the best average takes 5,625 guesses in all. The best one that always finishes in five takes 5,626. One extra guess buys the guarantee across the whole set. Koyama and Lai found both totals in 1993. Here an exhaustive search reproduces them, and you can replay both [strategies](#what-is-the-best-strategy) against every code.

For one Fallout 3 terminal screen, allow four word guesses and no reset or bracket bonus. We drew 1,000 screens of 20 short words from the ENABLE dictionary. With each word equally likely to be the password, the best strategy cracks 92.5%. Guessing at random among words that still fit the clues cracks 67.8%. Both chances were computed exactly for each screen.

![A dark terminal panel lists 18 five-letter words in two columns. A log on the right shows the guesses PLANT, QUEEN and RIVER with likeness 0, 1 and 2, then WATER as the one candidate left and an exact match.](figures/terminal.svg)

*A terminal screen and the helper's guesses on it, the same session as the transcript below. Grayed words have been tried.*

`fallout3.py` plays the terminal for you. Give it the words on the screen, type the likeness that the terminal shows after each guess, and it names the next guess:

```
$ uv run python -m mastermind.fallout3 brain chair drink flame ghost heart knife light money night plant queen river sheep stone train water youth
18 candidates; guess PLANT (cracks 18 of 18 for certain)
Likeness? 0
7 candidates; guess QUEEN (cracks 7 of 7 for certain)
Likeness? 1
3 candidates; guess RIVER (cracks 3 of 3 for certain)
Likeness? 2
The password is WATER
```

On this screen it is sure to crack the password within four attempts, whichever word it is. A test replays this transcript.

## Rules as modeled

- **Mastermind.** A code is four pegs in six colors, 1,296 codes in all. The codemaker replies to each guess with the number of pegs right in color and place, and the number right in color only. A guess may be any code, including one already ruled out.
- **Ties.** The totals of the heuristic strategies depend on how ties are broken. Like Knuth, each strategy prefers a guess that could be the secret, then the lowest-numbered code, and guesses the first candidate when two or fewer remain.
- **Fallout 3 terminals.** A locked terminal shows a screen of words of one length, and one of them is the password. Each guess must be a word on the screen. The terminal replies with the likeness: how many letters are right and in the right place. Four wrong guesses lock the terminal ([Fallout wiki, Hacking](https://fallout.fandom.com/wiki/Hacking)). This is Mastermind with a short list of possible codes, so the strategies apply unchanged. A guess may be any word on the screen, including one already ruled out, since it can still split the remaining candidates.
- **Outside this model.** The [official Fallout 3 manual](https://images.fallout.wiki/b/b3/Fallout_3_Manual.pdf), under “Hacking,” says exiting and reentering resets both the password and the attempts. Bracket bonuses can remove a dud or restore attempts. The Computer Whiz perk allows another hack after lockout. The study counts success on one screen using word guesses alone. It gives no estimate of the time or eventual success rate when players use these other actions.

## Results

| Result | Value | How it is known |
|---|---|---|
| Least total over all 1,296 codes | 5,625 (average 4.340) | exact, by exhaustive search (`optimal.py`); agrees with Koyama and Lai (1993) |
| Least total with at most five guesses for every code | 5,626 (average 4.341) | same |
| Every code within four guesses | impossible | same search |
| Best of five published heuristics (most parts) | 5,668 (average 4.373) | exact, every code played; matches Kooi (2005), Table 7 |
| Fallout 3, 20-word Very Easy screens: best possible within four attempts | 92.5% ± 0.4 | simulated, 1,000 screens (seed 3), exact on each screen; normal 95% interval |
| Same, expected size | 88.1% ± 0.5 | same |
| Same, random consistent guessing | 67.8% ± 0.4 | same |
| From Average level up: minimax and expected size against the best possible | within 0.05 points | same |
| Three published Fallout 4 screens | expected size and "closest word" reproduce Math Goes Pop's table exactly | exact |

## How the results are checked

- **The search.** The tests compare `optimal.py` with the plain recursion (every guess, every set, no bounds or symmetry) on six smaller games, from 2 colors and 2 pegs to 3 colors and 3 pegs, with and without depth limits.
- **The trees.** The trees read back from the search are committed in `results/optimal.json`. A test plays each against every code with `score` alone and gets 5,625 and 5,626, the totals the search reports. That checks that 5,625 and 5,626 can be reached; that nothing lower can rests on the search, and on its agreement with Koyama and Lai.
- **The heuristics.** The tests check every total against Kooi's Table 7.
- **Fallout screens.** The tests compare the exhaustive search with a brute force without memoization or shortcuts. They do this on all 126 five-word screens drawn from nine words, at one to four attempts, and on 40 sampled screens. On the same 126 screens, the exact chance of random guessing matches an enumeration of every sequence of choices.
- **Published Fallout 4 screens.** On the three screens of [Math Goes Pop (2016)](https://www.mathgoespop.com/2016/04/fallout-4-math-part-2.html), expected size and common reproduce their table exactly:
  - expected size ("most expected eliminations") wins 100% on each screen, with 2.75, 2.58 and 2.58 guesses on average;
  - common ("closest word") wins 91.67%, 100% and 100%, with 2.92, 2.58 and 2.58 guesses on average. Their simulated random guessing, 1.2 million games per screen, won 92.79%, 96.21% and 97.93%. The exact values here are 92.78%, 96.19% and 97.96%.
- **Their random screens.** They also scored random twelve-word screens of 5, 6 and 7 letters, from a word list they do not name. On 1,000 ENABLE screens of each length, the results here are within about half a point of theirs:
  - expected size cracks 98.0%, 99.3% and 99.8%, where they report 97.50%, 98.94% and 99.57%;
  - common cracks 96.2%, 97.4% and 98.1%, where they report 96.04%, 97.42% and 98.18%;
  - random guessing cracks 86.4%, 90.7% and 93.7%, where they report 85.92%, 90.64% and 93.67%.
- **This README.** A test replays the transcript above, and another checks that the committed figures are what `figures.py` draws.

CI runs the tests. The ten-minute search and the four-minute study do not run in CI; the smaller cases do, and so does the replay of the committed optimal trees.

## How good are the published heuristics?

Each strategy below is played against every code, so the numbers are exact:

| Strategy | Total guesses | Average | Worst case |
|---|---:|---:|---:|
| most parts | 5,668 | 4.373 | 6 |
| expected size | 5,696 | 4.395 | 6 |
| entropy | 5,722 | 4.415 | 6 |
| minimax | 5,801 | 4.476 | 5 |
| first consistent | 7,471 | 5.765 | 9 |

The totals match Table 7 of B. Kooi, "Yet another Mastermind strategy", *ICGA Journal* 28(1), 2005. Among these five, most parts has the lowest average and minimax is the only one that never needs a sixth guess, so those two are the Pareto frontier of average and worst case within the table.

![Grouped bars of how many codes four strategies solve in 1 to 6 guesses. Most parts solves 635 codes in four guesses and needs six for 7; minimax solves 533 in four and none needs six. The best tree solves 663 in four and needs six for 2; the best tree within five guesses solves 660 in four and none needs six.](figures/guesses.svg)

*Two heuristics and the two optimal trees, over all 1,296 codes. Minimax gives up 102 codes solved in four guesses to avoid the 7 codes that need six. The tree that never needs a sixth guess gives up only 3 codes in four, for one guess more in all.*

## A deduction you can use at the table

Suppose `1111` gets no pegs. Color 1 is absent. Now `1222` gets two black pegs and no white pegs. There must be exactly two twos, both among the last three places. The first place cannot be a two, or it would earn a white peg.

```text
Position       1   2   3   4
Color 2        ×   ?   ?   ?    exactly two of these three places
Color 1        ×   ×   ×   ×
```

This is the opening deduction in Wayne Goddard's [grid strategy](https://people.cs.clemson.edu/~goddard/papers/computerMastermindGrid.pdf), under “Grids” and “Exploratories.” He chooses simple guesses whose replies are easy to record. Continuing his example gives:

| Guess | Black pegs | White pegs | Possible codes left |
|---|---:|---:|---:|
| 1111 | 0 | 0 | 625 |
| 1222 | 2 | 0 | 48 |
| 3233 | 2 | 0 | 12 |
| 4424 | 0 | 1 | 4 |
| 3555 | 0 | 1 | 1 |

The answer is 6232. Entering it takes a sixth guess. The [check](../tests/test_mastermind_hand_deduction.py) filters every code against these replies and verifies the two-twos deduction. It checks this example only. Goddard's full strategy trades guesses for easier bookkeeping. The optimal trees below count guesses without charging for the work between them.

## What is the best strategy?

The best totals are 5,625 guesses with any worst case and 5,626 with at most five guesses for every code. K. Koyama and T. W. Lai, "An optimal Mastermind strategy", *J. Recreational Mathematics* 25 (1993), found both by exhaustive search. The second uses fewer guesses on average than every row above. Its worst case ties minimax at five guesses and improves on the other rows. `optimal.py` repeats that search and gets the same two numbers:

| Best strategy | Total guesses | Average | Worst case | Codes solved in 1, 2, 3, 4, 5, 6 guesses |
|---|---:|---:|---:|---|
| any worst case | 5,625 | 4.340 | 6 | 1, 8, 83, 663, 539, 2 |
| at most five guesses | 5,626 | 4.341 | 5 | 1, 8, 83, 660, 544 |

These are exact. Both trees are committed in [`results/optimal.json`](results/optimal.json), written by `optimal.py --out` on a GitHub runner in 7 minutes (CPU time 185 s for the bound and 200 s for the two trees). CI reads them back and plays each against every code with `score` alone, so the totals and distributions above are checked on every run without the search. The search also shows that no strategy solves every code within four guesses. The totals are the optimal values; the distributions belong to the particular optimal trees the program reads back, and other optimal trees can spread the guesses differently. Both trees open with 1123 (a color twice, then two others), as Koyama and Lai's does.

The search tries every code as a guess, including codes ruled out by the replies so far. Permuting colors and permuting positions keep every reply, so it stores each set of candidates once under its least image, and tries one guess from each class that those maps fix. It skips a guess when a lower bound on its cost already reaches the best found, and it remembers each set's cost. It takes about ten minutes here.

**Larger games.** How the number of guesses grows with the number of pegs n and colors k is a different question, studied with asymptotic bounds. Each reply is one of at most (n + 1)<sup>2</sup> pairs, so any strategy needs at least about n log k / (2 log(n + 1)) guesses. V. Chvátal, "Mastermind", *Combinatorica* 3 (1983), showed that for k up to n<sup>1−ε</sup>, with ε > 0 fixed, random guesses determine the code within a constant factor of that bound, and that n colors need at most of order n log n guesses. B. Doerr, C. Doerr, R. Spöhel and H. Thomas, ["Playing Mastermind with many colors"](https://doi.org/10.1145/2987372), *J. ACM* 63 (2016), lowered that to order n log log n for k = n, using black pegs only. They also showed that any strategy fixed in advance needs order n log n. The known lower bound for k = n is of order n. These bounds hide constants and say nothing about four pegs and six colors; there only the exact search answers. (Chvátal's statements are given here as Doerr et al. summarize them; his paper was not read.)

## Why guess something already ruled out?

Follow the five-guess tree through guesses 1123, 1415 and 1256. Suppose each reply is one peg right in place and one right in color only. There are then six possible secrets. Try the impossible guess 1161 and compare its replies:

| Secret | Right in place | Right in color only |
|---|---:|---:|
| 1364 | 2 | 0 |
| 1634 | 1 | 1 |
| 1661 | 3 | 0 |
| 2453 | 0 | 0 |
| 3155 | 1 | 0 |
| 6116 | 1 | 2 |

Every reply is different. Guess four cannot win, but it identifies the secret, so guess five wins. There are 58 guesses with this property among all 1,296 codes. None of the six surviving candidates has it. A candidate guess can win immediately on one secret, but on another reply it leaves at least two secrets for the last turn. At this position, preserving the five-guess guarantee requires a guess already ruled out.

Score each candidate against the other five and look for repeated replies. [`curiosities.py`](curiosities.py) checks all 1,296 guesses, follows the stored tree to this position and writes [`results/curiosities.json`](results/curiosities.json). The tests replay that calculation.

## Who pays the extra guess?

The totals differ by one guess, but 27 secrets take different numbers of guesses in the two stored trees. The five-guess guarantee saves two guesses for one secret and one for twelve. It costs one extra guess for thirteen secrets and two for one. The other 1,269 secrets take the same number of guesses.

That comparison assumes every secret is equally likely. Secret 5343 takes six guesses in the best-average tree and four in the five-guess tree. Give that secret twice the probability of each other secret, keeping the two trees fixed. Their weighted totals become 5,631 and 5,630 over 1,297 units of probability. The tree with the guarantee now also has the better average. This does not solve the optimization problem for the changed probabilities. It shows why an average-optimal strategy must name its distribution of secrets.

## How well do these strategies solve one terminal screen?

On large screens of short words, the best play cracks 92.5% within four attempts; minimax and expected size fall 5.0 and 4.4 points short of it. From Average level up they come within 0.05 points.

What the sources say about the screens:

- Word length depends on the terminal's level: 4–5 letters for Very Easy, 6–8 for Easy, 9–10 for Average, 11–12 for Hard and 13–15 for Very Hard (Fallout wiki).
- The number of words depends on the player's Science skill. The [GECK wiki's formula](https://geckwiki.com/index.php?title=Hacking_Word_Count) gives 20 words when Science equals the lock's level (0, 25, 50 or 75 from Very Easy to Hard) and 5 at Science 100. The Fallout wiki lists 15 as the Science needed for Very Easy, where the formula gives 17.75. At Very Hard it gives 12.5 words whatever the Science. The wiki does not say how 12.5 is rounded.
- None of the sources consulted say how the words are chosen, or whether duds are chosen to share letters with the password. The three Fallout 4 screens published by Math Goes Pop are somewhat more alike than random ENABLE screens of the same size. Their mean likeness is 0.49, 0.85 and 0.79, against 0.44, 0.54 and 0.64 for ENABLE, and 32%, 2.5% and 18% of 1,000 ENABLE screens are as alike. Three screens from a later game settle nothing.

Word lists from the game are not available. The study therefore draws each screen from the ENABLE list in `boggle/enable1.txt`, with a seeded generator, at a length chosen uniformly from the level's lengths. The password is uniform over the screen. On each screen, every strategy is played against every password, so each screen's numbers are exact. Across screens they are simulated: 1,000 screens per row, seed 3, with a normal 95% interval. "Best possible" is the most passwords that any strategy can crack within four attempts, found by exhaustive search on each screen. "Random" guesses a candidate uniformly at random; its chance is computed exactly, not simulated. "Common" is the hand rule of guessing the candidate with the most letters in place, summed over the other candidates (the "closest word" of Math Goes Pop).

On Very Easy screens with five words, even a random guesser wins 99.3% of the time. Give it twenty words and its chance drops to 67.8%. Can a better strategy win back those games?

**Very Easy** · Percentage solved within four attempts

| Strategy | 5 words | 20 words |
| --- | ---: | ---: |
| Most parts | 99.7 ± 0.1 | 79.5 ± 0.6 |
| Expected size | 99.7 ± 0.1 | 88.1 ± 0.5 |
| Entropy | 99.7 ± 0.1 | 86.9 ± 0.5 |
| Minimax | 99.7 ± 0.1 | 87.6 ± 0.5 |
| Common | 99.6 ± 0.2 | 85.1 ± 0.5 |
| Random | 99.3 ± 0.1 | 67.8 ± 0.4 |
| Best possible | 99.7 ± 0.1 | 92.5 ± 0.4 |

<details>
<summary>Easy through Very Hard</summary>

Percentage solved within four attempts. Easy, Average and Hard have 20 words each. Very Hard has 13.

| Strategy | Easy | Average |
| --- | ---: | ---: |
| Most parts | 93.7 ± 0.4 | 98.5 ± 0.2 |
| Expected size | 98.1 ± 0.2 | 99.95 |
| Entropy | 97.7 ± 0.2 | 99.85 |
| Minimax | 98.4 ± 0.2 | 99.95 |
| Common | 93.5 ± 0.3 | 96.8 ± 0.2 |
| Random | 82.9 ± 0.3 | 91.2 ± 0.2 |
| Best possible | 99.78 ± 0.07 | 100 |

| Strategy | Hard | Very Hard |
| --- | ---: | ---: |
| Most parts | 99.64 | 100 |
| Expected size | 99.99 | 100 |
| Entropy | 99.98 | 100 |
| Minimax | 100.00 | 100 |
| Common | 97.9 ± 0.2 | 99.6 ± 0.1 |
| Random | 94.7 ± 0.1 | 99.13 |
| Best possible | 100 | 100 |

</details>

Intervals under 0.1 points are left out. "100" means every password on every sampled screen was cracked; "100.00" is a rounded figure. `--study` also prints the rows for 10 and 15 words, and for 12 words at Very Hard. Their figures fall between the ones shown.

- Short words make the game hard. On 20-word Very Easy screens, no strategy can always win on 72% of the screens. The hardest screen found was PUSH WHIT YUPS FRAG MEWL BOTS AMPS JAUK GONE KILN. Forty of its 45 pairs have likeness 0, and the best play cracks 7 of its 10 passwords. Even five words can defeat every strategy, as on 1.3% of five-word Very Easy screens. One way is for every pair to have the same likeness, so that each guess rules out only itself.
- From Average up, minimax and expected size come within 0.05 points of the best possible. They miss some password on at most 1.1% of the sampled screens, and the best possible misses none. On 20-word Very Easy screens they fall about five and four points short, respectively.
- Of the five heuristics above, most parts takes the fewest guesses on average in Mastermind. On a 20-word Very Easy screen it comes last among the four partition strategies. Expected size solves 8.6 percentage points more passwords. Even the best possible play solves only 92.5%.
- With no attempt limit, minimax and expected size never needed more than 7 guesses on any sampled screen. Most parts needed up to 9.

**The first guess matters less than the later ones.** Take a player who uses a rule for the first guess and then makes the best guess every time. On the screens with the most words at each level (5,000 screens), the minimax rule keeps 99.41% ± 0.05 of the best possible chance on average, and its first guess is an optimal one on 90.5% of screens. Expected size keeps 99.31% and common keeps 99.11%. A uniformly random first word keeps 96.91%.

## Does a more balanced first split help?

Minimax compares the largest reply groups. Break its ties by comparing the second largest, then the third, and so on. On 5,000 fresh ENABLE screens, this rule keeps 99.47% of the best possible chance, against 99.42% for minimax on those same screens. The paired improvement in success is 0.046 percentage points, with a normal 95% interval of 0.017 to 0.075 points. The gain comes mostly from Very Easy. Both players are allowed optimal play after their first guess.

The improvement is small and has exceptions. One screen offers these first guesses:

| Guess | Reply group sizes, largest first | Cracked from those groups | Total |
|---|---|---|---:|
| AGAS | 12, 7, 1 | 9 + 6 + 1 | 16 of 20 |
| WEEP | 12, 5, 2, 1 | 7 + 5 + 2 + 1 | 15 of 20 |

The new rule chooses WEEP, yet loses a password. Both largest groups have twelve words, but the remaining three guesses can crack nine in AGAS's group and only seven in WEEP's. The smaller groups gain one password, so the net loss is one. Group sizes omit how the surviving words compare with one another.

The [comparison and full screen](results/first-guess.md) give the seed, pilot choices and counts, including all 65 screens where the new rule loses. They also distinguish the fraction of the optimum retained from the actual chance of success. This answers the first-guess question for the sampled population. Generalizing to the game's screens still requires knowing how it selects the words.

## Does the word list change the answer?

The archived [M1 experiment](../experiments/plans/M1.md) compared 5,000 simulated 20-word Very Easy screens from ENABLE with 5,000 from its common-word subset. Common meant a wordfreq 3.1.1 English Zipf frequency of at least 3.0. Seeds were 31 and 32 respectively. The password was uniform over each screen; optimal play was scored against every password within four attempts.

| Word pool | Passwords cracked by optimal play | Normal 95% half-width |
|---|---:|---:|
| ENABLE | 92.85% | 0.18 points |
| Common words, Zipf ≥ 3.0 | 93.94% | 0.16 points |

The difference is 1.09 percentage points, with a 95% bootstrap interval of 0.85 to 1.33 points over screens. Common words made these simulated screens easier. The game’s own word pool remains unknown. At frequency cuts 2.5 and 3.5, the gains were 0.93 and 1.90 points, so the choice of cut also matters.

The evidence comes from commit `3e973068afe0a4853ec3cb5266e37985d7055aa6`, preserved on `github/runs/m1`. [`results/m1-primary-evidence.json`](results/m1-primary-evidence.json) keeps the four primary histograms, settings and source hashes. [`m1_check.py`](m1_check.py) recomputes their means and intervals without loading wordfreq or drawing new screens. It writes [`results/m1-primary.json`](results/m1-primary.json). The new bootstrap upper endpoint is 1.333 points versus the archived 1.331, agreeing at the precision above. A test also replays the archived ten-word screen FLAG PILL CHEF BORA SECS RUDD DRUG GREY ECHO HASH and confirms that optimal play cracks only six passwords.

There is a qualification to the planned analysis. The archive reports that 17 of 126 ENABLE replication cells fell outside nominal 95% bands, triggering the plan's instruction to check the code before reading common-word results. It also reports exact reproduction of all 42 printed seed-3 cells. The retained histograms verify the primary arithmetic; they do not establish the order in which that gate was handled. Treat this as recovered simulation evidence with that procedural limit. The game's word-selection process and whether duds are chosen to resemble the password remain unknown.

## Data

| Source | What | License | Committed |
|---|---|---|---|
| ENABLE (`boggle/enable1.txt`) | the word list the screens are drawn from | public domain | yes, in `boggle/` |
| Math Goes Pop (2016) | three Fallout 4 screens and their results | not stated | the screens' words, in `fallout3.py` (`FALLOUT4_SCREENS`) |
| Fallout wiki and GECK wiki | word lengths, word counts, the four-attempt rule | read, not copied | no |
| wordfreq 3.1.1, R. Speer, using SUBTLEX and other corpora | common-word cutoff for archived M1 | code Apache 2.0; data CC BY-SA 4.0, with SUBTLEX attribution | aggregate histograms and one example screen; no frequency table or filtered pool |

## Open questions

- How does the game choose a screen's words, and are duds chosen to share letters with the password? A list of real screens would settle whether the ENABLE screens here are easier or harder than the game's.
- M1 found that a common-word cutoff changed the hardest row. Would a second frequency source give the same shift?
- Can a simple rule use the words within each reply group to choose the first guess? Comparing group sizes alone improves slightly on fresh ENABLE screens but can still choose a worse move.

## Usage

```bash
uv run python -m mastermind.strategies          # the five heuristics, about half a minute
uv run python -m mastermind.optimal --out mastermind/results   # the best strategies, about ten minutes; writes optimal.json
uv run python -m mastermind.optimal 4 3         # 4 colors, 3 pegs, under a second
uv run python -m mastermind.fallout3 doctrines batteries scorpions generated occasions   # asks for each likeness
uv run python -m mastermind.fallout3 --best doctrines=3 batteries scorpions generated occasions # next guess after DOCTRINES got 3
uv run python -m mastermind.fallout3 --study       # the Fallout table, about 4 minutes
uv run python -m mastermind.fallout3 --published   # the Fallout 4 screens, about half a minute
uv run python -m mastermind.figures                # the figures in figures/
uv run python -m mastermind.first_guess            # fresh paired comparison of first guesses
```

## Files

| File | Contents |
|---|---|
| `mastermind.py` | The codemaker's reply, `score`, which everything else uses |
| `strategies.py` | Compiles each strategy into a guess tree and plays it against every code |
| `optimal.py` | The best strategies, by exhaustive search |
| `results/optimal.json` | The two optimal trees and their totals, as `optimal.py` writes them |
| `fallout3.py` | The same strategies on Fallout 3 terminals, the helper, and the study |
| `figures.py`, `figures/` | This README's figures, as SVG; a test checks they are current |
