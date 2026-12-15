# A better first split can still be a worse guess

## Six words and three guesses

Try **NAIL, CARD, DOVE, WALK, MARE, TAPE**. You must guess the password itself. Each reply counts letters in the right positions. You may use any of the six words as a guess, even one already ruled out.

| Opening | Reply 0 | Reply 1 | Reply 2 | Reply 4 |
|---|---|---|---|---|
| CARD | DOVE | NAIL, WALK, TAPE | MARE | CARD |
| MARE | | NAIL, WALK, DOVE | CARD, TAPE | MARE |

CARD splits more finely. But look at the two groups of three. After MARE, guessing NAIL separates all three survivors with replies 4, 1 and 0. Every other group leaves at most two candidates for two guesses. MARE guarantees a win.

After CARD, any two survivors in the middle group agree only on the A. Guess one and a miss leaves two candidates for the last guess. No word outside the group separates NAIL from WALK. CARD can solve only five passwords. Even a guess that gives more possible replies and the same worst case can leave a harder problem.

## Four guesses on simulated screens

Minimax first makes the largest group of passwords sharing a reply as small as possible. The proposed refinement compares group sizes in descending order until a difference appears. It prefers a candidate over a ruled-out word, then the earlier screen word, if those lists tie. The test applies the rule only to the first move and grants optimal play afterward.

A pilot used 300 four- or five-letter, 20-word ENABLE screens with seed 791. It tried descending group sizes, sum-of-squares as a minimax tie-break, and one- and two-step bounds based on guessing candidates sequentially at the end. The two bounds lost to minimax on average. Descending sizes and sum-of-squares ties each gained nine passwords across the pilot. Descending sizes was chosen for its direct extension of minimax. The following fresh sample evaluates that fixed choice. It does not compare every possible first-guess rule.

`python -m mastermind.first_guess` draws 1,000 screens per level, at the largest modeled word count. It uses `random.Random(f"20261215 {level} {n}")`. Each length is uniform over that level's lengths, each word is sampled without replacement from ENABLE, and each password is uniform on its screen. The dictionary hash and per-level histograms are retained in `first-guess.json`. Both rules see the same screens.

| Level | New rule wins | Loses | Ties | Success gain in percentage points, normal 95% interval |
|---|---:|---:|---:|---|
| Very Easy | 79 | 41 | 880 | 0.250 [0.122, 0.378] |
| Easy | 20 | 24 | 956 | −0.020 [−0.085, 0.045] |
| Average | 0 | 0 | 1,000 | no observed difference |
| Hard | 0 | 0 | 1,000 | no observed difference |
| Very Hard | 0 | 0 | 1,000 | no observed difference |

Weighting the five levels equally, success improves by 0.046 percentage points [0.017, 0.075]. Normal intervals use the sample standard deviation of paired differences across screens. The three rows without differences do not establish equivalence on all screens. Equal weighting is an analysis convention. The frequencies of terminal difficulties in play may differ.

The retained share of the optimum rises from 99.421% to 99.471%. This number divides each rule's cracked passwords by the best possible number for that screen, then averages. Success instead divides by all words on that screen. Both figures assume the later guesses are optimal. Neither measures what happens when a person continues using the same heuristic at every turn.

The first screen in the fresh sample where the new rule loses is

```text
PUNT AGAS WHEE AMBO PARR ULUS RUSH WEEP IRKS DEAF
SKIP NUMB BEEN VAVS TOON AIRN KAKI LEKU ZEAL CLIP
```

AGAS leaves reply groups of sizes 12, 7 and 1. Within three further guesses these allow 9, 6 and 1 passwords to be cracked, including the immediate win. WEEP leaves groups of 12, 5, 2 and 1 and allows 7, 5, 2 and 1. Both largest groups have twelve words, but WEEP's costs two successes there. Its smaller groups regain one, leaving a net loss of one password. These are optimal continuations for each first move. The screen therefore disproves a general rule that the more balanced partition is better. The group members, and how future guesses distinguish them, matter.

The full screen is public-domain ENABLE data. Tests enumerate every continuation for both first guesses, check the saved arithmetic from the histograms, and replay small cases. The sample was selected after a pilot, with the fresh seed fixed before its results were read. How the real game selects words remains unknown. The [official manual](https://images.fallout.wiki/b/b3/Fallout_3_Manual.pdf), under “Hacking,” also permits resetting the screen and using bracket bonuses. This comparison allows four word guesses on one screen.
