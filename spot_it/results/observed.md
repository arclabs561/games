# What has actually been observed?

## Which pictures are missing?

There are published answers for particular physical decks. [Scott Harper's Dobble note](https://harper-scott.github.io/dobble.html), linked to his 2017 talk and 2021 course, gives the following two cards. Names in parentheses are descriptions used in other sources.

| First card | Second card |
|---|---|
| Snowman | Snowman |
| Dog | Cactus |
| Exclamation mark | Dinosaur |
| Eye | Flower (daisy) |
| Hammer | Ice cube |
| Ladybird | Leaf (maple leaf) |
| Lightbulb | Person |
| Skull and crossbones | Question mark |

[Collin Park's 2013 account](https://collinpark.blogspot.com/2013/06/but-wait-spot-it-has-only-55-cards.html) describes transcribing a 55-card box. It shows the deficient symbol counts, reconstructs both cards, checks their matches and deliberately corrupts an added card to test the checker. Park gives the same lists with **STOP in place of hammer**. [Marcus Heemstra's 2014 paper](https://openprairie.sdstate.edu/cgi/viewcontent.cgi?article=1016&context=jur) also gives STOP.

[Mario Bergeron](https://www.hackster.io/aidventure/the-dobble-challenge-93d57c) documented three picture changes. Look at card 39 in his [Dobble Card Images](https://www.kaggle.com/datasets/grouby/dobble-card-images). The slide image in deck 01 shows STOP. The flatbed scan in deck 03 shows a hammer. Both have the spider, bomb, person, pencil, dolphin, sun and treble clef. His label for symbol 55 is `Hammer(STOP)`. A difference in artwork can account for the two answers. This comparison cannot date Harper's or Park's box.

The picture check matters even with perfect arithmetic. Read the 57 by 57 table sideways and **every pair still matches**. Two cards share one symbol, and two symbols share one card. A full deck with this symmetry is a *projective plane*. Either direction defines one. Only the row reading puts the hammer on card 39. The column reading puts an ice cube there instead.

## Can the cards correct a reading error?

On the first reading of Bergeron's 55-card scan sheet, five pairs had nothing in common and seven pairs matched twice. All twelve involved card 50. The five cards that lost a match shared a snowman. The seven that gained a match shared a lightbulb. Even without the answer table, that tells you to replace the lightbulb on card 50 with a snowman. Zoom in on the original scan and you can see its carrot nose.

**Why does this work every time?** Replace X by Y on one card. In the full plane, seven other cards show X. One also shows Y and still matches. The other six lose their match. Of the eight cards showing Y, the seven without X gain a second match. The box omits only two cards, so **11 to 13 pairs must break**. At least four partners still identify X and at least five identify Y. Any two partners in a group have exactly one picture in common.

After the correction all 1,485 pairs matched once. Every row agreed with the first 55 rows of the mapping. Both counting and exact cover recovered rows 56 and 57 from those rows alone. They are the two cards in the table above, in reverse order.

### How many errors can the deck correct?

**Three, even on one card.** Keep the 55 rows numbered and the 57 symbol names fixed. Each row contains eight distinct symbols. One error replaces one symbol with another. A consistent renaming throughout a box is a different problem.

Suppose two valid boxes fit the same transcription within three errors each. They can differ on at most six rows. That leaves at least 49 common cards. By [Theorem 4](proofs.md), those cards force a unique plane. In that plane any two different cards agree in just one of their eight symbols. Changing even one row from one valid card to another costs seven replacements. The two boxes had only six between them.

You can see why 49 suffice if you already know the cards came from a plane. At most eight cards are missing. Pick one missing card. The other missing cards meet it in at most seven of its eight pictures. So it has a picture X still seen exactly seven times. Those seven cards account for 49 different companions of X. The remaining seven pictures must go with X on the missing card. Repeat until the plane is complete.

**Four can leave a tie.** Take two cards A and B from the plane. Keep 54 other cards fixed. Either A or B makes a valid last card. Write down their common symbol, three symbols unique to A, three unique to B and one on neither. The result needs four changes to become A and four to become B.

Could a third box be closer? It would agree with at least 51 of the 54 fixed cards, forcing the same plane. Any card in that plane other than A or B can keep at most one symbol from A, one from B and the outsider. That would take at least five changes.

**How to find the repair.** Count each row's broken matches. An intact row can have at most three. A row with a single error has at least eleven before the other errors, of which at most two can hide a conflict. If a row lost $k$ symbols, with $k=2$ or $3$, each lost symbol had seven partners in the full plane. At most $k$ partners can match a new symbol. The groups of seven are disjoint because two cards share only one picture. Even allowing for the two omitted cards and up to two other damaged rows leaves at least $k(7-k)-4$, or six, broken matches.

Set aside every row with more than three conflicts. Complete the intact rows to their plane. For each damaged row, find the card that retains at least five of its pictures. Two such cards would share at least two pictures, which is impossible. Check that all 55 recovered cards are distinct and the total cost is at most three.

### What if a card is missing too?

Lose one of the 55 photographed rows and make three substitutions among the remaining 54. The surviving rows can still correct themselves. Two candidate repairs have at least 54 − 6 = 48 intact cards in common. Those cards force the same plane by Theorem 4. Changing between distinct cards of that plane would cost seven substitutions, but the two candidates have only six between them. The [corollary](proofs.md) gives the hand proof for any number of missing rows within the following bounds.

| Maximum substitutions | Additional missing rows allowed | Surviving rows needed |
|---|---:|---:|
| 0 | 7 | 48 |
| 1 | 5 | 50 |
| 2 | 3 | 52 |
| 3 | 1 | 54 |

The symbol names and surviving row identities stay fixed. Each row must still have eight distinct symbols. These bounds suffice for unique repair. They make no claim about the next missing row beyond each bound.

**The original box can remain ambiguous.** Repairing 54 rows leaves three cards absent from their plane. Any of the three could have been the card lost from the box. The other two would be the unprinted cards. The corrected survivors and the full plane are determined, but choosing the original 55-card box requires another observation.

**The same conflict test works.** Let e be the substitution budget and d the number of missing cards from the full plane. An intact row has at most e conflicts. A row with one substitution has 13 conflicts in the full plane before other damage. Missing cards remove at most d, and other damaged rows hide at most e − 1. For a row with k substitutions, where k is two or three, its lost symbols alone give at least k(7 − k) conflicts before omissions and other damage. Removing at most d missing cards and e − k other damaged rows leaves at least k(8 − k) − d − e conflicts. Within each row of the table, these bounds exceed e.

Set aside rows with more than e conflicts and complete the rest. The intact rows number at least 48 + e, enough to force the plane. Match each observed row to its closest card and reject the result if two rows use the same card or the total substitutions exceed e. `box.repair(rows, max_errors=e)` returns the corrected survivors in their original order. Its default budget remains three.

Run `uv run pytest tests/test_spot_it_box.py`. The tests remove each of the 55 cards in turn and distribute three substitutions across one, two or three remaining rows. They also check the boundary in every row of the table and all three possible original boxes after a single loss. The decks are constructed planes, so the checks need no scan files or artwork.

### Checking the scans

The source is `dobble_deck03.png`, read left to right in five rows of eleven, with the symbol IDs from `dobble_symbols.txt`. The close-ups are `card39_01.tif` in deck 01 and `card39_001.tif` and `card50_001.tif` in deck 03. The mapping was consulted during the check, so this was a visual audit with a correction. The two recovery algorithms used only the 55 observed cards.

Run `python -m spot_it.box DIR` on the extracted dataset. It checks the mapping against a digest of the corrected reading, recovers the omissions, then replays the error. The dataset license is listed as unknown. The repository includes the digest and checker only.

## Does the strategy paper establish an advantage?

[Hummert and Krause (2024)](https://www.gathering4gardner.org/g4g15gift/ExchangeArchive-SpottedIt-G15-013-1.pdf) recorded ten games between two children using a 57-card Hungarian animal deck. They observed 66 consecutive repeated calls among 448 adjacent pairs of calls. Their 6/55 probability is correct for three cards drawn uniformly without replacement. Two parts of the statistical argument need correction.

**The reported spread cannot be right.** The paper models independent round winners, each with a fixed winning chance. With 28 cards per player and equal chances, its displayed formula gives these exact moments, rounded here.

| Quantity | Paper | Recomputed from its model |
|---|---:|---:|
| Mean game length | 50.05 | 50.055773 rounds |
| Standard deviation | 22.72 | 3.836918 rounds |
| Half-width of a 95% normal range for the mean of ten games | about 14 | 2.378147 rounds |

A game in this model lasts between 28 and 55 rounds. Even the largest possible standard deviation for a variable in that interval is 13.5. The reported 22.72 exceeds that bound. It is also different from the variance, 14.721942. The observed mean of 45.8 is outside the corrected normal range. Exact convolution gives probability **0.0007704069** of ten independent fair games totaling at most the observed 458 rounds. The observations are a poor fit to the stated model. This comparison cannot isolate skill, dependence between rounds, learning or the effect of hearing a symbol.

**The repeated calls are dependent even under a uniform shuffle.** A repeat in cards A, B, C means all three share a symbol. A repeat in the next window B, C, D forces D to carry that same symbol, because B and C have only one in common. Thus

$$
P(\text{both repeats})=\frac{6}{55}\frac{5}{54}=\frac{1}{99},
$$

whereas independence would give (6/55)². The paper treats all 448 comparisons as independent binomial trials.

### Does correcting the dependence explain the extra repeats?

Keep the ten game lengths from Table II. Suppose the two piles are shuffled together with the initial center card, and round winners are chosen independently of card identities. Conditional on any sequence of winners, the cards placed in the middle form a uniformly shuffled prefix. A game of 46 calls uses 47 cards and has 45 opportunities for a repeat. At these lengths the exact mean number of repeats across ten games is 48.87. The standard deviation falls from the binomial 6.60 to **6.48**. The correction is small.

Here is how to check the variance. After a repeating triple, five remaining cards carry the repeated symbol. If the next triple shares just the last card, its other two cards must come from those five or from one of seven groups of seven carrying a different symbol on that card. For a disjoint triple, count the symbols that still occur on five, seven or eight remaining cards. There are 1, 21 and 35 such symbols. These counts cover every separation between two repeats. Sum the pair probabilities within each game to get the second moment. The ten shuffles are independent.

In 100,000 simulated sets of ten games, 672 matched or exceeded the observed 66 repeats. That is **0.672%** (95% Wilson interval 0.623% to 0.725%). But game ten alone contributed 15 repeats in 50 comparisons. For the first nine games, 12,511 of the same simulations matched or exceeded their 51 repeats, **12.51%** (12.31% to 12.72%). We chose this omission after seeing the data. It shows the influence of one game. All ten games belong in the comparison. The intervals describe simulation error under the shuffled model.

### How many different animals should you hear?

Table III's ten distinct-symbol counts add to 318, giving **31.8 per game**. The printed mean is 31.6. The paper compares the count to drawing symbols with replacement. Across the ten actual lengths that model predicts 31.59 different animals. The shuffled deck predicts **33.18**.

Pick one animal and mark the eight cards carrying it. You hear that animal exactly when two marked positions touch in the exposed cards. Among the first $m+1$ cards there are $\binom{m+2-k}{k}$ ways to put $k$ marks down without two touching. To see this, set aside one mandatory gap after every mark except the last, then choose positions in the shortened row. Place the other marks anywhere in the unexposed part. Subtract the probability of silence from one and sum over 57 animals to get

$$
57\left(1-\frac{\sum_{k=0}^8\binom{m+2-k}{k}\binom{56-m}{8-k}}{\binom{57}{8}}\right).
$$

The two models disagree even though every individual call has the same chance of naming each animal.

There is a further selection issue in live play. Two players race to supply the next card. Its identity may depend on who recognizes a match first, and games stop when one hand empties. Uniformly sampled triples describe neither selection rule by themselves. The paper's ten games compare no randomized strategy assignments. They therefore cannot establish that its proposed memory strategy causes faster play. The observed extra repeats are evidence to investigate.

One printed denominator is also inconsistent with the paper's reported value. For two distinct available cards, the chance that at least one carries the last called symbol is 1 − (49/55)(48/54) = 103/495, about 0.2081. The displayed product uses 48/55. Its reported 0.208 agrees with the corrected denominator.

Run `python -m spot_it.source_checks` to rebuild [the numbers](calls.json) with seed 20261215 and a constructed 57-card plane. The ten lengths and the thresholds for the two comparisons come from Table II. Tests enumerate small races, four-card orders and every shuffle of a seven-card plane, checking all possible prefix lengths.
