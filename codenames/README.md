# Codenames

Can you predict which word a partner will pick? On the [first test turn](#usage), 23 words were still on the board. The model missed. Across 551 turns where a person picked one word, gpt-oss-120b matched them 358 times (65%). The turns came from 68 held-out games of Codenames Duet.

Would you want that model giving the clues? Guessing the same wrong word as a person earns full credit in the [prediction test](results/c4.md). Give a clue that leads your partner to that word and you lose points. So far only other models have played these clues.

![A 5 by 5 board of 25 generic nouns: 9 blue team words, 8 orange opponent words, 7 beige neutral words and one dark assassin, each cell labeled with its kind.](figures/board.svg)

*An example board dealt by `game.deal` from this folder's 400 WordNet nouns (seed 0). The giver sees the colors; the guesser sees only the words.*

## What the experiments found

**Guessing, scored against people's picks** (Cultural Codes, 551 test turns in 68 games):

- **Two untrained embedding models have no detectable difference.** potion picks the person's word in 54.4% of turns and EmbeddingGemma 2 in 54.8%. The difference has the interval −3.8 to 4.6 points. Training on human turns helps more than a bigger model: a linear map on potion adds 8.8 points (6.3 to 11.4). LoRA lifts Qwen3-Embedding-0.6B from 43.4% to 62.6%, with no detectable difference from the potion map, for one untuned configuration.
- **Which guesser matched more human picks?** gpt-oss-120b, untrained, picks the person's word in 65.0% of turns, 10.2 points (7.1 to 13.5) above EmbeddingGemma 2. Its labels on about 19,000 more turns raise the LoRA encoder by 3.3 points (0.9 to 5.9).
- **How far these hold.** Every test game shares a player with the training games. Players also link the 68 test games into 20 groups. Resampling those groups widens the interval for gpt-oss-120b's agreement from 60.8–69.3% to 58.7–71.9%. Its paired gain remains positive, 7.8–12.2 points ([dependency check](results/c4.md#what-does-a-new-game-mean)). C1, C2, C4 and C8 scored this one test set in turn, and C8's teacher was chosen from C4's score ([METHOD.md](../experiments/METHOD.md) lists the uses). Cultural Codes is public on GitHub, so gpt-oss-120b may have seen these turns; that was not measured.

**Would the same clue work with another partner?** Here a model gives the clue and another model guesses. These experiments have yet to measure how people play the clues.

- **What a clue loses with a stranger.** A giver expects 1.8 to 2.1 of its words per clue from a guesser on its own model. A guesser on another model finds 57% to 73% of that, and one that follows human association counts finds 37% to 53%.
- **Population training, and what it amounts to.** Trained by policy gradient against six other embedding models, a giver gains 0.31 points per turn with a seventh, in all 70 runs, at a cost of 0.50 with its own model. Three checks qualify the gain:
  - A rule that always asks for one word gets 97% (89% to 105%) of the gain, and no difference between it and the trained policy is detectable (−0.016 to 0.034, 14 tasks; exploratory).
  - The trained potion giver's clues are a form of a board word, or share a compound part with one, on 16.6% of boards, against 3.5% for self-play. The rulebook forbids both. C3 filtered only by substrings.
  - On the AI competition's single-team score, it takes 1.24 turns (0.48 to 2.00) more than self-play when the framework's own guessers play (exploratory).

- **Who is guessing matters.** On the same 375 boards, training against several partners beat self-play by 0.289 points per turn with the embedding guessers and lost by 0.170 with GPT and Llama. On the 269 boards where every choice passed the stricter clue check, the interval for that loss includes zero. [C13](results/archived-followups.md#c13-who-is-guessing) tested two of C3's 14 tasks. People have yet to play these clues.
- **What did not help.**
  - Language models as givers lose 0.29 to 0.89 points per turn, with a fixed prompt, little or no reasoning and no retry.
  - Choosing among 120 actions that pass the substring filter, Qwen3.8-27B scores 0.059 points per turn below the embedding giver's first choice. Its 114 invalid replies use that first choice and contribute no loss. The loss comes from its 86 valid choices. A larger reply budget has not been tested.
  - As a listener inside the giver, gpt-oss-120b costs 0.151 points per turn.
- **A training setup that collapsed.** GRPO on Qwen3.5-2B learned to name the first listed clue for one word, which needs nothing from the board, as the pilot had already shown. C7 is a record of that configuration, not a test of GRPO.

![Two dot plots of differences with 95% intervals. Top, predicting human guesses: C1, C4 and C8 lie above zero and C2 includes zero. Bottom, clues for guessers never trained with: only C3 lies above zero, C10's population comparison includes zero, and C6, C7, C10's listener and C4 lie below zero.](figures/findings.svg)

*Of the comparisons shown, three of four guessing intervals and one of six giving intervals lie above zero. Every giving comparison uses model guessers. C7's training collapsed. The table below adds the C13 replay.*

## Rules as modeled

The rules are those of the Codenames AI competition (Summerville et al. 2019) and of Kim et al. (2019). A board has 25 words: 9 belong to the team, 8 to the opponent, 7 are neutral and 1 is the assassin. Only the team plays. The giver names a clue and a count n, and the guesser picks up to n words, one at a time. The turn ends at the first pick that is not a team word. The team wins when it finds all 9 words and loses if it picks the assassin or the last opponent word. `game.py` holds the rules, and the tests settle the edge cases.

Departures from the printed game (Czech Games Edition, rules of 2015):

- **The clue rule.** A clue may not be a board word, contain one, or be contained in one (`words.legal`). The rulebook instead forbids any form of a board word (broken for BREAK) and parts of compound words, and it allows land for ENGLAND. So the filter here is stricter than the rulebook in some cases and looser in others. `legality.py` holds a closer check, used by C11 and by the [legality diagnostics](results/diagnostics/legality.md).
- **Stopping.** Simulated embedding guessers pick until n words or a miss. The language-model replays also stop when the reply runs out of named words. We omit the extra pick beyond n and clues of 0 or unlimited.
- **Score.** A turn earns one point per team word, loses one for an opponent word and loses the number of team words remaining for the assassin. This score leaves out the opponent's next turn. The race example below shows what that omission can change.
- **The human data come from Codenames Duet**, a two-player variant with its own key, while every simulated board is classic Codenames with one team.

A **Luce guesser** picks a word with probability proportional to exp(similarity / τ) among the words still unpicked, with τ fitted to human guesses on training turns. The **EAT guesser** uses counts from the Edinburgh Associative Thesaurus, people's first responses to a cue word: it weights a word by its count plus 0.1, and picks at random when the clue is not a cue. The **value of a turn** is the number of team words found, minus 1 for an opponent word and minus the team words left for the assassin; `luce.py` computes it exactly.

## When a better turn loses the race

It is your turn. A safe clue finds one of your words. A risky clue finds two with probability 3/4, or finds one of yours followed by one of the opponent's. From then on, each team finds two words per turn, or finishes if fewer remain. Turns alternate.

Under the turn score, the safe clue earns 1. The risky clue averages (3/4) × 2 + (1/4) × (1 − 1) = 1.5. Now count who finishes first.

| Words left for each team before your clue | Safe clue | Risky clue |
|---|---|---|
| Four | Opponent wins on its second turn | Win with probability 3/4 |
| Five | You win on your third turn | Win with probability 3/4 |

The same risky clue improves your chance of winning in the first position and reduces it in the second. Its extra half-point of expected turn score is unchanged. This constructed example follows [Benjamin Cosman's discussion of clue risk and the race to finish](https://boardgames.stackexchange.com/questions/51555/if-you-have-two-words-left-to-link-as-spymaster-but-they-are-extremely-related). The assumed success probability illustrates the tradeoff. It was not measured in these experiments.

## Results

Guessing results are shares of turns where the guess is the person's word. Giving results are points per turn under the reward and penalties above. Differences are paired by turn or board. "Exact" means computed exactly for the modeled guessers, with no sampling of their picks.

| Question | Result (95% interval) | How it is known | Detail |
|---|---|---|---|
| Best untrained predictor of human guesses | EmbeddingGemma 2 0.548, potion 0.544; no detectable difference, 0.004 (−0.038 to 0.046) | computed exactly on 551 test turns in 68 games, 10,000 resamples of games; plan C1, use 1 of these turns | [c1](results/c1.md) |
| Linear map on potion's clue vectors | +0.088 (0.063 to 0.114), to 0.632 | same; five training seeds; plan C1 | [c1](results/c1.md) |
| LoRA on Qwen3-Embedding-0.6B, minus the potion map | −0.007 (−0.041 to 0.028), no detectable difference | same; three seeds; plan C2, use 2 | [c2](results/c2.md) |
| gpt-oss-120b as guesser, minus EmbeddingGemma 2 | +0.102 (0.071 to 0.135) | same; one reply per prompt; plan C4, use 3 | [c4](results/c4.md) |
| Teacher's labels added to the human turns | +0.033 (0.009 to 0.059), to 0.659; 0.005 to 0.062 with seeds resampled | same; three seeds per arm; plan C8, use 4 | [c8](results/c8.md) |
| Clue value kept with another model's guesser | 57% to 73% | exact, 200 boards, eight models; exploratory, no interval | [crossplay](results/crossplay.md) |
| Population training minus self-play, held-out embedding guesser | +0.31 (0.26 to 0.36) | exact, 200 boards, 70 runs; stratified bootstrap; plan C3 | [c3](results/c3.md) |
| Population training minus the count-1 rule | +0.009 (−0.016 to 0.034), no detectable difference | same boards and bootstrap, 14 tasks; exploratory | [c3](results/c3.md) |
| Population training with GPT and Llama guessing | −0.170 (−0.275 to −0.059) against self-play, +0.116 (0.066 to 0.170) against count-1 | 375 complete boards, two tasks, five training seeds each, Holm over two tests | [C13 replay](results/archived-followups.md#c13-who-is-guessing) |
| Population giver's clues that break the printed rule | potion 16.6% (11.6% to 21.9%), self-play 3.5% (1.0% to 6.0%) | checked by `legality.py`, intervals over boards; exploratory | [legality](results/diagnostics/legality.md) |
| Population minus self-play, competition score (turns, lower is better) | +1.24 (0.48 to 2.00) | simulated, 200 boards, one training seed; exploratory | [bench](results/bench.md) |
| Language-model giver minus the embedding giver | −0.304 (−0.460 to −0.166) | exact under seven unseen embedding guessers, 200 boards; plan C4 | [c4](results/c4.md) |
| Language model choosing among 120 listed actions, minus first choice | −0.059 (−0.116 to −0.005); fallback on 57% of boards | same, 200 boards; plan C6 | [c6](results/c6.md) |
| gpt-oss-120b as listener, minus first choice | −0.151 (−0.204 to −0.099) | exact, 300 boards; Holm over four tests; plan C10 | [c10](results/c10.md) |
| Population pick minus first choice, two language-model guessers | −0.020 (−0.096 to 0.055), no detectable difference | played out once per clue, 998 boards; Holm over two tests; plan C11 | [c11](results/c11.md) |
| GRPO-trained Qwen3.5-2B minus the feature policy | −0.107 (−0.162 to −0.057); a collapsed run | exact, 200 boards, three seed pairs; plan C7 | [c7](results/c7.md) |
| A higher assassin cost never raises the largest best count | holds | proved | [mathematics](results/mathematics.md) |
| Can asking for more words help after the value drops? | No for a fixed clue and one Luce guesser with fixed weights and costs | proof and a counterexample for two guessers averaged together | [single peak](results/single-peak.md) |

## How the results are checked

- The tests check the exact turn odds of `luce.py` against a sum over every ordered sequence of picks and against 100,000 simulated turns. They check the bootstrap over games against an exact enumeration of every resample of three and four games (`stats.py`, and `c7.interval` for C7).
- `python -m codenames.split --check` rebuilds the split by game from the download and compares it with `splits.json`.
- One C3 run, repeated off the runner, chose the same actions on every board, with values within 1.4e-5 of the runner's. Vectors computed from an empty cache reproduce every best-template number of [guessers.md](results/guessers.md) and every number of C1. `calibrate.json` and `senses.json` were regenerated from such vectors on 2026-11-20, after five cells off the best templates had moved by 0.3 to 2.3 points. A test checks that `cautious.py` writes the committed `c3-cautious.json`.
- Summaries copied from the private run store are checked against SHA-256 digests. Experiments C1 to C11 follow plans in `experiments/plans/`, merged before their runs.
- Kim et al. (2019) found that a giver always wins with its own guesser and often loses with another. Here the first holds by construction of the threshold giver, so only the drop for mixed pairs is a comparison with their result, and it is reproduced with current models.

CI runs the tests; runs that need models, GPUs or paid calls do not run in CI.

## Which models predict human guesses?

The test turns come from Cultural Codes, split so that no game has turns on both sides (plan C1). The published split puts turns of 165 games in more than one file. The map's gain holds at the same size on the new split. Instruction prefixes help the instruction-trained models a little and ruin the others. The published-split column has no intervals here; [guessers.md](results/guessers.md) gives them. Detail: [c1.md](results/c1.md).

| Model | Split by game: same word (95% interval) | Published split |
|---|---|---|
| EmbeddingGemma 2 | 0.548 (0.501 to 0.595) | 0.607 |
| potion-base-8M | 0.544 (0.498 to 0.593) | 0.580 |
| Qwen3-Embedding-0.6B | 0.434 (0.391 to 0.475) | 0.495 |
| EAT counts | 0.309 (0.273 to 0.345) | 0.305 |
| potion + map | 0.632 (0.589 to 0.675) | 0.662 (one seed) |

## What is a clue worth to a guesser on another model?

On each of 200 random boards, each giver picks the clue and count with the highest expected value under its own guesser. With another model as guesser, every giver loses 0.5 to 0.9 words per clue. EmbeddingGemma 2 loses least, keeping 73%. In whole games, mixed pairs win 10 to 42 of 50. Detail: [crossplay.md](results/crossplay.md).

![A heat map of expected team words per clue, givers in rows and guessers in columns. The diagonal cells, 1.79 to 2.13, are the darkest; off-diagonal cells run from 0.95 to 1.58, and the EAT-counts column from 0.78 to 0.96.](figures/crossplay.svg)

*Expected team words found per clue. Along a row, the outlined cell is what the giver expects and the rest is what it gets.*

## Does training on human guesses help?

It improves agreement with human picks; better play has not been established. A better giver has not been detected. LoRA shows no detectable difference from the potion map (plan C2), for one configuration: a learning rate at the top of its grid, one epoch, and 7 negatives per item against the map's 24. The teacher's labels raise the LoRA student by 3.3 points, to no detectable difference from the teacher (plan C8). As a giver, the tuned Qwen3 differs from the untrained one by −0.035 to 0.043 words per clue, every interval including 0. Detail: [c2.md](results/c2.md), [c8.md](results/c8.md).

| Arm | Training rows | Same word as the person (95% interval) |
|---|---|---|
| Qwen3 0.6B + LoRA, human only | 4,820 | 0.626 (0.585 to 0.666) |
| human plus teacher | 23,496 | 0.659 (0.615 to 0.702) |
| teacher only | 18,676 | 0.622 (0.578 to 0.665) |
| gpt-oss-120b, the teacher (C4) | | 0.650 (0.608 to 0.693) |

## Do language models guess or give better than embeddings?

Two of the four models match human picks more often than the untrained embedding model; the other two show no detectable difference (plan C4). All four score lower as givers against the embedding guessers. Four open-weight models were asked once per board at temperature 0. The prompt states the clue rule only in part and gives no retry; Qwen3-32B runs with thinking off and gpt-oss-120b at low reasoning effort. About half of two models' clues broke the substring rule and fell back to the embedding giver's one-word clue; where their clue passed that filter, they trail by more. Language-model guessers, too, do best with the embedding giver's clues. Detail: [c4.md](results/c4.md).

| Giver | Turn value (95% interval) | Minus the embedding giver |
|---|---|---|
| EmbeddingGemma 2, expected value | 0.706 (0.636 to 0.774) | |
| DeepSeek-V3.2 (selected) | 0.402 (0.263 to 0.515) | −0.304 (−0.460 to −0.166) |
| gpt-oss-120b | 0.198 (0.102 to 0.287) | −0.508 (−0.616 to −0.401) |

## Does a giver trained against a population do better with strangers?

With embedding strangers it does, and a count of one accounts for nearly all of it (plan C3). `rl.py` trains a policy over 30 shortlisted clues times counts 1 to 4, with seven features from the giver's own model. Each of two givers, potion and Qwen3, was trained seven times, each time holding out another model, with five seeds: 70 runs. Population play weights most the margin between team and other words and asks for fewer words. A rule with no training that always asks for one word, added after a review, scores within 0.034 of the trained policy. [c3.md](results/c3.md) has the checks against the printed clue rule and the competition score.

![For each of 14 tasks, a hollow dot for self-play and a filled dot for population training on a scale of expected turn value from 0 to 1; the filled dot is to the right in every row.](figures/population.svg)

*Held-out guesser's value per task, mean of five seeds and 200 boards. Every filled dot is right of its hollow one.*

| Measure | Value (95% interval) |
|---|---|
| Held-out guesser, population minus self-play | 0.31 (0.26 to 0.36) |
| Held-out guesser, count-1 rule minus self-play (exploratory) | 0.30 (0.24 to 0.36) |
| EAT guesser, population minus self-play | 0.39 (0.31 to 0.46) |
| Own model, population minus self-play | −0.50 (−0.53 to −0.46) |

## Can a language model choose well among shortlisted clues?

No tested model has a higher mean score in these runs (plans C6 and C7). The EmbeddingGemma 2 giver proposes 30 clues passing the substring filter, with counts 1 to 4, and six hosted models choose one of the 120 actions. The best action in each list is worth 0.444 more than the giver's first choice, yet no model scored above the first choice. With thinking off and a 64-token cap, the selected model gave 114 invalid replies on 200 boards, including 84 cut short. Those replies fall back to the baseline. The remaining 86 choices lose 0.136 points per turn on average, accounting for the whole loss. The cap limits what this run tests, but its effect on an uncapped chooser is unknown. Detail in [c6.md](results/c6.md).

| C6 chooser, scored by seven unseen embedding guessers | Turn value | Minus the first choice |
|---|---|---|
| Qwen3.8-27B (selected) | 0.640 (0.566 to 0.712) | −0.059 (−0.116 to −0.005) |

C7 trained Qwen3.5-2B by GRPO to choose. Within about 20 steps it settled on the first listed clue with count 1, the answer that the pilot had already shown, and from then on most steps had a gradient of 0. Detail: [c7.md](results/c7.md).

| C7 giver, scored by three guessers it did not train with | Turn value | Minus the feature policy |
|---|---|---|
| Qwen3.5-2B after GRPO | 0.837 | −0.107 (−0.162 to −0.057) |

## Does a language model help as the listener inside the giver?

In plan C10, adding gpt-oss-120b lowers the score against the embedding guessers. It guesses on each of the giver's 10 best clues, and the giver gives the action worth most under those guesses. Mixed into a population of six embedding guessers, it adds no detectable value. Detail: [c10.md](results/c10.md).

| Hypothesis | Difference (95% interval) | Holm |
|---|---|---|
| Listener minus first choice, strangers | −0.151 (−0.204 to −0.099) | rejects 0 |
| Listener and population minus population, strangers | −0.017 (−0.034 to 0.001) | does not reject |

## Does the population pick's lead hold with language-model guessers?

On the 998 boards where both models answered both clues, the population pick P scored 0.020 below the giver’s first choice F. The interval allows a small lead either way. The held-out embedding guesser, potion, scored 0.222 higher with P on those same boards. Potion’s willingness to guess was fitted to human first picks. The two language models each answered once per clue. On the 40 pilot boards chosen because the clues differ, P scored 0.200 below F with those models (interval −0.425 to +0.025). People have yet to play the pilot. [Scores and replay](results/c11.md).

| Hypothesis (Holm over both) | Difference (95% interval) | Holm |
|---|---|---|
| H-A1: P − F, mean of the two language models | −0.020 (−0.096 to 0.055) | does not reject |
| H-A2: H-A1's difference minus P − F under potion | −0.242 (−0.324 to −0.160) | rejects 0 |

## The best count

As the assassin’s cost rises, the largest optimal count can only stay put or fall. This is the simplest case of Topkis’s monotonicity theorem. For one fixed clue and Luce guesser with fixed weights and costs, you can [stop raising the count at the first decrease](results/single-peak.md). Averaging two guessers can make the value rise again. See [the turn calculation](results/mathematics.md).

## Data

The official word lists belong to Czech Games Edition and are not committed. `bench_data.py` downloads the AI competition framework's copy to rebuild that framework's published boards ([bench.md](results/bench.md)); no file here records those words, and no other result uses them. `words.txt` holds 400 WordNet nouns chosen by `make_words.py`, and clues come from the 12,000 most frequent words in wordfreq 3.1.1 ([results/README.md](results/README.md)).

| Source | What | License | Committed |
|---|---|---|---|
| Princeton WordNet 3.0 | board words, clue filter | Princeton license, in [WORDNET-LICENSE](WORDNET-LICENSE) | `words.txt` and the notice |
| wordfreq 3.1.1 | word frequencies | code Apache 2.0, data CC BY-SA 4.0 | no; a package |
| Cultural Codes (Shaikh et al. 2023) | 6,088 Codenames Duet guesses with clue and board | none in the repository; the paper says CC BY-SA 4.0 is planned | no |
| Edinburgh Associative Thesaurus | first responses to 8,400 cues, 1968 to 1971 | UK Open Government Licence, as stated by the JSON port; not checked at the source | no |
| SWOW-EN18, USF norms | word associations | CC BY-NC-ND 3.0; no license stated | no; loaders only |
| Eight embedding models | potion, wordllama, granite, bge, Qwen3, two harrier, EmbeddingGemma 2 | MIT or Apache 2.0 | no |

Only Cultural Codes and EAT are used in the numbers above. Prompts, replies, adapters and the teacher's labels are kept privately.

## Related work

- Summerville et al. (2019) set up the Codenames AI competition. Kim et al. (2019) compared word2vec and GloVe codemasters with word2vec, GloVe and WordNet guessers in it, and found that twin pairs always win; they left WordNet codemasters out of the tournament. Jaramillo et al. (2020) found the same drop for mixed pairs.
- Koyyalagunta et al. (2021) generate clues from BabelNet and several embeddings and evaluate them with people. Archibald and Brosnahan (2024) build a giver that adapts to its teammate. Bills, Archibald and Blaylock (AAAI 2025) infer the partner's embedding by Bayesian updating; the ensemble giver here is the version without updating.
- Shaikh et al. (2023) collected Cultural Codes. White, Pandey and Pan (2024) trained a linear map on GloVe from it. They write that the players differ between training and test data; the published files do not have that property, though they do keep each clue giver in one split, as Shaikh et al. describe.
- Stephenson, Sidji and Ronval (2024) and Hakimov, Pfennigschmidt and Schlangen (2025) use Codenames to benchmark language models. Stephenson et al. report that language-model agents work with a wider range of teammates than agents built on word vectors; their teammates were other language models, not embedding guessers as in C4. Deshpande et al. (2026) train Qwen3 on Codenames with verifiable rewards, in a game with no neutral words or assassin; their clue reward, carried over to this game, scores no better than the untrained start with held-out guessers.
- Hu et al. (2020) show that agents trained only with themselves form conventions that strangers do not share. Strouse et al. (2021, Fictitious Co-Play) train against a population and test with held-out partners, the design of C3. Agarwal et al. (2021) recommend the stratified bootstrap that plan C3 uses.

## Open questions

- Why does a better model of human guesses not make a better giver? The linear maps gave fewer words per clue on 100 boards, without intervals, and the LoRA encoder shows no detectable difference.
- With people guessing and only legal clues available, which policy wins more complete games, self-play, population training or the one-word rule?
- Did gpt-oss-120b see Cultural Codes in training? C15 swapped distractors on training turns. Would the result hold on test turns, and how could we detect memory of the clue and human pick that C15 kept fixed?
- Would five epochs on the human turns alone give part of the teacher's gain, and does the gain grow with more teacher turns?
- Would language-model givers do better with a prompt that states the whole clue rule and the cost of the assassin, or with a retry after an illegal clue?
- Do language-model clues fare better with people than with embedding guessers?
- Could C6’s models beat the first choice with room to reason, a cap that cuts off fewer than 5% of replies or a prompt tuned by GEPA?
- Would GRPO explore past the first clue if we shuffled each list, trained on the reply format first, sampled more replies, rewarded variety or took several gradient steps per batch?
- Why did gpt-oss-120b return so many empty replies in testing? Before retries, C10 saw 850 in 3,000 test calls and one in 2,000 validation calls. C6 saw the same pattern.
- Would the models rank differently on the Small World of Words associations?
- Does the potion map still help if we score every pick in a turn, as White et al. do?
- Could LoRA beat the potion map with a higher learning rate, more epochs or harrier-oss-v1-0.6b?
- Would the reversal between embedding and language-model guessers in C13 hold across all 14 training tasks?
- Would C10’s listener predict the human pick better if it knew the count or used several temperatures to model the ranks?

The [experiment index](results/README.md) links to the runs. The [archived follow-ups](results/archived-followups.md) describe which tasks C13 used and which words C15 kept fixed.

## Usage

Try predicting the person's choice on the first test turn, where 23 words remained and the model missed. Run this from the repo root.

```sh
uv run python -c 'from codenames.split import turns
g = turns("game:test")[0].guess
print("Clue:", g.clue, "· Words:", ", ".join(g.words))
input("Your pick? ")
print("The player picked", g.picked)'
```

The `codenames` dependency group holds the third-party packages. The four Hugging Face models' vectors are computed on a runner that can reach the Hub and kept on the branch `outputs/codenames-embed`. Without them `study calibrate` stops, rather than rewrite `calibrate.json` without their rows. Times are from a fresh clone on a machine with two CPUs at a load of about 2; at a load of 4 to 6 they can be twice as long. [results/README.md](results/README.md) has the commands for every experiment, including the GPU and Inference Providers jobs.

```bash
uv run python -m codenames.fetch all              # models and data, plus pinned source archives
git fetch origin outputs/codenames-embed          # the Hugging Face models' vectors, about 240 MB
git restore --source=FETCH_HEAD --worktree -- codenames/vectors/
uv run python -m codenames.study calibrate        # guessers.md (7 min from an empty cache, most of it encoding granite and bge)
uv run python -m codenames.c1                     # c1.md, split by game (2 min)
uv run python -m codenames.cautious run           # the count-1 rule against C3 (2 min)
uv run python -m codenames.study crossplay        # crossplay.md (about 25 min when last run)
uv run python -m codenames.figures                # the figures in figures/
```

`git restore --worktree` writes the vector files without adding them to the index, and git ignores `codenames/vectors/`.

Every `fetch` checks cached bytes before returning them. Raw files must match their pinned SHA-256 hashes. For ZIP and tar sources, it retains the download as `.source.zip` or `.source.tgz`, checks its pinned hash and compares each extracted file with the archive. This adds the compressed downloads to the cache. An older cache containing only extracted files downloads its source once for this check. Valid caches then work offline. A mismatch stops with the affected path and leaves the existing files in place.

## Files

Many modules are named after the plan they serve, because the plans in `experiments/plans/` name them and are not edited after their runs. This index says what each does.

| Modules | What | Plan or note |
|---|---|---|
| `game.py`, `luce.py`, `players.py` | rules and game loop; exact turn odds; givers and guessers | |
| `words.py`, `make_words.py`, `words.txt`, `legality.py` | board words, clue words, the substring clue rule; the stricter check of forms and compounds | |
| `embed.py`, `fetch.py`, `norms.py` | models and vectors; downloads pinned by SHA-256; human data | |
| `evaluate.py`, `senses.py`, `study.py`, `train.py` | guessers on the published split, cross-play, whole games, linear maps | [guessers](results/guessers.md), [crossplay](results/crossplay.md) |
| `split.py`, `splits.json`, `stats.py`, `c1.py`, `heldout.py` | splits by game and player; the bootstrap over games | C1 |
| `calibration.py` | calibration of the guessers and agreement between people | [guesser-calibration](results/guesser-calibration.md) |
| `lora.py`, `c2.py` | LoRA fine-tuning, its GPU job and its analysis | C2 |
| `rl.py`, `c3.py`, `cautious.py` | the policy-gradient giver; plan C3's runs and analysis; the count-1 rule | C3 |
| `llm.py`, `hosted.py`, `providers.py`, `c4.py`, `c4score.py` | language-model prompts and parsing; calls with a cost meter; provider pinning; C4's jobs and scoring | C4 |
| `actions.py`, `rerank.py`, `c6score.py` | the 120 legal actions; language models choosing among them; scoring | C6 |
| `rlvr.py`, `c7.py` | the GRPO job; its tables, the feature policy and the analysis | C7 |
| `distill.py`, `c8.py` | the teacher's labels on resampled boards; the analysis | C8 |
| `listen.py`, `c10score.py` | the listener inside the giver; scoring | C10 |
| `c11.py`, `human_pilot.py` | C11's lists, guesses and tests; the page for the pilot with people | C11 |
| `bench.py`, `bench_data.py`, `bench_play.py` | the AI competition framework's bots, replayed and played | [bench](results/bench.md) |
| `diagnose.py`, `diagnose_c3.py`, `diagnose_records.py` | per-board records, case files, slices and the legality check of every arm | [diagnostics](results/diagnostics/) |
| `figures.py`, `figures/` | this README's figures; a test checks they are current | |
| `results/` | every number in JSON, and the notes behind each section | [index](results/README.md) |
