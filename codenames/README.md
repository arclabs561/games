# Codenames

Your partner says **planetary, three**. Pick three words. A team word lets you continue. Any other word ends your turn. Pick the assassin and you lose the game.

[Paper](https://github.com/arclabs561/games/releases/latest/download/codenames.pdf) · [Phone edition](https://github.com/arclabs561/games/releases/latest/download/codenames-phone.pdf)

![The 25 words in order. wall, hall, speaker, earth, structure, coffee, store, room, spot, moon, stone, owner, pool, stuff, turkey, bench, camera, knife, rose, champion, bone, shop, coat, ball, killer.](figures/board.svg)

<details>
<summary>Reveal the team and compare the clues</summary>

Your words are EARTH, STRUCTURE, SPOT, MOON, STUFF, TURKEY, CAMERA, ROSE and BALL. COFFEE is the assassin.

What did you pick after EARTH and MOON? Try changing just the number. With the model called potion, **planetary, two** finds 1.87 team words on average. Asking for three finds 2.25, but the chance of hitting COFFEE rises from 1.0% to 5.5%. That extra risk alone costs about 0.41 points under the study's nine-point penalty. It eats up the whole gain.

What about **sphere, three**? Potion still prefers planetary at three (1.370 points against 1.195). Llama and DeepSeek each scored three with sphere and one with planetary. That's one reply per clue from each model on [one selected board](results/diagnostics/cases/c10-015.md).

</details>

How much does a change of partner cost? Does it help to train with several partners? Every test of giving clues here used model guessers. We don't yet know how people would play those clues.

Predicting a person's next pick is a separate test. On the [first test turn](#usage), 23 words remained. The model missed. Across 551 turns where a person picked one word, gpt-oss-120b matched them 358 times (65%). Those turns came from 68 games of Codenames Duet. Predicting the person's mistake earns full credit too.

## What the experiments found

Train a clue giver with six partners and try it with a seventh. Against a new word-vector guesser it gained 0.31 points per turn over training with a copy of itself. In an exploratory check, an untrained rule took the clue most likely to lead to a team word on the first pick and [asked for just one word](results/c3.md#a-cautious-rule-with-no-training). That recovered 97% of the gain (95% interval 89% to 105%). We couldn't tell the two approaches apart on these boards.

Change who guesses and the result can reverse. On the same 375 boards in a [follow-up](results/archived-followups.md#c13-who-is-guessing), training with several partners gained 0.289 points per turn with word-vector guessers and lost 0.170 with GPT and Llama. That test covered two of the original fourteen tasks. Only 269 boards passed the stricter clue check for every choice. On those boards the interval for the loss includes zero.

Do familiar players matter? Every test game in the human prediction study shares a player with the training games. The 68 games form [20 groups linked by players](results/c4.md#what-does-a-new-game-mean). Resampling groups widens the interval for the opening 65% from 60.8–69.3% to 58.7–71.9%. The lead over EmbeddingGemma 2 remains positive (7.8–12.2 percentage points).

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

The [experiment index](results/README.md) leads to each run, its plan and the full comparisons. Four results set the limits of the opening story.

- **Training against several word-vector partners beats self-play by 0.31 points per turn** (95% interval 0.26 to 0.36). [C3](results/c3.md) used 200 boards and 70 runs.
- **It beats the one-word rule by just 0.009** (−0.016 to 0.034). This exploratory check used the same boards across 14 tasks.
- **With GPT and Llama guessing, it loses 0.170** (−0.275 to −0.059). The [C13 replay](results/archived-followups.md#c13-who-is-guessing) covers 375 boards and two tasks.
- **Against the competition bots, it takes 1.24 more turns to finish** (0.48 to 2.00). The [competition check](results/bench.md) used 200 boards and one training seed, also exploratory.

Differences are paired by board. The first two use exact expected scores for the modeled guessers. The last two play the clues out. None measures how much training would help a human partner.

## How the results are checked

C1, C2, C4 and C8 used the same human test turns in sequence. The C4 result helped choose the teacher for C8 ([record of test uses](../experiments/METHOD.md)). Cultural Codes is public on GitHub. We don't know whether gpt-oss-120b saw it during training.

Tests compare the exact turn odds with enumeration and simulation, and the bootstrap with every resample of small datasets. [Reproduction checks](results/README.md#reproduction-checks) record what was rerun and how closely it agreed. Paid calls and model training are outside CI.

## Which models predict human guesses?

On 263 of the 551 test turns, exactly one word left on the board had been picked for that clue in training. People chose it **231 times**. GPT predicted the person's pick on 196 of the same 263 turns. The board words came from a pool of just 100.

[Use the most popular available reply](results/c4.md#what-did-people-pick-last-time) and let EmbeddingGemma guess when none fits. Agreement reaches 71.4%, compared with GPT's 65.0%. With a random guess as backup it falls to 59.7%. This was an exploratory check. The lead over GPT is uncertain when games with shared players are kept together.

A linear map trained on potion's vectors raises agreement from 54.4% to 63.2%. Its gain is 8.8 percentage points (95% interval 6.3 to 11.4), across five training seeds. [C1](results/c1.md) separates the games into training and test sets. The published split scattered 165 games across files. Players still overlap in our split, as described above. [All models and instruction prefixes](results/guessers.md) use the published split.

## What is a clue worth to a guesser on another model?

On 200 random boards, changing to another word-vector guesser costs every giver 0.5 to 0.9 team words per clue. EmbeddingGemma 2 loses least, keeping 73%. In whole games, mixed pairs win 10 to 42 of 50. The [cross-play report](results/crossplay.md) compares every pair and explains why winning with a copy of yourself holds by construction for the threshold giver.

## Does training on human guesses help?

Training raises agreement with people's picks. It has not shown the same gain in giving clues. The tuned Qwen3 giver differs from its untrained version by −0.035 to 0.043 words per clue across comparisons, with every interval including zero. [C2](results/c2.md) compares LoRA with the potion map in one untuned configuration. [C8](results/c8.md) adds a teacher's labels and tests whether the student improves.

## Do language models guess or give better than embeddings?

In [C4](results/c4.md), two of four language models predict human picks more often than the untrained embedding model. All four score lower when giving clues to embedding guessers. Each got a fixed prompt, one reply per board and no retry. The prompt stated only part of the clue rule. About half of two models' clues failed the substring check and fell back to a one-word clue. Those conditions limit the comparison.

## Does a giver trained against a population do better with strangers?

The gain in the opening comes from two givers, seven held-out word-vector partners and five training seeds, or 70 runs. But potion's trained giver broke the printed clue rule on 16.6% of boards, against 3.5% for self-play. [C3](results/c3.md) includes the one-word rule, the [legality check](results/diagnostics/legality.md) and the cost of finding fewer words with its own partner. The stricter filter and the competition score both change what the gain means.

## Can a language model choose well among shortlisted clues?

The shortlist contains 120 actions. In [C6](results/c6.md), Qwen3.8-27B loses 0.059 points per turn against the first choice (95% interval −0.116 to −0.005). Its 114 invalid replies on 200 boards fall back to that first choice. All the loss comes from its 86 valid choices. A larger reply budget remains untested. [C7](results/c7.md) records a training run that collapsed to selecting the first clue for one word.

## Does a language model help as the listener inside the giver?

In [C10](results/c10.md), gpt-oss-120b guesses on the giver's ten best clues and the giver chooses using those replies. Against embedding guessers the change loses 0.151 points per turn (95% interval −0.204 to −0.099). Adding it to six embedding listeners changes their score by −0.017 (−0.034 to 0.001).

## Does the population pick's lead hold with language-model guessers?

In [C11](results/c11.md), an untrained giver averages several models' preferences. On 998 boards, its clues score 0.020 below the original giver's first choice with two language models (95% interval −0.096 to 0.055). The embedding guesser prefers those same clues by 0.222 points. The 40 boards selected for a human pilot still await human guesses. This averages models' preferences directly, whereas C3 trained a policy against them.

## The best count

As the assassin’s cost rises, the largest optimal count can only stay put or fall. This is the simplest case of Topkis’s monotonicity theorem. For one fixed clue and Luce guesser with fixed weights and costs, you can [stop raising the count at the first decrease](results/single-peak.md). Averaging two guessers can make the value rise again. See [the turn calculation](results/mathematics.md).

## Data

The official word lists belong to Czech Games Edition and are not committed. `bench_data.py` downloads the AI competition framework's copy to rebuild that framework's published boards ([bench.md](results/bench.md)); no file here records those words, and no other result uses them. `words.txt` holds 400 WordNet nouns chosen by `make_words.py`, and clues come from the 12,000 most frequent words in wordfreq 3.1.1 ([results/README.md](results/README.md)).

- **WordNet 3.0** supplies board words and the clue filter. Its Princeton license is in [WORDNET-LICENSE](WORDNET-LICENSE). Only `words.txt` and the notice are committed.
- **wordfreq 3.1.1** supplies word frequencies as a package. Its code is Apache 2.0 and its data CC BY-SA 4.0.
- **Cultural Codes** supplies 6,088 Duet guesses with clue and board. The repository has no license. Shaikh et al. (2023) say CC BY-SA 4.0 is planned. The data stay outside Git.
- **Edinburgh Associative Thesaurus** supplies first responses to 8,400 cues, collected from 1968 to 1971. The JSON port states the UK Open Government Licence. That was not checked at the source. The data stay outside Git.
- **SWOW-EN18 and USF norms** have loaders only. SWOW is CC BY-NC-ND 3.0. USF states no license. Neither dataset is committed.
- **The eight embedding models** are potion, wordllama, granite, bge, Qwen3, two harrier models and EmbeddingGemma 2. Their weights have MIT or Apache 2.0 licenses and stay outside Git.

Only Cultural Codes and EAT are used in the numbers above. Prompts, replies, adapters and the teacher's labels are kept privately.

## Related work

[The bibliography](results/README.md#related-work-in-full) traces the competition, studies with human partners and adaptation to a teammate. Three comparisons need care.

- Kim et al. (2019) found mixed pairs weaker than matched pairs. Here a threshold giver always wins with its own guesser by construction. Only the drop with a different partner tests their finding.
- White, Pandey and Pan (2024) describe players separated between training and test data. The published files separate clue givers, but some guessers appear in both. The [split check](results/c1.md) follows the players through the files.
- Stephenson et al. (2024) pair language models with other language models. Our C4 givers play with embedding guessers. Deshpande et al. (2026) omit neutral words and the assassin. Transferring their reward to this game changes the risks.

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

Downloads verify their pinned hashes and extracted contents. [Cache checks](results/README.md#cache-checks) explain offline use and failures.

## Files

Start with [game.py](game.py) for the rules and [luce.py](luce.py) for exact turn odds. [The module index](results/README.md#files-in-detail) maps each experiment to its implementation. Plans in [experiments/plans](../experiments/plans/) keep the original module names so the recorded commands remain usable.
