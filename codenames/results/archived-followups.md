# What the archived follow-ups establish

## C15: changed boards, not unfamiliar players

The completed [C15 aggregate](c15.json) is copied byte for byte from commit [`741afe6`](https://github.com/arclabs561/games/tree/741afe6c14cc6a3bbaa9bc7757bbe8bdeb795ca8). Its [plan](https://github.com/arclabs561/games/blob/741afe6c14cc6a3bbaa9bc7757bbe8bdeb795ca8/experiments/plans/C15.md), report and scorer remain at that commit. This is recovered evidence from an earlier run, not a new experiment.

On 2,009 turns from 263 **training games**, C15 shuffled the board or replaced every word except the human pick with a noun of similar frequency. The clue and human pick stayed fixed. The primary paired comparison retained 2,008 turns. For gpt-oss-120b, [original minus swapped agreement] minus the same change for EmbeddingGemma 2 was **−0.0523 (−0.0773 to −0.0278)**, using 10,000 resamples of games, seed 0. The archived report found the opposite of its predicted memorization signature: the changed boards helped the language model more than the control.

This does **not** establish freedom from contamination. Memory of the unchanged clue and pick remains possible, and replacing distractors can make the task easier differently for different models. The interval is outside the plan's ±0.03 equivalence margin. C15 neither evaluates unfamiliar human players nor repairs C4's player overlap. Those questions remain open.

The JSON retains reply counts, arm agreement, paired contrasts and the hash of the private guess lines. The test checks the reported agreement against those reply counts and checks the contrast arithmetic. It does not reproduce the bootstrap: individual guesses and their game assignments are not in this aggregate. Original scoring used `python -m codenames.c15 score` at the archived commit and private inputs. No runner is restored here.

To verify the import against a repository containing the archived Git objects:

```sh
git show 741afe6c14cc6a3bbaa9bc7757bbe8bdeb795ca8:codenames/results/c15.json | git hash-object --stdin
# 6c944851a1b514df6b50e8ed1fcd9ba7865edcb7
```

## C13. Who is guessing?

Suppose you expect to play with a stranger. Should you practice giving clues to many partners? In [C3](c3.md) it helped with every held-out embedding guesser. C13 takes two of those training tasks and tries the clues on fresh boards. For each policy, keep its words and counts fixed and change who guesses.

The advantage **changes sign**. Training against several partners beats training against your own model by 0.289 points per turn with the embedding guessers. With GPT and Llama it loses by 0.170. Always asking for one word almost matches the trained policy with the first group and trails it with the second.

| Guesser, same 375 boards | Population minus self-play | Population minus the one-word rule |
|---|---:|---:|
| Held-out embedding model for each task | +0.289 (0.242 to 0.338) | +0.005 (−0.017 to 0.027) |
| Mean of gpt-oss-120b and Llama 3.3 70B | −0.170 (−0.275 to −0.059) | +0.116 (0.066 to 0.170) |
| Change from the first row to the second, paired by board and training seed | −0.459 (−0.568 to −0.348) | +0.111 (0.064 to 0.162) |

The second row contains the two planned tests. Both differences survive the Holm correction. The last row asks how much the advantage itself changed. We calculated its 95% intervals from paired differences before rounding. This comparison is exploratory. The embedding model gives an exact expectation under a fitted guessing rule. Each language model gives one reply per distinct prompt. The difference could reflect how readily a guesser keeps going, even if both agree on the best first word.

**What if a clue breaks the rules?** On 269 of the 375 boards all 24 choices, including the untrained choices, pass the stricter [word-form and compound check](diagnostics/legality.md). Here population minus self-play is −0.118 (−0.252 to +0.019) with GPT and Llama. A small advantage is still plausible. Population minus count-1 is +0.128 (0.070 to 0.193). This planned subset drops boards where any choice fails. It cannot tell us what the giver would choose if forced to find a legal replacement, or who wins a whole game.

**Replay.** Commit [`6f5ace4`](https://github.com/arclabs561/games/tree/6f5ace48aa29b4c693fdc3e281714b0f497480ec) contains the [C13 plan](https://github.com/arclabs561/games/blob/6f5ace48aa29b4c693fdc3e281714b0f497480ec/experiments/plans/C13.md), lists, run receipts and report. The old scorer added board words to short replies. We reproduced the old contrasts (−0.1483 and +0.1140) and both intervals before rescoring only named words. This changed 44 of 9,600 recorded turn outcomes for GPT and 227 of 9,600 for Llama. Several policies can share a reply. The same 25 incomplete boards dropped out of 400. We resampled boards together across policies and paired the five training seeds within each giver, 10,000 times with seed 0.

The [aggregate](c13-replay.json) records both sets of estimates and the input hashes. Reproduction requires the archived Git objects, the two private model run folders under `runs/c13` and the cached WordNet morphology archive. The replay makes no model calls.

```sh
uv run --group codenames python -m codenames.c13_replay --archive-repo /path/to/games --logs /path/to/runs/c13
```

## What was not recovered

The inspected C12 and C14 branch tips contain plans, runners and candidate files, but no final `c12.json` or `c14.json` result. They do not settle the full-prompt or larger-cap questions. The C10 reply replay (`1020cb1`) is already in the main history. The separate run archive supplied the [C11 Part B replies](c11.md#part-bs-items).
