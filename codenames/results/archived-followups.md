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

## C13: a count-1 comparison exists, but its scorer padded replies

Commit [`6f5ace4`](https://github.com/arclabs561/games/tree/6f5ace48aa29b4c693fdc3e281714b0f497480ec) contains the [C13 plan](https://github.com/arclabs561/games/blob/6f5ace48aa29b4c693fdc3e281714b0f497480ec/experiments/plans/C13.md), lists, run receipts and report. It compared C3's self-play and population policies with count-1 on fresh boards under GPT and Llama. Its historical result on 375 complete boards was population minus self-play −0.1483 (−0.2584 to −0.0349), and population minus count-1 +0.1140 (0.0647 to 0.1680).

These are **historical padded scores**, not corrected conclusions. At that commit, `c11.cell` passes the entire padded ranking to `play_turn`; C13 uses that scorer. Recover and replay the original replies before interpreting either contrast. Its primary analysis also retained the original clue filter; a matched strict-legal comparison and whole-game losses/turns remain distinct questions. Do not repeat the paid run merely because its branch was overlooked.

## What was not recovered

The inspected C12 and C14 branch tips contain plans, runners and candidate files, but no final `c12.json` or `c14.json` result. They do not settle the full-prompt or larger-cap questions. The C10 reply replay (`1020cb1`) is already in the main history; a separate branch is not a second experiment. The inspected follow-ups supply no original Part B replies, so [the pilot's identification bounds](c11.md#part-bs-items) remain necessary.
