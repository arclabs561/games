# Notes on the Codenames experiments

The [study](../README.md) asks two different questions. For the first, we have guesses from people. For the second, we score clues with computer partners. [METHOD.md](../../experiments/METHOD.md) explains the limits of that comparison.

## Can we predict a person's guess?

- [Word vectors and linear maps on the published split](guessers.md) (exploratory)
- [What leaks across the split and what changes when we hold out whole games](c1.md) · [Plan C1](../../experiments/plans/C1.md)
- [Probability calibration and agreement between two people](guesser-calibration.md) (exploratory)
- [LoRA fine-tuning on human guesses](c2.md) · [Plan C2](../../experiments/plans/C2.md)
- [Hosted language models as guessers and clue givers](c4.md) · [Plan C4](../../experiments/plans/C4.md)
- [Adding a model's labels to human turns](c8.md) · [Plan C8](../../experiments/plans/C8.md)

## Will a clue work with a different partner?

- [Swapping partners and playing whole games against the bots of Kim et al.](crossplay.md) (exploratory)
- [Training with several partners](c3.md) · [Plan C3](../../experiments/plans/C3.md). The cautious rule in this note was an exploratory check.
- [Choosing among 120 legal actions](c6.md) · [Plan C6](../../experiments/plans/C6.md)
- [Training a small language model with GRPO](c7.md) · [Plan C7](../../experiments/plans/C7.md)
- [Using a language model to anticipate the guesses](c10.md) · [Plan C10](../../experiments/plans/C10.md)
- [Testing the population pick with language models](c11.md), including the 40 pilot boards · [Plan C11](../../experiments/plans/C11.md), parts A and B (model scores only)
- [Replay with two new guessers and changes to individual boards](archived-followups.md) · Archived plans C13 and C15
- [Playing against the AI competition's word-vector bots](bench.md) (exploratory)

## How to check a turn

- [Exact odds and the best count](mathematics.md) · [Single-peak proof](single-peak.md)
- [Case files and disagreements](diagnostics/) · [Clues derived from board words](diagnostics/legality.md) (exploratory)
- [Which provider served a call and how to pin one](llm-providers.md) (exploratory)

## How a guesser is modeled

A fixed similarity ranking always picks the same word for a given board and clue. To model variation in human guesses, a **Luce guesser** instead picks a word with probability proportional to exp(similarity / τ) among the words still unpicked. The temperature τ is fitted to the human guesses in the Cultural Codes train split, and the template (below) to the val split. For the association-count guesser the weight of a word is its count plus ε, with ε = 0.1 fitted the same way. That guesser answers only clues that are EAT cues; for other clues it picks at random.

## Reproduction checks

- The tests check the exact turn odds of `luce.py` against a sum over every ordered sequence of picks and against 100,000 simulated turns. They check the bootstrap over games against an exact enumeration of every resample of three and four games (`stats.py`, and `c7.interval` for C7).
- `python -m codenames.split --check` rebuilds the split by game from the download and compares it with `splits.json`.
- One C3 run, repeated off the runner, chose the same actions on every board, with values within 1.4e-5 of the runner's. Vectors computed from an empty cache reproduce every best-template number of [guessers.md](guessers.md) and every number of C1. `calibrate.json` and `senses.json` were regenerated from such vectors on 2026-11-20, after five cells off the best templates had moved by 0.3 to 2.3 points. A test checks that `cautious.py` writes the committed `c3-cautious.json`.
- Summaries copied from the private run store are checked against SHA-256 digests. Experiments C1 to C11 follow plans in `experiments/plans/`, merged before their runs.
CI runs the tests. Runs that need models, GPUs or paid calls do not run in CI.

## What was computed where

- **Vectors for potion, wordllama, granite, bge; every table in the README and these notes; training and policy gradient, except plan C3** — a machine with 2 CPUs shared with other jobs.

- **Plan C3's 70 policy-gradient runs (`c3.py`)** — GitHub-hosted runners (CPU), workflow on `compute/codenames-c3`; analyzed on the 2-CPU machine.

- **Vectors for Qwen3-Embedding-0.6B, harrier-oss-v1-270m, harrier-oss-v1-0.6b, EmbeddingGemma 2** — GitHub-hosted runner (CPU); vectors on the branch `outputs/codenames-embed`.

- **LoRA fine-tuning (`lora.py`)** — Hugging Face Jobs, `a10g-small`, through `experiments/hfrun.py`.

- **The teacher's labels for C8 (`distill.py`)** — Hugging Face Jobs, `cpu-basic`, through `experiments/hfrun.py`, calling Inference Providers; analyzed on the 2-CPU machine (`c8.py`).

- **C7: tables, the feature policy and the scoring (`c7.py`)** — the 2-CPU machine.

- **C7: GRPO of Qwen3.5-2B (`rlvr.py`)** — Hugging Face Jobs, `l40sx1`, through `experiments/hfrun.py`.

- **Language-model players (`llm.py`, `hosted.py`, `c4.py`)** — Hugging Face Jobs, `cpu-basic`, through `experiments/hfrun.py`, calling Inference Providers; scored on the 2-CPU machine (`c4score.py`).

- **Language models choosing among legal clues (`rerank.py`)** — Hugging Face Jobs, `cpu-basic`, calling Inference Providers; action lists and scoring on the 2-CPU machine (`actions.py`, `c6score.py`).

- **A language model as the listener (`listen.py`)** — Hugging Face Jobs, `cpu-basic`, calling Inference Providers; lists, the fit of T and scoring on the 2-CPU machine (`c10score.py`).

- **Vectors for the 15 clue words of the language models that had none** — GitHub-hosted runner (vectors on `outputs/codenames-embed`) for the four Hugging Face models; the 2-CPU machine for the other four.

## Models

- **potion-base-8M** has 256 dimensions. Static table distilled from bge-base-en-v1.5. MIT. Vectors computed locally, by `embed.py`.

- **wordllama l2_supercat** has 256 dimensions. Static table trained from LLM token embeddings. MIT. Vectors computed locally, by `embed.py`.

- **granite-embedding-small-english-r2** has 384 dimensions. ModernBERT encoder, 48M parameters, int8. Apache 2.0. Vectors computed locally, by `embed.py`.

- **bge-small-en-v1.5** has 384 dimensions. BERT encoder, 33M parameters, int8. MIT. Vectors computed locally, by `embed.py`.

- **Qwen3-Embedding-0.6B** has 1024 dimensions. Decoder. Apache 2.0. Vectors computed GitHub-hosted runner.

- **harrier-oss-v1-270m** has 640 dimensions. Decoder, last-token pooling. MIT. Vectors computed GitHub-hosted runner.

- **harrier-oss-v1-0.6b** has 1024 dimensions. Decoder, last-token pooling. MIT. Vectors computed GitHub-hosted runner.

- **EmbeddingGemma 2** has 768 dimensions. Multimodal embedding model, 744M parameters in all. Apache 2.0. Vectors computed GitHub-hosted runner.

## Human data

- **Cultural Codes (Shaikh et al. 2023)** — 6,088 Codenames Duet guesses with clue and board (the rows that parse); train, val and test splits as published. None in the repository; the paper says CC BY-SA 4.0 is planned. Committed data — no; `fetch.py` downloads it.

- **Edinburgh Associative Thesaurus** — about 100 people's first responses to each of 8,400 cues, collected 1968–1971. UK Open Government Licence, as stated by the JSON port used; the original site is gone, so this was not checked at the source. Committed data — no; downloaded.

- **Small World of Words, SWOW-EN18** — 3 million responses to 12,000 cues. CC BY-NC-ND 3.0. Committed data — no; manual download, loader only.

- **USF free association norms** — 72,000 cue-response pairs. Copyright of the authors, no license stated. Committed data — no; manual download.

Only the first two are used in the numbers above. The Cultural Codes files carry no game or player ids. [c1.md](c1.md) rebuilds both and finds that the published split puts the turns of 165 of its 794 games in more than one file. [guessers.md](guessers.md) and [crossplay.md](crossplay.md) use the files as published; [c1.md](c1.md) repeats the guessing results on a split by game. A fixed fifth of EAT cues, chosen by hash (`norms.held_out`), is never used for training.

## Board and clue words

The official word lists belong to Czech Games Edition and are not committed here. `bench_data.py` downloads the AI competition framework's copy to rebuild the framework's published boards ([bench.md](bench.md)); no file here records those words, and no other result uses them. `words.txt` holds 400 board words chosen by `make_words.py` from Princeton WordNet 3.0. A board word is a lowercase noun of 3 to 9 letters, with at least two noun senses, whose most common sense names a thing (an animal, artifact, food, person, place, plant or substance). Its Zipf frequency in wordfreq must lie between 3.6 and 5.6, and WordNet's sense-tagged corpus must tag it as a noun at least as often as a verb or adjective. The 400 most frequent such words are kept, after removing plurals and other inflections and a short list of words that would be out of place on a family board (the list is in the script). WordNet 3.0 may be copied and modified under the Princeton license, whose notice must appear on copies; `fetch.py` downloads it with that notice, and [WORDNET-LICENSE](../WORDNET-LICENSE) carries it beside `words.txt`.

Clues come from the 12,000 most frequent words in wordfreq (version 3.1.1) that are lowercase, alphabetic, at least three letters long and in WordNet. wordfreq's code is under the Apache 2.0 license and its data under CC BY-SA 4.0. It is used as a package, and no frequency data is committed. A rarity penalty, 0.1 × max(0, 3.5 − Zipf frequency), keeps the giver to words people know.

## Where the model vectors came from

The licenses and sizes were read from each model card through the Hugging Face Hub API. The 2-CPU machine that ran most of this study could not reach huggingface.co. The first four models come from packages on npm and PyPI that redistribute the weights under their licenses, pinned by SHA-256 in `fetch.py`. The potion table comes from `@jigyasudham/veto-model`, an int8 repack whose shipped test vectors record a cosine error of at most 6.13e-5 against the original float32 weights. The wordllama table is inside the `wordllama` wheel. The granite files are the int8 export by onnx-community, shipped in `isorite-model-granite`; both have the sizes listed on the Hub. bge comes from `impro-plugin-semantic-mute-model`. The Hugging Face models ran on a GitHub-hosted runner (CPU) on 2026-11-18, with the latest sentence-transformers and torch, through a workflow on the branch `compute/codenames-embed`; the vectors are kept on the branch `outputs/codenames-embed`. `compute/codenames-embed.yml` is a copy of that workflow. Each vector file is 11 to 25 MB, too large for this folder. To use them, copy `codenames/vectors/` from that branch, or rerun `embed.py` with `--model <id>` on a machine that can reach the Hub. EmbeddingGemma 2 also needs torchvision and Pillow, even for text.

GloVe and fastText could not be downloaded on that machine, so the static baselines are potion and wordllama.

## Open questions

See the [current questions](../README.md#open-questions). One earlier question has an answer. Once raising the count hurts, can raising it again help? [For a fixed Luce guesser it cannot. Averaging two guessers can reverse the answer.](single-peak.md)

## Cache checks

Every `fetch` checks cached bytes before returning them. Raw files must match their pinned SHA-256 hashes. For ZIP and tar sources, it retains the download as `.source.zip` or `.source.tgz`, checks its pinned hash and compares each extracted file with the archive. This adds the compressed downloads to the cache. An older cache containing only extracted files downloads its source once for this check. Valid caches then work offline. A mismatch stops with the affected path and leaves the existing files in place.


## Every command

The package's third-party packages are the `codenames` dependency group (huggingface-hub, numpy, onnxruntime, tokenizers, wordfreq). Times are from one run on a machine with two CPUs shared with other jobs; under heavy load they can be twice as long. The Hugging Face models' vectors are not computed here: copy them from the branch `outputs/codenames-embed` first (the README's Usage shows how), or `study calibrate` stops.

```bash
uv run python -m codenames.fetch all              # models and data, about 100 MB (20 s)
uv run python -m codenames.make_words             # rewrites words.txt
uv run python -m codenames.embed --model granite --template bare query   # vectors (1 to 9 min each); calibrate also makes any that are missing
uv run python -m codenames.study calibrate        # guessers.md, published split (7 min from an empty cache, seconds after)
uv run python -m codenames.study crossplay        # crossplay.md, cost of a different guesser (25 min)
uv run python -m codenames.study games            # crossplay.md, whole games (60 min)
uv run python -m codenames.study peaks            # the single-peak check (3 min)
uv run python -m codenames.study report           # prints the tables
uv run python -m codenames.senses                 # senses (1 min)
uv run python -m codenames.train --model potion   # guessers.md, linear maps (2 min)
uv run python -m codenames.split --check          # rebuild games and players, compare with splits.json
uv run python -m codenames.c1                     # split by game, the plan's run (2 min)
uv run python -m codenames.heldout                # split by game and player, exploratory (5 min)
uv run python -m codenames.c2                     # LoRA results from results/c2-runs/ (1 min)
uv run python -m codenames.c8 --giver             # C8 results from results/c8-runs/ (1 min; --giver needs the vectors)
uv run python -m codenames.rl --giver potion --held-out bge  # prints JSON; no result file
uv run python -m codenames.c3 --slice 0 --out OUT     # plan C3: one of its 70 runs (1 to 2 min)
uv run python -m codenames.c3 --runs runs/C3/44547011858-1 --out codenames/results/c3.json   # from compute/codenames-c3
uv run python -m codenames.cautious run           # the count-1 rule on C3's boards (needs all eight models' vectors)
uv run python -m codenames.cautious analyze       # its comparison with c3.json, from the committed values (seconds)
uv run python -m codenames.c7 table --steps 300 --out DIR          # C7 tables (7 min)
uv run python -m codenames.c7 feature --data DIR --seed 1 --out OUT  # C7 arm 2 (1 s)
# C7 arm 1, inside a Hugging Face Job on an L40S (group codenames-gpu); --tiny runs it on a CPU:
uv run --group codenames-gpu python -m codenames.rlvr --seed 1 --steps 300 --batch 64 --eval test --stop-flat 20 --min-steps 100 --stop-after 60 --table URL --table-sha256 SHA --out OUT
uv run python -m codenames.c7 score --data DIR --runs codenames/results/c7-runs --out codenames/results/c7.json   # 1 min
uv run --with sentence-transformers python -m codenames.embed --model Qwen/Qwen3-Embedding-0.6B
# C4, inside a Hugging Face Job (needs HF_TOKEN), then scored here:
uv run python -m codenames.c4 guess --models all --split val --cap 0.6 --out OUT
uv run python -m codenames.c4 give --models all --seed 4005 4004 0 --n 50 200 200 --cap 0.4 --out OUT
uv run python -m codenames.c4 crossguess --models all --seed 4004 --clues codenames/results/c4-clues-4004.txt --cap 0.3 --out OUT
uv run python -m codenames.c4 score --clues clues.txt --guesses guesses.txt --crossguess crossguess.txt --out codenames/results/c4.json   # 15 min
# C8, inside Hugging Face Jobs (needs HF_TOKEN):
uv run python -m codenames.distill label --cap 2.5 --workers 64 --stop-after 210 --out OUT   # 2.4 h
uv run --group codenames-gpu python -m codenames.lora --scheme game --sources cultural+teacher --lr 3e-4 --seed 1 --teacher runs/c8/label/teacher.jsonl --evaluate test --out-dir OUT
# C6: the action lists here, the choices in a Hugging Face Job, the scores here:
uv run python -m codenames.actions --seed 6999 6005 6004 --n 5 50 200 --out codenames/results/c6-actions.txt   # 15 s
uv run python -m codenames.rerank choose --models all --seed 6005 --n 50 --repeat 20 --cap 0.2 --out OUT
uv run python -m codenames.rerank choose --models all --seed 6004 --n 200 --cap 0.5 --out OUT
uv run python -m codenames.rerank score --out codenames/results/c6.json   # 1 min, also writes c6-boards.json
uv run python -m codenames.rerank picks --models qwen3.8-27b --seed 6004 --out codenames/results/c6-picks-6004.txt
uv run python -m codenames.rerank crossguess --models gpt-oss-120b --clues codenames/results/c6-picks-6004.txt --seed 6004 --cap 0.15 --out OUT
# C10: the lists and the fit here, the listener in Hugging Face Jobs, the scores here:
uv run python -m codenames.actions --seed 9999 9005 9004 --n 5 100 300 --out codenames/results/c10-actions.txt
uv run python -m codenames.listen lists --seed 9999 9005 9004 --n 5 100 300 --out codenames/results/c10-listen.txt   # 1 min
uv run python -m codenames.listen prefixes --out OUT        # in a job: C4's replies, read with the tail rule
uv run python -m codenames.listen fit --replies codenames/results/c10-c4-val-prefixes.txt --out codenames/results/c10-listener.json
uv run python -m codenames.listen listen --seed 9005 --boards 0-50 --k 20 --repeat 10 --cap 0.15 --out OUT
uv run python -m codenames.listen select --out codenames/results/c10-val.json   # 20 s
uv run python -m codenames.listen listen --seed 9004 --boards 0-50 --k 10 --cap 0.10 --out OUT
uv run python -m codenames.listen speak --seed 9004 --n 300 --k 10 --cap 0.05 --out OUT
uv run python -m codenames.listen picks --out codenames/results/c10-picks-9004.txt
uv run python -m codenames.rerank crossguess --models llama-3.3-70b,deepseek-v3.2 --clues codenames/results/c10-picks-9004.txt --seed 9004 --distinct --cap 0.30 --out OUT
uv run python -m codenames.listen score --out codenames/results/c10.json   # 1 min
```

## Related work, in full

- Summerville et al. (2019) set up the Codenames AI competition. Kim et al. (2019) compared word2vec and GloVe codemasters with word2vec, GloVe and WordNet guessers in it; they left the WordNet codemasters out of their tournament as too slow and their clues too hard to interpret. They found that twin pairs always win and mixed pairs often lose. Here the twin wins hold by construction of the threshold giver, and the drop for mixed pairs is reproduced with current models ([crossplay.md](crossplay.md)).
- Jaramillo et al. (2020) added transformer and TF-IDF bots and found the same drop for mixed pairs.
- Koyyalagunta et al. (2021) generate clues from BabelNet and from several embeddings, with a frequency term to avoid obscure clues, and evaluate them with people.
- Archibald and Brosnahan (2024) build a giver that adapts to its teammate. Bills, Archibald and Blaylock (AAAI 2025) infer the partner's embedding by Bayesian updating over a set of models; the ensemble giver above is the version without updating.
- Shaikh et al. (2023) collected Cultural Codes. White, Pandey and Pan (2024) trained a linear map on GloVe from it and added pragmatic reasoning.
- Stephenson, Sidji and Ronval (2024) use Codenames as a benchmark for LLMs, as do Hakimov, Pfennigschmidt and Schlangen (2025). Stephenson et al. report that language-model agents work with a wider range of teammates than word-vector agents. Their teammates were other language models, and word-vector and language-model agents were never on one team, so their result and C4's (language-model givers scored by embedding guessers) do not test the same pairing. Deshpande et al. (2026) train Qwen3 models on Codenames with reinforcement learning from verifiable rewards, with a frozen guesser as judge. Their game has no neutral words or assassin, so C3's use of their clue reward is a test of transfer to this game, not a replication.
- Hu et al. (2020), "Other-Play", show that agents trained only with themselves form conventions that strangers do not share. The nearer design to C3, training against a population and testing with held-out partners, is Fictitious Co-Play (Strouse et al., NeurIPS 2021).
- Agarwal et al. (2021), "Deep Reinforcement Learning at the Edge of the Statistical Precipice" (NeurIPS), recommend stratified bootstrap intervals, the interquartile mean and the probability of improvement when runs are few; plan C3 uses all three.

## Files, in detail

| File | What |
|---|---|
| `game.py` | rules, boards, the game loop |
| `luce.py` | exact turn odds, the best count |
| `players.py` | spaces, givers (threshold, expected, ensemble), guessers |
| `words.py`, `make_words.py`, `words.txt` | board words, clue words, the clue rule |
| `embed.py` | the models, templates and the vector cache |
| `fetch.py` | downloads, pinned by SHA-256 |
| `norms.py` | EAT, SWOW, Cultural Codes |
| `evaluate.py`, `senses.py` | scoring guessers on human guesses ([guessers.md](guessers.md)) |
| `study.py` | calibration, cross-play and whole games, and the tables ([guessers.md](guessers.md), [crossplay.md](crossplay.md)) |
| `train.py` | linear maps on human data ([guessers.md](guessers.md)) |
| `lora.py`, `c2.py` | LoRA fine-tuning: the GPU job, its scoring, and the analysis |
| `split.py`, `splits.json` | games and players rebuilt from Cultural Codes, and the splits by game and by player |
| `stats.py` | the bootstrap over games, Kendall's τ |
| `c1.py`, `heldout.py` | human guesses split by game: the plan's run, and the exploratory one |
| `rl.py` | the policy-gradient giver ([c3.md](c3.md)) |
| `c3.py` | plan C3 across seeds and held-out guessers: the runs and their analysis |
| `cautious.py` | the count-1 rule with no training, against C3's policies (exploratory) |
| `actions.py` | the 120 legal actions an embedding giver proposes on a board (C6 and C7) |
| `rerank.py`, `c6score.py` | C6: language models choosing among those actions, and the scoring |
| `rlvr.py`, `c7.py` | C7: the GRPO job, its tables, the feature policy on the same candidates, and the analysis |
| `listen.py`, `c10score.py` | C10: a language model as the listener inside the giver, and the scoring |
| `llm.py` | language-model players: prompts and parsing |
| `hosted.py` | calls to Inference Providers, with retries, a cost meter and a log of every call |
| `c4.py`, `c4score.py` | experiment C4: the jobs that call the models, and the scoring |
| `distill.py`, `c8.py` | experiment C8: the teacher's labels on resampled boards, and the analysis |
| `results/*.json` | every number above, with seeds and settings |
| `compute/codenames-embed.yml` | a copy of the workflow that computed the Hugging Face vectors |
| `legality.py` | forms and compounds checked against the printed clue rule |
| `calibration.py` | probabilities of human picks and agreement between people |
| `c11.py`, `human_pilot.py` | C11 lists and guesses, and the page for the pilot with people |
| `bench.py`, `bench_data.py`, `bench_play.py` | replaying and playing the competition framework's bots |
| `diagnose.py`, `diagnose_c3.py`, `diagnose_records.py` | per-board records, cases and legality checks |
| `figures.py`, `figures/` | figures and their reproducible producers |
