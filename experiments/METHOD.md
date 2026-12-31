# Method shared by the plans

Each plan in `plans/` follows these rules. Where a plan departs from one, it says so and why.

## Before a run

- **The plan is merged first.** A plan is merged into `main` before any run that its results will come from. After that it is not edited. A change made later goes in a dated "Amendments" section at the end of the plan, with the reason, before the affected runs. The preregistration workshops at NeurIPS (preregister.science) use the same split: the protocol is fixed before the confirmatory experiments, and everything else is reported as exploratory.
- **Runs name a commit.** Every run records the full SHA it ran at (`hfrun.py` does this). Code changes after the plan is merged are allowed, but the plan names the module, the arguments and the outputs, and a run that changes them is an amendment.
- **Exploratory work is labeled.** Numbers already in a README, and pilots, are exploratory. They can motivate a plan but never count as its result. Seeds and boards already used for them are not reused for the confirmatory run.

## Design

- **One factor at a time.** Each comparison changes one thing: the training partners, the model, the split. Everything else stays fixed and is listed in the plan.
- **Paired designs and common random numbers.** Arms are compared on the same boards, deals, test turns and seeds. The difference is computed per unit (board, deal, turn or game) and then averaged, so the variance between units cancels. Bouthillier et al. (2021) recommend this pairing as the simplest way to gain power.
- **Seeds.** Seeds that pick the evaluation data (boards, deals) are separate from seeds that drive training. Evaluation seeds are the same for every arm. Training runs use at least five seeds where a run is cheap and at least three where it is not. One seed is not enough: Henderson et al. (2018) split ten runs of one configuration into two groups of five and found the two averages significantly different.
- **Held-out partners are the headline for coordination.** A giver or player is scored with partners it never trained with or tuned against. Its score with its own partner is reported too, but never as the main result. Hu et al. (2020) evaluate their agents by cross-play between runs that never trained together, and AH2AC2 (Dizdarević et al., 2025) scores agents against human proxies held behind an API.

## Analysis

- **One primary metric per question, fixed in advance**, with its test and its interval method. Where a plan has two primary hypotheses, both are tested with the Holm correction. Everything else is secondary and is reported without a significance claim.
- **Intervals.** 95% percentile bootstrap intervals with 10,000 resamples and a fixed resampling seed. The resampling unit is the unit that was sampled: games for human turns, which come in games, and boards or deals for simulated play. Where there are several tasks with a few seeds each, the bootstrap is stratified: seeds are resampled within each task, as Agarwal et al. (2021) do. They also recommend the interquartile mean over runs when runs are few, and a plan with five or more seeds per task reports it as a secondary metric. Proportions from independent trials use Wilson intervals, as the READMEs already do.
- **Test sets are used once.** A test set is evaluated once, with the configuration fixed in the plan. Choices such as temperatures, templates and learning rates are made on training or validation data. AH2AC2 enforces this with an evaluation key that can be used only once. Generated test data (boards, deals) is drawn fresh for the confirmatory run.

## Budgets and reporting

- **Costs are capped.** Each plan states its expected cost and a hard cap. Jobs set a timeout that enforces the cap. The total over all plans is more than $3, so each paid plan is approved separately before its runs.
- **Negative and null results are reported**, in the game's README, with the same detail as positive ones. A plan says in advance what will be reported if the result is null. A run that fails or is stopped is recorded with its reason, and no number is quoted from it.
- **Where results go.** Summaries with every quoted number go to the game's `results/`. Large or unpublishable artifacts go to the private dataset `arclabs561/games-runs`, as `README.md` describes.

## Sources

- R. Agarwal, M. Schwarzer, P. S. Castro, A. Courville, M. G. Bellemare, "Deep Reinforcement Learning at the Edge of the Statistical Precipice", NeurIPS 2021.
- X. Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021.
- P. Henderson, R. Islam, P. Bachman, J. Pineau, D. Precup, D. Meger, "Deep Reinforcement Learning that Matters", AAAI 2018.
- H. Hu, A. Lerer, A. Peysakhovich, J. Foerster, "'Other-Play' for Zero-Shot Coordination", ICML 2020.
- T. Dizdarević et al., "Ad-Hoc Human-AI Coordination Challenge", arXiv:2506.21490.
- The NeurIPS 2020 and 2021 pre-registration workshops, preregister.science.

## Amendments

### 2026-11-20: power, seeds, pinned providers, and model partners

A review of C4 to C10 and H2 found four gaps. Plans did not say what effect they could detect. C2, C7 and C8 trained three seeds per arm. Hosted calls did not record who served them. Results with model partners stood in for play with people without a check. Plans merged after this date follow the rules below. Plans merged before it keep their rules, but a rerun of any of them follows these, and its README says which numbers come from before the change.

- **Minimum detectable effect.** Each plan states the smallest effect its primary test can detect with 80% power at the two-sided 5% level, from the pilot's standard deviation of the paired differences. For n independent units that is (1.96 + 0.84) × sd / √n = 2.80 × sd / √n. When units come in clusters (turns in games, boards in seeds), sd is that of the cluster means and n the number of clusters. If the detectable effect is larger than the effect the plan calls worth finding, the plan adds units or says it is underpowered before the run. A null result is reported with its detectable effect.
- **Training seeds.** Five training seeds are the default for every arm, including GPU runs, wherever five fit in the approved cap. A plan with fewer says why, with the cost of five, and three remains the floor. With five or more seeds, the spread between seeds is reported beside the mean.
- **Pinned providers.** Hosted calls name one provider with the router's suffix (`model:provider`), which the router does not replace; the provider object alone is ignored (`codenames/results/llm-providers.md`). Every reply's serving provider, model id and response id are logged, a reply from another provider is sent again and counted, and the job saves the provider's listed quantization when it starts (`codenames/hosted.py`, `hanabi/hosted.py`). The plan runs `repeat_check` on at least 20 prompts at the start of validation and again at the start of test, and reports, per split, empty replies, replies cut off at the cap, and median latency. When these differ between validation and test, the test result is also reported on the units with no such reply, as exploratory.
- **Reply caps.** For a model that reasons before it answers, the pilot reports the share of replies that reached the token cap. Above 5%, the plan raises the cap or lowers the reasoning effort before the confirmatory run, or states that the cap is part of what is measured.
- **Model partners are a proxy.** A score with partners that are models (embedding guessers, other training seeds, language models) is a proxy for play with people. It becomes a headline only after a check with people (human turns, or games with human players) or with partners out of the family of every model the agent was trained, tuned or selected against: another architecture, training method and data source. Until then the README states the result as a proxy result and does not open with it.

### 2026-11-20, later: null results, reused test sets, and training seeds

A review of the results written under the rules above found three more gaps. Null intervals were written as ties ("level", "matches"), with no margin set in advance. One human test set was scored by four plans in turn, each designed after the scores of the ones before. Intervals for trained arms on human turns resampled games but not training seeds. The amendment above stays in force. These rules apply to every result reported from this date and to every plan not yet run, including the unrun plans that the amendment above exempts (C9, H3, and part B of C11).

- **Equivalence needs a margin.** A plan that wants to show that two arms do not differ states an equivalence margin δ, in the primary metric's units, before the run. A result is called a tie, "level", "the same" or "as good as" only when its whole 95% interval lies inside −δ to δ. Without a margin, or when the interval reaches past it, the text says "no detectable difference" and gives the interval, for example "no detectable difference (−0.04 to 0.03)", and may add which differences the interval excludes. The same holds for "no effect" and "does not predict".
- **Test sets are counted across plans.** "Used once" holds per plan, but a test set scored by several plans is reused even if each plan scores it once. The ledger below lists every confirmatory use of each test set, in order. A result on a set reports its use number beside the interval (for example "use 4 of C1's test turns"). A plan whose arms, teacher or target were chosen after seeing scores on a test set either scores on a fresh test set reserved before the plan is written (for human data, held-out players), or reports its result on the reused set as exploratory. Exploratory analyses of a test set are listed too, without a number of their own.
- **Training seeds are resampled.** For an arm with trained models, the interval resamples the training seeds within the arm together with the evaluation units (games, boards or deals), as C3's stratified bootstrap does. Arms that share seeds are resampled as pairs. When a plan's primary interval did not resample seeds, its note gives the interval with seeds resampled beside it. With three seeds this still understates the spread between seeds, so the note also reports that spread.

#### Ledger of test sets

| Test set | Use | Plan | What was scored |
|---|---:|---|---|
| Cultural Codes, C1's split by game: 551 turns in 68 games (`codenames/splits.json`) | 1 | C1 | untrained embedding guessers and linear maps |
| | 2 | C2 | LoRA on Qwen3-Embedding-0.6B |
| | 3 | C4 | hosted language models as guessers |
| | 4 | C8 | LoRA trained on a language model's labels; its teacher was chosen from use 3 |
| | exploratory | none | `heldout.py` (held-out players), `calibration.py` (calibration and agreement between people), [past replies as predictions](../codenames/results/c4.md#what-did-people-pick-last-time) |
| Cultural Codes, C1's exploratory split by guesser (705 turns) | exploratory | none | C1 maps and the same reply counts with a uniform fallback |

Every test game of this split shares a player with the training games ([c1.md](../codenames/results/c1.md)). A plan that scores human guesses after C8, such as C9, reserves a split by player first.

#### Pokémon evaluation records

These entries distinguish reusing a field of teams from reusing the
opponents and luck that score them. The linked studies give the seeds
and units. Each P number has its own schedule unless noted.

| Source | Use | Result |
|---|---|---|
| P98 finalists | Fresh individual battles with three players | [P100](../pokemon/results/p100.md) |
| P101 final schedules | Partly exercised before an interruption, then replayed from scratch on the same seeds | [P101 exploratory rerun](../pokemon/results/p101.md) |
| P101 practice populations | Fresh, separate opponents for individual changes and joint changes | [P102](../pokemon/results/p102.md) and [P106](../pokemon/results/p106.md) |
| Fresh populations and schedules | One paired comparison per study | [P103](../pokemon/results/p103.md), [P104](../pokemon/results/p104.md) and [P108](../pokemon/results/p108.md) |
| P101 donor pairs | Enumeration without battles followed by fresh practice and test schedules | [P105](../pokemon/results/p105.md) and [P107](../pokemon/results/p107.md) |
| P107 final schedules | Exploratory reuse after correcting duplicate positions in ties | [Unique-team replay](../pokemon/results/p107-unique.md) |
| P106 outcome records | Two complementary splits by luck within each matchup, analyzed together as one exploratory replay | [P113](../pokemon/results/p113.md) |
| P114 edit pools and proposal draws | Fresh paired schedules to compare sampling with ranking after inspecting P114. Exploratory, same underlying teams. | [P117](../pokemon/results/p117.md) |
| P106 paired IV edits | Freeze 20 earlier matchups to guide edits in 76 other cases. Reuse recorded luck and average repeated starts within each case. | [P118](../pokemon/results/p118.md) |
| Separate new schedules per study | Local edits, EV optimization, categorical proposals, battle rules and archive retention. P112 and P115 draw teams from P101. P114 trains on historical P101 practice records. | [P111](../pokemon/results/p111.md), [P112](../pokemon/results/p112.md), [P114](../pokemon/results/p114.md), [P115](../pokemon/results/p115.md), [P116](../pokemon/results/p116.md) |

