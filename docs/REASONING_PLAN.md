# Why the model fails the 53 tasks, and the plan to fix it

Everything under *Measured* was run on `procai_v3.pt` (no training involved). *Plan* ran
2026-11-02; the results are below.

## Measured

| test | result | what it says |
|---|---|---|
| honest score (`eval_reason.py`, FIRST) | **15/53** (18 substring, 17 word-boundary) | the first thing written must be the answer; echoing the question or listing numbers earns nothing |
| rank the right answer among alternatives (`scripts/diagnose.py`) | 31/53 | most answers are *known*; greedy decoding does not write them |
| few-shot prefix (3 solved examples) | 13/53, worse | the model is not a usable in-context learner at 93M |
| arithmetic, held-out slice (`scripts/eval_arith.py`) | **9/400 (2 %)** | no computation at all; it copies the question (`53 + 93 = ...`) |
| number tokenization | `125 -> ' 1','25'`, `144 -> ' 14','4'`, `84721 -> ' 8','47','21'` | place value is not aligned between numbers |

Where the 53 fail (`logs/diagnose_v3.txt`, `logs/diagnose_ranking_fails.txt`):

* **14 arithmetic tasks** - gold is ranked 4th to 11th of 13 even when the model only has to
  choose. There is nothing to elicit; an algorithm has to be learned.
* **Recall / sequences** (`third item -> lanterns`, `100, 90, 80, -> 80`) - procedure errors,
  learnable.
* **Paris, Jupiter, Au, "Ice is cold"** - a knowledge limit of 93M parameters. Teaching them
  would mean training on the test, so they stay what they are.

So the ceiling without any new knowledge is about the 31/53 ranking score plus whatever
arithmetic is genuinely learned; it is not 53/53, and I would not claim it.

## Research (what the literature says)

* Plain "a + b = c" is the *hard* format for small transformers; writing the answer
  least-significant digit first, or adding a step-by-step scratchpad, cuts the samples needed by
  a large factor, and balancing examples by carry count helps
  ([Lee et al., Teaching Arithmetic to Small Transformers](https://arxiv.org/pdf/2307.03381)).
  Reversed output cannot be used here (the eval needs `42`, not `24`), a scratchpad does not fit
  the 12-token budget of the eval. Both are options for a separate, longer-budget "show your
  work" mode.
* Number tokenization matters more than size: single-digit tokens beat other schemes in a
  controlled comparison, and right-to-left grouping beats left-to-right when digits are chunked
  ([Hugging Face number-tokenization study](https://huggingface.co/spaces/huggingface/number-tokenization-blog/raw/main/index.html),
  [Singh & Strouse](https://www.arxiv.org/abs/2402.14903?context=cs)). That is the tokenizer in
  `checkpoints/bpe_v3_12000_digits.json`.
* Digit-position embeddings (Abacus) make addition generalise to far longer numbers
  ([McLeish et al.](https://arxiv.org/pdf/2405.17399)). Not needed for 1-3 digit operands, and it
  would change the architecture; the held-out `add4` tier tells whether length generalisation is
  a problem at all.
* Fixed-state recurrences are weak at copying and state tracking
  ([Mamba copy / CoT limits](https://preview.aclanthology.org/setup/2025.emnlp-main.634),
  [Fixed-Point RNNs](https://arxiv.org/pdf/2503.10799)). ProcAI's two attention layers are what
  carry recall; carry chains in long additions are the place a recurrence would hurt.

## Plan (as run on 2026-11-02; results below)

1. Digit-split tokenizer (built) + 70 % replay of the original corpus, re-tokenized the same way, so the
   model keeps its language skills while it learns one number convention.
2. 30 % synthetic tasks (`scripts/make_synth.py`, 2.4M examples): arithmetic across ranges, order of
   operations, two-step word problems, sequences, recall, short facts. The 53 eval tasks are the test set:
   no generated example contains any of them, and ~10 % of every arithmetic space is held out of training.
3. Judge by `eval_reason.py` FIRST (the 53), `eval_arith.py` (held-out, computes vs memorises) and the
   held-out loss on the digit-tokenized corpus (forgetting).

```bash
scripts/overnight.sh      # builds data, trains to checkpoints/procai_v3_night.pt, never touches procai_v3.pt
scripts/night_watch.sh    # scores the 53 tasks every 1000 steps into logs/night_eval.txt
```

Honest expectations, to be checked against the run and not promised:

| tier | expectation |
|---|---|
| 2-digit add / subtract, times tables | likely high; small spaces, regular digits |
| 3-digit add / subtract, exact division, 3-term sums | partial; carry chains |
| order of operations, two-step word problems | hard in one forward pass; low to moderate |
| 4-digit addition (never trained) | probably near 0; would need scratchpad or position embeddings |
| Paris / Jupiter / Au / "Ice is cold" | unchanged; knowledge, not format |

If the held-out tiers stay near zero while the 53 rise, the gain is format, not arithmetic, and the
report will say so.

## Decisions for the owner (both made 2026-11-02)

* ~~Run `scripts/overnight.sh`~~ done - ran, plus stages 2-4 (results below).
* A "show your work" mode with a scratchpad is still open (needs a longer generation budget than the eval's 12 tokens).

## Results (2026-11-02)

Two continuation runs from `procai_v3.pt` (step 120000), digit-split tokenizer, 70/30 and 40/60 replay /
synthetic mix. Logs: `logs/night_train.log`, `logs/stage2_train.log`; per-checkpoint reports
`logs/results_night.txt`, `logs/results_stage2.txt`.

| | base v3 | night (126.5k) | stage 2 (129.5k) |
|---|---|---|---|
| 53 tasks, substring (the old score) | 18 | **30** | **30** |
| 53 tasks, word-boundary | 17 | 30 | 30 |
| 53 tasks, **FIRST** (first thing written is the answer) | 15 | **28** | **27** |
| held-out arithmetic, in-range tiers (400 problems) | 9 (2 %) | 123 (31 %) | **181 (45 %)** |
| loss on digit-free val text | **2.234** | 2.265 | 2.275 |

Held-out arithmetic by tier (40 problems each, hash-held-out slice never generated for training):

| tier | base | night | stage 2 |
|---|---|---|---|
| 2-digit add / subtract | 1 / 1 | 18 / 14 | 24 / 31 |
| 3-digit add / subtract | 0 / 0 | 9 / 8 | 11 / 15 |
| times <=12 / <=25 | 0 / 0 | 19 / 7 | 19 / 6 |
| exact division | 0 | 7 | 7 |
| 3-term sum | 0 | 8 | 18 |
| order of operations | 7 | 12 | 11 |
| two-step word problem | 0 | 21 | **39** |
| 4-digit add (never trained) | 0 | 0 | 1 |

What this says, without rounding up:

* **The format problem is solved.** FIRST reached 28 by the end of the night run (per-checkpoint FIRST was not logged) and stayed there; a model
  that "knew but did not say" now says it. That is most of the 53-task gain, and it is the part that does not
  need arithmetic ability.
* **Arithmetic is partly learned, not mastered.** Small numbers and two-step word problems are now mostly right
  (39/40 where the operands are <= 30), but plain 2-digit addition is 60 % and anything with a long carry chain
  or a larger product is 15-40 %. 4-digit addition is 1/40: there is no length generalisation, so what exists is
  a learned procedure for short numbers, not a general addition algorithm.
* **Stage 2 doubled down on numbers and the 53 did not move** (30 -> 30, FIRST 28 -> 27, inside the noise
  of a 53-item test). The 53 tasks that still fail are the ones above: `100 - 37`, `12 times 8`,
  `9 times 7`, `200 - 75` (answers are close but wrong digit-wise), the knowledge items (Paris, Jupiter, Au,
  "Ice is cold") and a few recall slips. `scripts/diagnose.py` predicted the knowledge ones are a parameter limit.
* **Forgetting is small but real.** On digit-free text (tokenized identically by both tokenizers, so every
  checkpoint reads the same ids) the loss rises 2.234 -> 2.265 (night) -> 2.275 (stage 2), i.e. about 3-4 %
  in perplexity. The first report claimed "no forgetting" by comparing 2.110 with 2.111; those were two
  different validation sets and the claim was wrong. `scripts/eval_numberless.py` is the valid check.

### Correction to the expectations table above

"likely high" for 2-digit add / subtract and times tables was too optimistic: after 6,500 steps
2-digit add / subtract were 45 / 35 % and times <=12 48 %; after 9,500 steps 60-78 %.
The prediction for 4-digit addition (near 0) was right.

### Stage 3: loss on the answer only (2026-11-02, 5,000 steps from stage 2)

Change: in the synthetic rows the question tokens are context only (stored as `-(id+1)`, masked in
`train_torch.micro_loss`), so the gradient comes from the answer digits instead of from predicting random
operands. 80 % synthetic rows, 20 % replay, fresh seed. Everything else as stage 2.

| | base | night | stage 2 | **stage 3** |
|---|---|---|---|---|
| 53 tasks, substring | 18 | 30 | 30 | **36** |
| 53 tasks, word-boundary | 17 | 30 | 30 | **36** |
| 53 tasks, FIRST | 15 | 28 | 27 | **34** |
| held-out arithmetic (400) | 9 (2 %) | 123 (31 %) | 181 (45 %) | **252 (63 %)** |
| loss on digit-free text | 2.234 | 2.265 | 2.275 | 2.283 |

| held-out tier (of 40) | stage 2 | stage 3 |
|---|---|---|
| add / sub, 2 digits | 24 / 31 | 27 / 35 |
| add / sub, 3 digits | 11 / 15 | **27 / 29** |
| times <=12 / <=25 | 19 / 6 | 28 / 10 |
| exact division | 7 | 12 |
| 3-term sum | 18 | 23 |
| order of operations | 11 | 22 |
| two-step word problem | 39 | 39 |
| 4-digit add (never trained) | 1 | 1 |

What it says:

* **The masked loss was the largest single lever of the whole exercise** (held-out +18 points in 5,000
  steps, versus +14 for the previous 3,000 steps without it): 3-digit addition went 11 -> 27 of 40, order of
  operations 11 -> 22. The model's problem was less capacity than a diluted training signal.
* **It computes short numbers, and only short ones.** 2-3 digit add / subtract are 68-88 %, but products
  above 12x12 are 25 %, division 30 %, and 4-digit addition stays at 1/40. There is no length
  generalisation, so this is a learned procedure for the sizes it was trained on, not "arithmetic" in general.
* **Cost: forgetting rose again** (digit-free loss +0.049 vs base, ~5 % perplexity). Replay was only 20 % of
  rows this time.
* **The 19 tasks of the 53 that still fail** (`logs/stage3_failures.txt`): 5 arithmetic (`100 - 37 -> 6`,
  `9 times 7 -> 71`, `144 / 12 -> 14`, two word problems), 6 facts the model does not know (Paris, Jupiter, Au,
  Mercury, oxygen, "12 months" -> 24), 3 sequences (Fibonacci, `100, 90, 80,`, the rainbow), 4 commonsense
  completions (`Fire is`, `Ice is`, `A bird can`, `library`) and one near miss (`lantern` for `lanterns`).
  The commonsense items got *worse* from the night run: the synthetic mix of stages 2-3 gave the format-keeping
  families only 2 % each.

Where it points: a balanced answer-only stage that restores weight to the sentence-completion families
(commonsense, short facts, sequences) should recover those, at no cost to the arithmetic; the facts the model
lacks stay lost. Anything beyond ~3 digits or ~12x12 needs a different mechanism (scratchpad / longer
generation budget), not more of the same.

### Stage 4: balanced answer-only (2026-11-02, 3,500 steps from stage 3) - no gain

Change: profile "mixed" (arithmetic 26 %, sentence completion 34 %, sequences 10 %, recall 14 %, ...), ~70 new
facts / commonsense items, 70 % synthetic + 30 % replay, lower LR. Aim: win the 4 commonsense items and the
sequences back without losing arithmetic.

| | stage 3 | stage 4 |
|---|---|---|
| 53 tasks, substring / FIRST | 36 / 34 | 35 / 33 |
| held-out arithmetic | 252 (63 %) | 250 (62 %) |
| loss on digit-free text | 2.283 | **2.276** |
| loss on the digit-split replay split | 2.127 | **2.120** |

* The two checkpoints are **the same model within the noise** of a 53-item test (the diff is two lost tasks,
  `7 + 8 + 5` and the water-symbol fact, and one won, the Fibonacci row). Stage 4 is marginally healthier as a language model (less
  forgetting); stage 3 is one task ahead on the eval. For a "best score" claim use stage 3, for a general
  model use stage 4. Neither is a step change over the other.
* **The four commonsense items did not come back** (`Fire is`, `Ice is`, `A bird can`, `library`) although the
  data now has ~430k sentence-completion examples of the same shape. Ranking said the model knows
  `Fire -> hot`; with so little context the web-text prior still wins the first token. That is a property of
  the base model that format training does not move.
* **What is left is mostly not a training problem.** The 20 tasks still wrong are: 6 arithmetic items at the
  edge of what the model computes, 7 facts the model does not know or outweighs with its prior (Paris,
  Jupiter, Au, Mercury, oxygen, "12 months", the water symbol), 4 commonsense completions (`Fire is`,
  `Ice is`, `A bird can`, `library`), 2 sequences and one plural slip (`lantern`). Without training on
  the test, the realistic ceiling of this model on the 53 is somewhere in the high 30s; it is not 53/53.

Recommendation: stop adding stages of the same kind. What would move the metric the owner cares about
("numbers and procedures like a brutal genius") is a different capability, not another stage: a "show your
work" mode with a scratchpad that is allowed more than 12 generated tokens (length generalisation for
long operands, multi-step procedures), evaluated as its own benchmark.
