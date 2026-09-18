# ProcAI - research idea lab (a new kind of intelligence)

Rules: every idea must name the weakness it attacks plus a metric
reachable in ~2 weeks on CPU. Otherwise it is poetry, not invention.

## Active candidates

1. **Fast weights / test-time training** - the model learns WHILE answering
   (rewrites a small memory from context). Weakness: frozen weights at
   inference. Metric: recall + reasoning score. Status: queued.
2. **Honest training (anti-hallucination)** - abstention head ("know / do not
   know"), loss penalizes confident errors more than admitted uncertainty.
   Weakness: cross-entropy rewards fluent confabulation. Metric: ratio of
   confident errors vs. abstentions on the 53-task benchmark. Status: queued.
3. **Graph hippocampus** - Czech knowledge/relation graph as fast exact memory
   next to the PGLR cortex. Weakness: facts in parameters are expensive and
   hallucinate. Metric: fact score + query latency. Status: collecting cs corpora.
4. **Sleep loop** - wake (collect episodes) then sleep (replay + distill + prune).
   Weakness: training and use are separate phases. Metric: model size down,
   score steady. Status: proposal.
5. **Infinite reasoning** - loop of generate, verify, backtrack until the
   verifier is confident. Weakness: one pass = shallow thinking. Metric:
   reasoning score vs. thinking steps. Status: proposal.
6. **Sparsity / MoE** - only ~2% of parameters active per token (brain: 20 W).
   Weakness: everything fires on everything. Metric: tok/s on CPU at equal
   score. Status: proposal.
7. **Beyond the neuron** - the classic neuron (weighted sum + one nonlinearity)
   is a cartoon of a real cell. Candidates: (a) fast weights - synapses that
   change while thinking (links to 1); (b) dendritic units - two-stage
   nonlinearity per unit (cheap, solo-testable); (c) KAN edge functions -
   learnable activations on edges instead of fixed ones on nodes.
   Weakness: the unit is dumb, all the work is in the wiring. Metric: VAL +
   reasoning at equal parameter count. Status: proposal.
8. **Extremely fast training (no distillation, no shortcuts)** - every step
   must teach MORE: (a) multi-token prediction - predict 2-4 next tokens at
   once (denser signal per token); (b) surprise filter - backprop only on
   tokens that surprise the model, skip the boring ones; (c) smarter optimizer -
   Muon on, Sophia prototype (curvature-aware, relatively cheap on CPU);
   (d) fast weights - learning on two timescales (links to 1).
   Weakness: every step teaches too little. Metric: VAL/hour. Status: profile
   first, then (a)+(b).
9. **A completely new training loop (instead of backprop)** - backprop eats
   memory (stores all activations); forward-only methods use O(1) memory,
   which means 10x bigger batches on the same laptop. Candidates:
   Forward-Forward (two forward passes, local goodness, no backward),
   synthetic gradients (layers learn in parallel), curiosity tasks from within.
   Weakness: backprop is a memory hog and a monopoly. Metric: VAL/hour on
   15 GB RAM vs. backprop. Status: proposal.

## Shelved / dead

- (nothing yet - dead ideas get deleted, not fertilized)

## Rules of the game

1. One bet at a time. 2. Smallest measurable experiment first. 3. A week
   without numbers means stop.
