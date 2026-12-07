# v3.2 full runbook (Sunday night → Monday)

Goal: one SFT run from v3.1 that folds in every pilot that passed. No new
ideas after 20:00 Sunday - only this recipe.

## Mix (scripts/build_full_mix.py)

- teacher: `data/teacher_ds_v4.jsonl` (FULL v4 set, seed 0, --strict_only if the
  v4 arm says strict matters, else all correct) → upsampled to 25 % of rows
- recall: 16k fresh-seed recall-profile rows (the #20 floor fix: 0→10/10)
- replay: 4k fresh reservoir (forgetting was -0.0005 with 80/20, keep it)
- NOT included: column traces (separate dialect, Tuesday scope), v1 slop (K1
  killed), RIFT stage (NULL - needs its own study, not this run)

```bash
.venv/bin/python scripts/build_full_mix.py --teacher data/teacher_ds_v4.jsonl \
    --out data/full_mix.jsonl --n_recall 16000 --n_replay 4000 --seed 7
```

Then RE-FREEZE the abstention battery against the real mix (seed separation
cannot protect the 11k-key contra-twin space - only exact-question bans can;
K3 runs on the clean set):

```bash
.venv/bin/python scripts/freeze_abs_eval.py \
    --ban_from data/teacher_ds_v4.jsonl,data/full_mix.jsonl,data/attic/ab12_v3c.jsonl
git add -f data/abs_eval_frozen.jsonl && git commit -m "eval: re-freeze abs battery vs full-run streams"
```

## Train (one command, ~30-60 min on the 3070)

```bash
.venv/bin/python sft.py --data data/full_mix.jsonl \
    --ckpt release/procai_v3_1_fp32.pt --tok_path checkpoints/bpe_v3_12000_digits.json \
    --out checkpoints/procai_v3_2_rc.pt --steps 5000 --batch 8 --seqlen 512 \
    --lr 2e-5 --warmup 100 --seed 0 --compile --save_every 500 \
    2>&1 | tee logs/full_train.log
```

5000 steps ≈ 2 epochs of a 20k mix (pilot rate: 400 steps/2 min).
`tee`, not `tail` - the log must stay readable while it runs.

## Gates (ship v3.2 iff ALL pass; else Monday triage, Tuesday still launches v3.1)

| gate | bar | pilot reference |
|---|---|---|
| FIRST 53 | ≥ 34 | v3 arm 33 (noise), base 34 |
| held-out arith | ≥ 252 | v3 arm 262 |
| LEDGER GSM8K (eval_ledger, 60+60) | above v3-arm floor | all arms 0-4/60 now |
| ABS-K3 (eval_abs) | recall ≥ .70, precision ≥ .80 | v4 arm decides |
| digit-free | ≤ +0.02 vs 2.2828 | pilots with replay: ~0 |
| judge VOICE on student gens | ≥ v3 arm | K6 |

Eval battery (one chain, ~1h):

```bash
TOK=checkpoints/bpe_v3_12000_digits.json; C=checkpoints/procai_v3_2_rc.pt
.venv/bin/python eval_reason.py --ckpt $C --tok_path $TOK --device cuda
.venv/bin/python scripts/eval_arith.py --ckpt $C --tok_path $TOK --device cuda
.venv/bin/python scripts/eval_ledger.py --ckpt $C --tok_path $TOK --device cuda --n_gsm 60 --n_synth 60
.venv/bin/python scripts/eval_abs.py --ckpt $C --tok_path $TOK --device cuda
.venv/bin/python scripts/eval_numberless.py --ckpts release/procai_v3_1_fp32.pt $C --device cuda
.venv/bin/python scripts/longctx_check.py --sections 6 --ckpt $C --tok_path $TOK --device cuda
```

## Abort rules

- Any gate red → no silent promotion. Either fix-forward (data bug) or ship v3.1
  Tuesday with the v4 work documented as the next release. A null is a result.
- GPU/A API dies mid-run: SFT has no mid-run checkpoints (short run, rerun);
  teacher gens resume by re-running (deterministic seeds, skip kept prompts
  manually if needed).

## Monday (if gates pass)

1. Export bf16 + SHA256 (`scripts/export_release.py` pattern), 53-task parity check.
2. README + HF card + release notes update (numbers only, verified).
3. v3.2 release + HF upload. Tuesday: launch posts.
