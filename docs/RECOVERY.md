# RECOVERY after 2026-12-06 /tmp wipe (server restart + PC shutdown)

`/tmp/opencode/*` is GONE (tmpfs). Everything in git + data/ + checkpoints/ +
logs/ survived. This file is the exact resume sequence. DELETE after recovery.

## Lost (regenerate, all deterministic)

1. A/B legs: ab12_v3 (208 rows), ab12_v4 (54), ab12_v4b (15). Seeds deterministic
   (n=120, gsm_frac 0.25, seed 11) - rerun FRESH as one clean pair at 1024:
   - v3c: `--prompt_version v3 --max_tokens 1024 --out /tmp/opencode/ab12_v3c.jsonl ... > logs/ab12_v3c.log`
   - v4b: `--prompt_version v4 --max_tokens 1024 --out /tmp/opencode/ab12_v4b.jsonl ... > logs/ab12_v4b.log`
   - THEN: judge both legs, verdict, FULL v4 data (seed 0, n=300-500), re-freeze
     abs set with --ban_from, v4 SFT arm. Order per docs/FULL_RUN.md.
   - COPY every finished leg to data/attic/ IMMEDIATELY (never trust /tmp again).
2. api_watch.sh (health watcher): rewrite (~30 lines: representative v4-GSM8K
   probe, n=768, pass = non-empty + #### within 300s, 2 consecutive = READY,
   10-min sleeps, 6h deadline). Key via env, never in file.
3. judge_labels.md (20-trace batch): 1-min regen from ab12_v3c (script was inline
   python: stratified 10+10, seed 3).
4. v4_diag.py / diag_gates.py / fuzz_v4.py / freeze_abs_eval.py(/tmp copy):
   superseded (real files in scripts/) or one-off - do NOT recreate unless needed.
5. Mock/smoke jsonls: seconds to regenerate. Ignore.
6. v4_design.md / research_dec2026.md / prelaunch_audit.md / review_*.md:
   working docs, SUBSTANCE ALREADY ACTIONED (code + commits + ideas #10/#18-23).
   Do not rewrite from memory. ideas.md is the surviving record.

## Survived (verify, don't rebuild)

- git HEAD + all code/docs/logs/checkpoints/data listed in `git log --oneline -25`.
- data/teacher_ds_v3.jsonl (122, SFT-proven), data/ctrl_v3prefix.jsonl,
  data/recall_pilot_mix.jsonl, data/trace_pilot_mix.jsonl, data/rift_v3*_mixed.jsonl,
  data/abs_eval_frozen.jsonl (committed, re-freeze again after FULL teacher file!).
- checkpoints: sft_pilot_{v1,v3,ctrl}, rift_pilot_v3{b}, recall_pilot, trace_pilot.

## Resume commands (22:00)

```bash
export OPENCODE_API_KEY='...'  # from chat history, env only
.venv/bin/python scripts/make_teacher_traces.py --n 120 --out /tmp/opencode/ab12_v3c.jsonl --backend api --model deepseek-v4.1-flash --prompt_version v3 --gsm_frac 0.25 --seed 11 --jobs 1 --max_tokens 1024 > logs/ab12_v3c.log 2>&1 &
# when v3c done: same with v4 + ab12_v4b; then judge, verdict, full data.
```
