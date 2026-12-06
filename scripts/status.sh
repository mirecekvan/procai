#!/bin/bash
# One-glance status: running jobs, GPU, active log tails, data row counts.
cd "$(dirname "$0")/.." || exit 1
echo "=== procs ==="
pgrep -af "sft.py|rft.py|loop_tiny|make_teacher|judge_traces|eval_|diag_gates|v4_diag|freeze_abs" \
  | grep -v pgrep || echo "(none)"
echo "=== gpu ==="
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
echo "=== active logs ==="
for f in logs/loop_tiny_run.log logs/ab12_v3.log logs/ab12_v4.log logs/v4_diag.log logs/teacher_v3.log; do
  if [ -f "$f" ]; then echo "--- $f"; tail -2 "$f"; fi
done
echo "=== data (rows) ==="
wc -l data/teacher_ds_*.jsonl data/ctrl_*.jsonl data/rift_*.jsonl data/abs_eval_frozen.jsonl 2>/dev/null \
  | head -10
echo "=== ab (rows) ==="
wc -l /tmp/opencode/ab12_*.jsonl /tmp/opencode/v4_diag.jsonl 2>/dev/null
