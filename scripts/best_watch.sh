#!/usr/bin/env bash
# Best-VAL watcher: on a new minimum VAL, copy the checkpoint aside.
# Configure via env (defaults = v3 training run; override per run, see TRAINING.md Ops):
#   WATCH_LOG, WATCH_CKPT, WATCH_BEST, WATCH_BESTVAL, WATCH_TARGET
set -u
cd "$(dirname "$0")/.." || exit 1
LOG="${WATCH_LOG:-logs/train_v3.log}"
CKPT="${WATCH_CKPT:-checkpoints/procai_v3.pt}"
BEST="${WATCH_BEST:-checkpoints/procai_v3_best.pt}"
BESTVAL="${WATCH_BESTVAL:-logs/best_val_v3.txt}"
TARGET="${WATCH_TARGET:-120000}"
while true; do
  sleep 300
  last=$(grep -oE "^step [0-9]+" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+")
  [ -z "$last" ] && last=0
  lastval=$(grep -E "VAL loss=" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+\.[0-9]+")
  best=$(cat "$BESTVAL" 2>/dev/null || echo 99)
  cage=$(($(date +%s) - $(stat -c %Y "$CKPT" 2>/dev/null || echo 0)))
  # Done = target reached AND the final save landed (ckpt older than 120s, i.e.
  # no write in flight). The best-check below runs BEFORE the exit, so the last
  # VAL line (the step-TARGET one, 2.111 on the v3 base) is never missed - the old
  # version exited on the step counter first and skipped it.
  if [ -n "$lastval" ] && [ "$cage" -gt 120 ] && awk "BEGIN{exit !( $lastval < $best )}"; then
    echo "$lastval" > "$BESTVAL"
    cp "$CKPT" "$BEST.tmp" && mv -f "$BEST.tmp" "$BEST"  # atomic: no torn best on crash
    echo "NEWBEST val=$lastval $(date)" >> logs/night.log
  fi
  if [ "$last" -ge "$TARGET" ] && [ "$cage" -gt 120 ]; then
    echo "BESTWATCH: done $last $(date)" >> logs/night.log
    exit 0
  fi
done
