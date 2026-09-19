#!/usr/bin/env bash
# Best-VAL watcher: on a new minimum VAL, copy the checkpoint aside.
# Configure via env (defaults = original 320M run):
#   WATCH_LOG, WATCH_CKPT, WATCH_BEST, WATCH_BESTVAL, WATCH_TARGET
set -u
cd "$(dirname "$0")/.." || exit 1
LOG="${WATCH_LOG:-logs/train_L12_320M.log}"
CKPT="${WATCH_CKPT:-checkpoints/procai_L12_mix.pt}"
BEST="${WATCH_BEST:-checkpoints/procai_L12_mix_best.pt}"
BESTVAL="${WATCH_BESTVAL:-logs/best_val.txt}"
TARGET="${WATCH_TARGET:-24000}"
while true; do
  sleep 300
  last=$(grep -oE "^step [0-9]+" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+")
  [ -z "$last" ] && last=0
  [ "$last" -ge "$TARGET" ] && echo "BESTWATCH: done $last $(date)" >> logs/night.log && exit 0
  lastval=$(grep -E "VAL loss=" "$LOG" 2>/dev/null | tail -1 | grep -oE "[0-9]+\.[0-9]+")
  best=$(cat "$BESTVAL" 2>/dev/null || echo 99)
  cage=$(($(date +%s) - $(stat -c %Y "$CKPT" 2>/dev/null || echo 0)))
  if [ -n "$lastval" ] && [ "$cage" -gt 120 ] && awk "BEGIN{exit !( $lastval < $best )}"; then
    echo "$lastval" > "$BESTVAL"
    cp "$CKPT" "$BEST.tmp" && mv -f "$BEST.tmp" "$BEST"  # atomic: no torn best on crash
    echo "NEWBEST val=$lastval $(date)" >> logs/night.log
  fi
done
