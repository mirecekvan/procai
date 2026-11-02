#!/usr/bin/env bash
# guard.sh PATTERN - like temps_guard.sh but for any running script: log temps while a process matching PATTERN
# exists; stop training if the CPU stays >= CPU_MAX (98) for 3 samples while train_torch.py runs.
cd "$(dirname "$0")/.." || exit 1
PAT=$1; MAX=${CPU_MAX:-98}; HITS=0; OUT=logs/temps.log
echo "--- guard($PAT) start $(date +%H:%M:%S)" >> $OUT
while pgrep -f "$PAT" >/dev/null; do
  S=$(sensors 2>/dev/null)
  cpu=$(echo "$S" | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4)}')
  read -r g w <<<"$(nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits | tr -d ',')"
  echo "$(date +%H:%M:%S) $cpu $g ${w%.*}" >> $OUT
  if [ "${cpu:-0}" -ge "$MAX" ] && pgrep -f 'train_torch.py' >/dev/null; then HITS=$((HITS + 1)); else HITS=0; fi
  if [ "$HITS" -ge 3 ]; then
    echo "CPU>=$MAX x3 while training -> stopping" >> $OUT
    pkill -f "$PAT"; pkill -f 'scripts/stage2.sh'; pkill -f 'train_torch.py'; HITS=0
  fi
  sleep 10
done
