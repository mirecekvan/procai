#!/usr/bin/env bash
# Log CPU/GPU temps, GPU power and fans every 10 s while scripts/morning_chain.sh runs. If the CPU
# package stays at CPU_MAX (default 98 C; TJmax is 100) for 3 samples in a row WHILE TRAINING,
# stop the chain. Tokenization phases (CPU-bound, no train_torch) are only logged.
cd "$(dirname "$0")/.." || exit 1
OUT=logs/temps.log
MAX=${CPU_MAX:-98}
HITS=0
echo "--- guard start $(date +%H:%M:%S)" >> $OUT
echo "time cpu_c gpu_c gpu_w fan1 fan2" >> $OUT
while pgrep -f 'scripts/morning_chain.sh' >/dev/null; do
  S=$(sensors 2>/dev/null)
  cpu=$(echo "$S" | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4)}')
  read -r g w <<<"$(nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits | tr -d ',')"
  f1=$(echo "$S" | awk '/^fan1/{print $2}'); f2=$(echo "$S" | awk '/^fan2/{print $2}')
  echo "$(date +%H:%M:%S) $cpu $g ${w%.*} $f1 $f2" >> $OUT
  if [ "${cpu:-0}" -ge "$MAX" ] && pgrep -f 'train_torch.py' >/dev/null; then HITS=$((HITS + 1)); else HITS=0; fi
  if [ "$HITS" -ge 3 ]; then
    echo "CPU>=$MAX x3 while training -> stopping the chain" >> $OUT
    pkill -f 'scripts/morning_chain.sh'; pkill -f 'scripts/overnight.sh'; pkill -f 'scripts/pilot11.sh'; pkill -f 'train_torch.py'
    HITS=0
  fi
  sleep 10
done
