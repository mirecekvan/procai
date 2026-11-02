#!/usr/bin/env bash
# Every 5 s: system RAM/swap, the Hyprland unit's RAM/swap, and the 4 biggest processes.
# Run it OUTSIDE the session (systemd-run --user) so it survives the Hyprland restarts it is meant to explain.
OUT=${1:-/home/mirecek/Projekty/AI/procai/logs/memwatch.log}
CG=/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/session.slice/wayland-wm@hyprland.desktop.service
while true; do
  read -r used swap < <(free -m | awk '/Mem:/{u=$3} /Swap:/{s=$3} END{print u, s}')
  if [ -r $CG/memory.current ]; then ur=$(( $(cat $CG/memory.current) / 1048576 )); us=$(( $(cat $CG/memory.swap.current) / 1048576 )); else ur=-; us=-; fi
  top=$(ps -eo rss=,comm=,args= --sort=-rss | head -4 | awk '{printf "%dMB:%s:%s | ", $1/1024, $2, substr($3,1,40)}')
  echo "$(date +%H:%M:%S) sys ${used}M swap ${swap}M | hypr-unit ${ur}M swap ${us}M | $top" >> "$OUT"
  sleep 5
done
