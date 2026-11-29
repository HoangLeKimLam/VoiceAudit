#!/usr/bin/env bash
# P4 16/11 22:55 (dieu phoi): job hang doi chet vi CUDA OOM (GPU dung chung — ollama tm-kitchen chiem 10 GB cuda0 luc 22:39) -> dua ve hang cho, toi da 3 lan / job.
# Chi xet job 9*_ moi (loi/ sau 16/11 21:00) co "OutOfMemoryError" / "CUDA out of memory" trong log. Job tung chay o cuda1 (co trong hang_doi_g1.log) ve cho1/, con lai ve cho/.
# Log cu giu lai: log/<ten>.oom<k>.log. Dung: tao tep hang/DUNG_OOM.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/tu_xep_lai_oom.log
while [ ! -f $H/DUNG_OOM ]; do
  for j in $(find $H/loi -newermt '2026-11-19 22:00' -name '9*.job' 2>/dev/null); do
    ten=$(basename $j .job); L=$H/log/$ten.log
    grep -q "OutOfMemoryError\|CUDA out of memory" $L 2>/dev/null || continue
    k=$(ls $H/log/$ten.oom*.log 2>/dev/null | wc -l)
    if [ "$k" -ge 3 ]; then continue; fi
    cp $L $H/log/$ten.oom$((k+1)).log
    if grep -q "PHAT $ten GPU 1" $H/hang_doi_g1.log 2>/dev/null; then d=cho1; else d=cho; fi
    mv $j $H/$d/$ten.job
    echo "[$(date '+%d/%m %H:%M:%S')] OOM -> xep lai $ten vao $d (lan $((k+1)))" >> $Q
  done
  sleep 300
done
echo "[$(date '+%d/%m %H:%M:%S')] DUNG (co tep DUNG_OOM)" >> $Q
