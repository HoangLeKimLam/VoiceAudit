#!/usr/bin/env bash
# P4 17/11 18:30 (dieu phoi): NAS het quota (02:17 va 18:21 17/11). Hang doi da dung bang DUNG_M / DUNG1B.
# Cho den khi ghi thu 2 GB duoc (moi 5 phut) -> xep lai job 9* trong loi/ chet vi quota (Errno 122 / Disk quota / iostream error)
# ve cho/ (hoac cho1/ neu tung chay cuda1) -> xoa DUNG_M, DUNG1B -> bat lai hang_doi_1611m.sh + hang_doi_1611g1b.sh. Chay 1 lan roi thoat.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/cho_quota.log; T=$H/.thu_quota_2g
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
st "BAT DAU: cho quota"
while true; do
  if dd if=/dev/zero of=$T bs=1M count=2048 status=none 2>/dev/null; then rm -f $T; break; fi
  rm -f $T; sleep 300
done
st "ghi thu 2 GB duoc -> xep lai"
sleep 360   # cho job dang chay (neu co) chet han vi quota va vao loi/
for j in $(ls $H/loi/9*.job 2>/dev/null); do
  ten=$(basename $j .job); L=$H/log/$ten.log
  grep -q "Errno 122\|Disk quota exceeded\|iostream error" $L 2>/dev/null || continue
  [ "$(stat -c %Y $L)" -ge "$(date -d '2026-11-17 02:00' +%s)" ] || continue
  if grep -q "PHAT $ten GPU 1" $H/hang_doi_g1.log 2>/dev/null; then d=cho1; else d=cho; fi
  cp $L $H/log/$ten.quota_$(date +%H%M).log; mv $j $H/$d/$ten.job; st "xep lai $ten -> $d"
done
rm -f $H/DUNG_M $H/DUNG1B
setsid nohup taskset -c 20-26 bash experts/P4/dem/hang_doi_1611m.sh < /dev/null > /dev/null 2>&1 &
setsid nohup taskset -c 20-26 bash experts/P4/dem/hang_doi_1611g1b.sh < /dev/null > /dev/null 2>&1 &
st "da bat lai 2 hang doi"
