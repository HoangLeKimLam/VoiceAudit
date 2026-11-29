#!/usr/bin/env bash
# P4 17/11 22:00 (dieu phoi): canh dem 17->18/11, tu thoat 09:00 18/11.
# Moi 10 phut ghi thu 256 MB. Neu het quota NAS: dung phat job (DUNG_P, DUNG1D) -> cho den khi ghi thu 2 GB duoc ->
# xep lai job 9* chet vi quota (log sau 17/11 21:00 co Errno 122 / Disk quota / iostream error) -> bat lai hang_doi_1711p.sh + hang_doi_1711g1d.sh.
# Nhat ky: hang/canh_dem.log. Dung som: tao hang/DUNG_CANH.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
H=experts/P4/dem/hang; Q=$H/canh_dem.log; T=$H/.thu_quota; HET=$(date -d '2026-11-18 09:00' +%s)
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" >> $Q; }
ghi() { if dd if=/dev/zero of=$T bs=1M count=$1 status=none 2>/dev/null; then rm -f $T; return 0; fi; rm -f $T; return 1; }
st "BAT DAU canh dem"
while [ "$(date +%s)" -lt "$HET" ] && [ ! -f $H/DUNG_CANH ]; do
  if ! ghi 256; then
    st "HET QUOTA -> dung phat job"; touch $H/DUNG_P $H/DUNG1D
    until ghi 2048; do sleep 300; done
    st "ghi 2 GB duoc lai"; sleep 360
    for j in $(ls $H/loi/9*.job 2>/dev/null); do
      ten=$(basename $j .job); L=$H/log/$ten.log
      [ -f "$L" ] && [ "$(stat -c %Y $L)" -ge "$(date -d '2026-11-17 21:00' +%s)" ] || continue
      grep -q "Errno 122\|Disk quota exceeded\|iostream error" $L || continue
      if grep -q "PHAT $ten GPU 1" $H/hang_doi_g1.log 2>/dev/null; then d=cho1; else d=cho; fi
      cp $L $H/log/$ten.quota_$(date +%H%M).log; mv $j $H/$d/$ten.job; st "xep lai $ten -> $d"
    done
    while ps -eo args | grep -q "[h]ang_doi_1711p.sh\|[h]ang_doi_1711g1d.sh"; do sleep 10; done
    rm -f $H/DUNG_P $H/DUNG1D
    setsid nohup taskset -c 20-26 bash experts/P4/dem/hang_doi_1711p.sh < /dev/null > /dev/null 2>&1 &
    setsid nohup taskset -c 20-26 bash experts/P4/dem/hang_doi_1711g1d.sh < /dev/null > /dev/null 2>&1 &
    st "bat lai 2 hang doi"
  fi
  sleep 600
done
st "HET GIO / DUNG -> thoat"
