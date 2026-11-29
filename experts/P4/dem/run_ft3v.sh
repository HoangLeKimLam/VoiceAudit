#!/usr/bin/env bash
# P4 09/11 09:35: hang doi GPU — (1) D3 = ft3v: cong thuc B + FT3_THEM p4_hoc_ft3,p4_hoc_vangsau (nham T4.5 vang), fold 1-4, 0;
# (2) phan seed 2 con lai (ft3ds2 / ft3bs2 fold 3, 4, 0). Luat GPU: lap day GPU 1 truoc (gpu_chon). Sau khi ft3v du 5 fold -> run_ft3v_cham.sh.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
source experts/P4/dem/gpu_chon.sh
L=experts/P4/dem/log; export GPU_DOI_PHUT=600
until grep -q "^XONG 0" $L/e2_sinh_hoc_vangsau.log 2>/dev/null; do grep -q "^XONG [1-9]" $L/e2_sinh_hoc_vangsau.log 2>/dev/null && { echo "sinh p4_hoc_vangsau LOI" >> $L/run_ft3_5fold.log; exit 1; }; sleep 30; done
JOBS="ft3v:p4_hoc_ft3,p4_hoc_vangsau:1:0 ft3v:p4_hoc_ft3,p4_hoc_vangsau:2:0 ft3v:p4_hoc_ft3,p4_hoc_vangsau:3:0 ft3v:p4_hoc_ft3,p4_hoc_vangsau:4:0 ft3v:p4_hoc_ft3,p4_hoc_vangsau:0:0
      ft3ds2:p4_hoc_ft3:3:2 ft3bs2:-:3:2 ft3ds2:p4_hoc_ft3:4:2 ft3bs2:-:4:2 ft3ds2:p4_hoc_ft3:0:2 ft3bs2:-:0:2"
for j in $JOBS; do
  IFS=: read tag them f s <<< "$j"
  g=$(gpu_chon 2800)
  [ -z "$g" ] && { echo "[$(date '+%d/%m %H:%M:%S')] LOI het gio doi GPU cho $tag f$f" >> $L/run_ft3_5fold.log; continue; }
  setsid nohup bash experts/P4/dem/run_ft3_mot.sh $tag $them $f "$g" $s > $L/run_ft3_mot_${tag}_$f.nohup 2>&1 < /dev/null &
  sleep 150
done
