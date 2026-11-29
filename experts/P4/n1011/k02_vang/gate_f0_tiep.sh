#!/usr/bin/env bash
# k02_vang cong fold 0 (BAN TIEP gate_f0_tiep.sh, Claude chinh 10/11 23:05): hoc fold 0 -> cham ICSI (ft4v + k02vr, model fold 0) -> gate_k02.py. DAT -> tu xep 50_ fold 1-4 + 30_ cham; BAI -> ghi ly do, dung.
set -uo pipefail
t=k02vr; PY=.venv/bin/python; K=experts/P4/n1011/k02_vang; OD=experts/P4/cache/n1011_k02_vang; H=experts/P4/dem/hang
# Claude chinh 23:05: tiep sau OOM luc eval tren GPU 1 (ft_k02vr_f0.pt da hoc xong 22:51) -> khong hoc lai
BO="p4_dieukien p4_dieukien_kenh p4_that_ngoai_icsi amilong"
FT_MEM_FRAC=0.30 $PY experts/P4/ft3.py eval --fold 0 --tag $t || exit 1
FT_MEM_FRAC=0.30 $PY experts/P4/ft3.py chambo --fold 0 --tag $t --bo $BO || exit 1
touch $OD/${t}_f0.xong
FT_MEM_FRAC=0.30 $PY $K/cham_ngoai.py --tags ft4v $t --bo p4_that_ngoai_icsi || exit 1
$PY $K/gate_k02.py --tag $t --ref ft4v || exit 1
if [ -f $OD/gate_$t.ok ]; then
  for f in 1 2 3 4; do
    printf '%s\n' "# ETA: 90" "# GPU: 3500" "bash $K/run_fold_k02.sh $f $t" > $H/cho/50_k02_vang_e_f$f.job
  done
  printf '%s\n' "# ETA: 90" "# GPU: 0" "# DEP: for f in 0 1 2 3 4; do [ -f $OD/${t}_f\$f.xong ] || exit 1; done" "bash $K/cham_k02.sh $t k02_vang_v 'K1: FT-4v học tiếp 2 epoch trên RIR vọng sớm (tag $t)'" > $H/cho/30_k02_vang_f_cham.job
  echo "CONG DAT -> da xep 50_k02_vang_e_f1..4 + 30_k02_vang_f_cham"
else
  { echo "k02_vang cổng fold 0 BẠI (do script tự ghi) — FT-4v học tiếp trên RIR vọng sớm không đủ; không chạy 5 fold. Bảng:"; cat $OD/gate_$t.md; } \
    | $PY experts/P4/dem/ghi_context.py "§32 k02_vang cổng fold 0 BẠI (tự ghi)" "xem experts/P4/cache/n1011_k02_vang/gate_$t.md" > /dev/null
  cp $OD/gate_$t.md $OD/bang_k1_gate.md; cat $OD/bang_*.md > experts/P4/dem/N1011_K02_VANG.md
  echo "CONG BAI -> dung"
fi
