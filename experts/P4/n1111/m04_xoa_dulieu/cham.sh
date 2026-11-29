#!/usr/bin/env bash
# m04_xoa_dulieu: CHAM mot seed sau 5 fold -> ft3_ghep -> verify (cham_bo_moi --p6-tron) -> ghep_thu @ 0,5 % -> bao_3_dong (b) / (b1) dai 0,2-2 %
# -> ket.py (cong 2) -> N1111_M04_XOA_DULIEU.md + CONTEXT; seed 0 DAT -> tu xep seed 1. Dung trong job: bash cham.sh <seed 0|1>
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts/P4/n1111/m04_xoa_dulieu; C=experts/P4/cache/n1111_m04_xoa_dulieu; H=experts/P4/dem/hang/cho
OUT=experts/P4/dem/N1111_M04_XOA_DULIEU.md; RS="bash .tmp_v6/wf/run_serial.sh"; s=$1; export OMP_NUM_THREADS=1
if [ "$s" = 0 ]; then tag=m04ab; ban=m04_xoa_dulieu_vab; base=vft4v; else tag=m04abs1; ban=m04_xoa_dulieu_vabs1; base=vft4vs1; fi
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc"
$PY -m experts.P4.ft3_ghep --tag $tag > $C/ghep_$tag.log 2>&1 || exit 1
[ -f experts/P4/oof/$ban.pkl ] || $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $ban --p6-tron $tag --cham-nat --bo $BO --jobs 1 > $C/cham_$ban.log 2>&1 || exit 1
g=p4_${ban}_ns005
[ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=experts/P4/oof/$ban.pkl:0 --col xoa=experts/P4/oof/$ban.pkl:1 \
  --f03 0.005 --freg 0.005 --fh 0.0025 > $C/gt_$g.log 2>&1 || exit 1
for arm in $ban $base; do for q in 0.002 0.003 0.005 0.0075 0.01 0.02; do
  o=$C/bao_${arm}_$q.txt; [ -s $o ] && grep -q "(b1)" $o && continue
  { $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_${arm}_ns005 --f03 $q 2>/dev/null | grep -E "^\| \(b\) "
    $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_${arm}_ns005 --f03 $q 2>/dev/null | grep -E "^\| \(b1\)"; } > $o
done; done
$PY -X utf8 $K/ket.py --seed $s --out $OUT > $C/ket_s$s.log 2>&1; rc=$?
cat $C/ket_s$s.log
if [ $rc = 0 ] && [ "$s" = 0 ]; then
  for f in 0 1 2 3 4; do printf '# ETA: 230\n# GPU: 2400\n# m04_xoa_dulieu seed 1 fold %s: FT-4v + buoc 0 + B (hoc + eval + chambo)\nbash experts/P4/n1111/m04_xoa_dulieu/run_fold.sh %s 1\n' $f $f > $H/50_m04_xoa_dulieu_s1_f$f.job; done
  printf '# ETA: 180\n# GPU: 0\n# DEP: for f in 0 1 2 3 4; do [ -f experts/P4/cache/n1111_m04_xoa_dulieu/fold_m04abs1_f$f.xong ] || exit 1; done\n# m04_xoa_dulieu cham seed 1 + cong 2 (2 seed)\nbash experts/P4/n1111/m04_xoa_dulieu/cham.sh 1\n' > $H/30_m04_xoa_dulieu_cham_s1.job
  kl="seed 0 ĐẠT cổng 2 (phần 1 seed) → đã tự xếp seed 1 (50_m04_xoa_dulieu_s1_f0..4 + 30_m04_xoa_dulieu_cham_s1)"
elif [ $rc = 0 ]; then kl="2 seed ĐẠT cổng 2 → NHẬN (chờ Claude đọc lại)"
elif [ $rc = 3 ]; then kl="seed $s TRƯỢT cổng 2 → dừng"
else exit $rc; fi
{ echo "m04_xoa_dulieu chấm seed $s (do job tự ghi, Claude chưa đọc lại) — $kl. experts/P4/dem/N1111_M04_XOA_DULIEU.md:"; cat $C/ket_s$s.log; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m04_xoa_dulieu cổng 2 seed $s (tự ghi)" "$kl" > /dev/null
