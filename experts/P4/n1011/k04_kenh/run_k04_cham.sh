#!/usr/bin/env bash
# k04_kenh 10/11: du 5 fold k04kenh -> ft3_ghep -> cham_bo_moi (ban k04vk, p6 tron k04kenh = THAY FT-4v trong fuse1) -> 3 dong @ 0,2 / 0,4 / 1 % (dai duoi)
# so voi vft4v -> T4.5 p4_dieukien + p4_dieukien_kenh -> experts/P4/dem/N1011_K04_KENH.md, tu ghi CONTEXT. Chay trong job hang doi (CPU).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; C=experts/P4/cache/n1011_k04_kenh; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/N1011_K04_KENH.md; t=k04kenh; b=k04vk
for f in 0 1 2 3 4; do [ -f $C/fold_f$f.xong ] || { echo "thieu fold $f"; exit 1; }; done
$PY -m experts.P4.ft3_ghep --tag $t > $C/ft3_ghep.log 2>&1 || exit 1
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_dieukien_kenh p4_suatay_claude p4_that_ngoai_icsi p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $b --p6-tron $t --cham-nat --bo $BO --jobs 1 > $C/cham_$b.log 2>&1 || exit 1
{ echo; echo "# k04_kenh 5 fold — FT-4v + chưng cất kênh riêng ($(date '+%d/%m %H:%M'), do job tự ghi, Claude chưa đọc lại)"; } >> $OUT
for fr in 0.002 0.004 0.01; do
  for n in vft4v $b; do
    f=experts/P4/oof/$n.pkl; g=p4_k04_${n}_f$fr
    [ $n = vft4v ] && [ $fr = 0.004 ] && g=p4_vft4v_ns004
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 $fr --freg 0.005 --fh 0.0025 > $C/gt_$g.log 2>&1
    { echo; echo "## $n @ f03 $fr"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 $fr 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 $fr 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
for bo in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${b}_$bo --bo $bo --oof experts/P4/oof/$b.pkl experts/P4/oof/${b}_$bo.pkl --rescore none > $C/dk_$bo.log 2>&1
  { echo; echo "### T4.5 $bo — $b (so với vft4v trong FT4V.md)"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${b}_$bo.md | head -12; } >> $OUT
done
{ echo "k04_kenh 5 fold xong (do job tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K04_KENH.md:"; grep -E "^## |\(b\)|\(b1\)|^\| (vang03|app_zalo|app_goi|app_volte|app_whats) " $OUT | tail -40; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k04_kenh 5 fold xong (tự ghi)" "k04vk: FT-4v + chưng cất kênh riêng; 3 dòng @ 0,2/0,4/1 % + T4.5 — xem N1011_K04_KENH.md" > /dev/null
echo HET
