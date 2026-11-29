#!/usr/bin/env bash
# k02_vang cham: [ft3_ghep neu chua co fu_<tag>.pkl] -> verify_v1 hoc lai voi p6 = fu_<tag> (cham_bo_moi --p6-tron, n_jobs 1) -> ghep_thu @ 0,4 % va 1 %
# (dai duoi) cho ban do va vft4v -> bao_3_dong (b) / (b1) -> T4.5 p4_dieukien + p4_dieukien_kenh -> $OD/bang_<ban>.md -> gop vao experts/P4/dem/N1011_K02_VANG.md + tu ghi CONTEXT.
# Dung: bash experts/P4/n1011/k02_vang/cham_k02.sh <tag p6 | -> <ban> "<mo ta>"
set -uo pipefail
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; t=$1; B=$2; MOTA=$3; OD=experts/P4/cache/n1011_k02_vang; OUT=$OD/bang_$B.md
if [ "$t" != "-" ]; then                                              # t = "-": OOF experts/P4/oof/<ban>*.pkl da co san (vd dinh_tuyen.py) -> chi do
  [ -f experts/P4/oof/fu_$t.pkl ] || $PY -m experts.P4.ft3_ghep --tag $t || exit 1
  BO="p4_dieukien p4_dieukien_kenh p4_that_ngoai_icsi amilong"
  OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $B --p6-tron $t --cham-nat --bo $BO --jobs 1 > $OD/cham_$B.log 2>&1 || exit 1
fi
{ echo "# $B — $MOTA ($(date '+%d/%m %H:%M'))"; echo; echo "Một seed; so với vft4v cùng thước. Ghi chép: lanes/P4/nghien_cuu_1011/k02_vang.md."; } > $OUT
for q in 004 01; do
  for n in vft4v $B; do
    f=experts/P4/oof/$n.pkl; g=p4_${n}_ns$q; [ $n = vft4v ] && [ $q = 01 ] && g=p4_k02ref_vft4v_ns01
    [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.$q --freg 0.005 --fh 0.0025 > $OD/gt_$g.log 2>&1
    { echo; echo "## $n @ f03 0,$q"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.$q 2>/dev/null | grep -E "^\| \(b\)";
      $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.$q 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
  done
done
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${B}_$b --bo $b --oof experts/P4/oof/$B.pkl experts/P4/oof/${B}_$b.pkl --rescore none > $OD/dk_${B}_$b.log 2>&1
  { echo; echo "### T4.5 $b — $B (so: experts/P4/dem/DIEU_KIEN_vft4v_$b.md)"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${B}_$b.md | head -12; } >> $OUT
done
cat $OD/bang_*.md > experts/P4/dem/N1011_K02_VANG.md
{ echo "k02_vang $B xong (do script tự ghi, Claude chưa đọc lại) — $MOTA — experts/P4/dem/N1011_K02_VANG.md:"; grep -E "^## |\(b\)|\(b1\)|^\| (goc|vang03|vang06|vang10|chong|app_zalo) " $OUT | head -26; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k02_vang $B (tự ghi)" "$MOTA @ 0,4 % / 1 % + T4.5 — xem N1011_K02_VANG.md" > /dev/null
touch $OD/cham_$B.xong
