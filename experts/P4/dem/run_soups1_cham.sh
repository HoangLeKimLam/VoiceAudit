#!/usr/bin/env bash
# P4 10/11: doi soup du 5 fold -> FT rieng + vft4soups1 @ 0,4 % + T4.5 -> FT4SOUPS1.md, tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/FT4SOUPS1.md; t=ft4soups1
for f in 0 1 2 3 4; do until [ -f $L/ft3_${t}_f$f.xong ]; do grep -q "ft4soups1 f$f .*LOI" $L/run_ft3_5fold.log && { echo "ft4soup f$f LOI (do script tự ghi)" | $PY experts/P4/dem/ghi_context.py "§32 S8 soup seed 1 LOI (tự ghi)" "job FT-4 lỗi" > /dev/null; exit 1; }; sleep 120; done; done
$PY -X utf8 -m experts.P4.ft3_so --folds 0 1 2 3 4 --arms ft2 ft4soup ft4vs1 ft4ws1 ft4soups1 > $L/ft3_so_ft4soups1.log 2>&1; cp experts/P4/dem/FT3_SO_5F.md experts/P4/dem/FT3_SO_5F_ft4soups1.md
$PY -m experts.P4.ft3_ghep --tag $t > $L/ft3_ghep_$t.log 2>&1 || exit 1
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_dieukien_kenh p4_suatay_claude p4_that_ngoai_icsi p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OMP_NUM_THREADS=1 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban v$t --p6-tron $t --cham-nat --bo $BO --jobs 1 > $L/cham_v$t.log 2>&1 || exit 1
echo "# S8 soup seed 1 FT-4v s1 + FT-4w s1 ($(date '+%d/%m %H:%M'))" > $OUT
for n in fcombo vft4v vft4soup v$t; do
  f=experts/P4/oof/$n.pkl; [ $n = fcombo ] && f=experts/P4/oof/fcombo_v_vbal.pkl
  g=p4_${n}_ns004
  [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$g.log 2>&1
  { echo; echo "## $n @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
done
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag v${t}_$b --bo $b --oof experts/P4/oof/v$t.pkl experts/P4/oof/v${t}_$b.pkl --rescore none > $L/dk_v${t}_$b.log 2>&1
  { echo; echo "### T4.5 $b — vft4soups1"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_v${t}_$b.md | head -12; } >> $OUT
done
{ echo; echo "### FT dùng riêng ft2 / D′ / FT-4v / FT-4w / soup — điều kiện"; grep -E "^\| (dk |kenh |nat (vi|en) (xoá|ghép|thật))" experts/P4/dem/FT3_SO_5F_ft4soups1.md | head -30; } >> $OUT
{ echo "S8 soup seed 1 5 fold xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/FT4SOUPS1.md:"; grep -E "^## |\(b\)|\(b1\)|^\| (vang03|on10|app_zalo|app_goi|app_volte) " $OUT | head -20; } | $PY experts/P4/dem/ghi_context.py "§32 S8 soup seed 1 xong (tự ghi)" "vft4 @ 0,4 % + T4.5 vang / ồn / kênh — xem FT4SOUPS1.md" > /dev/null
echo HET >> $L/run_soups1_cham.log
