#!/usr/bin/env bash
# P4 09/11 20:45: ung vien cuoi — verify_v1 (fuse1 FT-2) + FT-4 lam DAC TRUNG (--ft-dt ft4; 2 chong XLS-R) -> @ 0,4 % (vi b, en b1) + T4.5 + bo giai ma hoc A1 -> VFD4.md, tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/VFD4.md; t=vfd4
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_dieukien_kenh p4_suatay_claude p4_that_ngoai_icsi p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $t --cham-nat --bo $BO --ft-dt ft4 --jobs 16 > $L/cham_$t.log 2>&1 || { echo "cham LOI" | $PY experts/P4/dem/ghi_context.py "§29 vfd4 LOI (tự ghi)" "cham_bo_moi lỗi — xem log/cham_vfd4.log" > /dev/null; exit 1; }
$RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
echo "# Ứng viên cuối: verify_v1 + FT-4 làm đặc trưng ($(date '+%d/%m %H:%M'))" > $OUT
for n in fcombo_ns004 t2n_ns004 $t; do
  { echo; echo "## $n @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_p4_$n --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
done
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${t}_$b --bo $b --oof experts/P4/oof/$t.pkl experts/P4/oof/${t}_$b.pkl --rescore none > $L/dk_${t}_$b.log 2>&1
  { echo; echo "### T4.5 $b — $t"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${t}_$b.md | head -12; } >> $OUT
done
$RS $PY -X utf8 -m experts.P4.giai_ma_hoc hoc --bound gt_p4_$t --f03 0.004 > $L/gmh_$t.log 2>&1
$RS $PY -X utf8 -m experts.P4.giai_ma_hoc bao --bounds gt_p4_$t,gt_p4_fcombo --f03 0.004 --out experts/P4/dem/GIAI_MA_HOC_$t.md >> $L/gmh_$t.log 2>&1
{ echo; echo "## Bộ giải mã học A1 (Req 10 / 11)"; grep -E "^\|" experts/P4/dem/GIAI_MA_HOC_$t.md | head -20; } >> $OUT
{ echo "vfd4 xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/VFD4.md:"; grep -E "^## |\(b\)|\(b1\)|^\| (vang03|on10|app_zalo|app_goi) " $OUT | head -24; } | $PY experts/P4/dem/ghi_context.py "§29 ứng viên cuối vfd4 xong (tự ghi)" "verify_v1 + FT-4 đặc trưng @ 0,4 % + T4.5 + A1 — xem VFD4.md" > /dev/null
echo HET >> $L/run_vfd4.log
