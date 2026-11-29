#!/usr/bin/env bash
# k10_nguong: 5 fold k10ft4vy xong -> fu_ (ft3_ghep) -> verify cong thuc vft4v (am_vi --them none --w 1) -> dai duoi (danh_gia so K)
# -> do CHINH THUC 1 lan @ 0,4 % (ghep_thu + bao_3_dong (b) + bao_3_dong_en (b1)) + T4.5 (do_dieu_kien) -> N1011_K10_NGUONG.md + tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; L=$S/ft; OUT=experts/P4/dem/N1011_K10_NGUONG.md; n=k10_nguong_ftv
$PY -m experts.P4.ft3_ghep --tag k10ft4vy > $L/ghep.log 2>&1 || { tail $L/ghep.log; exit 1; }
$PY -X utf8 $K/am_vi.py --p6 k10ft4vy --them none --w 1 --ban ftv --bo p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_that_ngoai_datahive p4_dieukien p4_dieukien_kenh > $L/verify.log 2>&1 || { tail -20 $L/verify.log; exit 1; }
$PY -X utf8 $K/danh_gia.py so K > $L/so.log 2>&1 || { tail $L/so.log; exit 1; }
g=p4_${n}_ns004
$RS $PY -m v6.product.ghep_thu --name $g --col ghep=experts/P4/oof/$n.pkl:0 --col xoa=experts/P4/oof/$n.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $L/gt.log 2>&1 || { tail $L/gt.log; exit 1; }
{ echo; echo "## FT-4v + âm khó vi → verify ($n): đo chính thức 1 lần @ 0,4 % ($(date '+%d/%m %H:%M'))"
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \((a|b)\)"
  $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"
  echo; echo "Vu oan tệp thật vi (nhánh FT + verify KHÔNG học yodas2 / tepdai_dev_vi / datahive ⇒ cả ba ngoài mẫu):"; grep -E "^\| " $L/verify.log; } >> $OUT
for b in p4_dieukien p4_dieukien_kenh; do
  $RS $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${n}_$b --bo $b --oof experts/P4/oof/$n.pkl experts/P4/oof/${n}_$b.pkl --rescore none > $L/dk_$b.log 2>&1 || continue
  { echo; echo "### T4.5 $n — $b"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${n}_$b.md | head -14; } >> $OUT
done
{ echo "k10_nguong FT-4v + âm khó vi 5 fold xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K10_NGUONG.md:"; grep -E "^\| (K|A0|A1) |^\| \((a|b|b1)\)|^\| (vang03|on10|app_zalo) " $OUT | tail -14; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k10_nguong FT-4v + âm khó vi (tự ghi)" "5 fold + verify + đo chính thức + T4.5 — xem N1011_K10_NGUONG.md" > /dev/null
echo HET
