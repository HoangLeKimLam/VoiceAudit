#!/usr/bin/env bash
# k10_nguong T4.5: cau hinh da khoa (qua cong) tren p4_dieukien + p4_dieukien_kenh -> do_dieu_kien (qua run_serial) -> N1011_K10_NGUONG.md.
# Cong truot / thieu OOF dieu kien -> ghi ly do, rc 0.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; OUT=experts/P4/dem/N1011_K10_NGUONG.md
W=$($PY -c "import json;print(json.load(open('$S/khoa.json'))['win'] or '')" 2>/dev/null)
if [ -z "$W" ]; then echo -e "\n## T4.5 ($(date '+%d/%m %H:%M')): KHÔNG đo — cổng trượt (hoặc chưa có khoa.json)." >> $OUT; echo "cong truot -> thoat 0"; exit 0; fi
$PY -X utf8 $K/danh_gia.py xuat > $S/t45_xuat.log 2>&1 || { cat $S/t45_xuat.log; exit 1; }
$PY -X utf8 $K/danh_gia.py xuat_dk > $S/t45_dk.log 2>&1 || { cat $S/t45_dk.log; exit 1; }
echo -e "\n## T4.5 cấu hình khoá $W ($(date '+%d/%m %H:%M'); do_dieu_kien, ngưỡng tệp thật natvi / naten fold khác)" >> $OUT
grep THIEU $S/t45_dk.log | sed 's/^/- KHÔNG đo (thiếu OOF điều kiện của thành viên): /' >> $OUT
for nat in $(grep -E "oof/k10_nguong_.*_i[0-9]\.pkl$" $S/t45_xuat.log); do
  n=$(basename $nat .pkl)
  for b in p4_dieukien p4_dieukien_kenh; do
    c=experts/P4/oof/${n}_$b.pkl; [ -f $c ] || continue
    $RS $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${n}_$b --bo $b --oof $nat $c --rescore none > $S/dk_${n}_$b.log 2>&1 || { echo "do_dieu_kien $n $b LOI"; continue; }
    { echo; echo "### $n — $b"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_${n}_$b.md | head -14; } >> $OUT
  done
done
{ echo "k10_nguong T4.5 cấu hình khoá $W xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K10_NGUONG.md:"; grep -E "^## T4.5|^### k10|^\| (vang03|on10|app_zalo|app_goi|app_volte|chong) " $OUT | head -24; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k10_nguong T4.5 (tự ghi)" "T4.5 cấu hình khoá — xem N1011_K10_NGUONG.md" > /dev/null
echo HET
