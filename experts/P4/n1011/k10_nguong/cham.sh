#!/usr/bin/env bash
# k10_nguong: xuat OOF ban da khoa -> ghep_thu + bao_3_dong (b) + bao_3_dong_en (b1) @ 0,4 % (1 lan / the hien) -> N1011_K10_NGUONG.md, tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; OUT=experts/P4/dem/N1011_K10_NGUONG.md
$PY -X utf8 $K/danh_gia.py xuat > $S/xuat.log 2>&1 || { cat $S/xuat.log; exit 1; }
echo >> $OUT; echo "## Đo chính thức 1 lần ($(date '+%d/%m %H:%M')) — cấu hình khoá: $($PY -c "import json;print(json.load(open('$S/khoa.json'))['win'])")" >> $OUT
for f in $(grep -E "oof/k10_nguong_.*_i[0-9]\.pkl$" $S/xuat.log); do
  n=$(basename $f .pkl); g=p4_${n}_ns004
  $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $S/gt_$g.log 2>&1 || { echo "ghep_thu $g LOI"; exit 1; }
  { echo; echo "### $n @ 0,4 %"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \((a|b)\)"
    $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.004 2>/dev/null | grep -E "^\| \(b1\)"; } >> $OUT
done
{ echo "k10_nguong đo chính thức xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K10_NGUONG.md:"; grep -E "^\*\*Kết luận|^## Đo|^### |^\| \((a|b|b1)\)" $OUT | head -20; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k10_nguong gộp OOF theo đuôi (tự ghi)" "cấu hình khoá + đo chính thức @ 0,4 % — xem N1011_K10_NGUONG.md" > /dev/null
echo HET
