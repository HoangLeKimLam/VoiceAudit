#!/usr/bin/env bash
# m03_xoa_tinhieu chinh thuc (chi chay khi cong §8 DAT, job 30_ goi): ghep_thu @0,5 % 3 seed (bien the trong bien_en.txt)
# + bao_3_dong (b) + bao_3_dong_en (b1) -> N1111_M03_XOA_TINHIEU.md + CONTEXT. Bo bao / T4.5 chua co (can trich CTC cho bo bao).
set -uo pipefail
PY=.venv/bin/python; RS="bash .tmp_v6/wf/run_serial.sh"; D=experts/P4/n1111/m03_xoa_tinhieu
O=$D/out; MD=experts/P4/dem/N1111_M03_XOA_TINHIEU.md; B=$(cat $D/bien_en.txt); A=m03_xoa_tinhieu_$B
mkdir -p $O
{ echo; echo "## Chính thức ghep_thu @0,5 % (tự ghi $(date '+%d/%m %H:%M')) — biến thể $B"; } >> $MD
for n in ft4v ft4vs1 ft4vs2; do
  g=p4_${A}_${n}_ns005; f=experts/P4/oof/${A}_${n}.pkl
  [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $O/gt_$g.log 2>&1 || exit 1
  { echo; echo "### $n"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.005 --out $O/bao_3_dong_$g.md 2>/dev/null | grep -E "^\| \(b\)";
    $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.005 --out $O/bao_en_$g.md 2>/dev/null | grep -E "^\| \(b1\)"; } >> $MD
done
echo "(nền @0,5 %, CHINH_THUC_NS005.md: (b) 7b vi 0,356 / 0,310 / 0,364; (b1) 7b en 0,383 / 0,467 / 0,508)" >> $MD
{ echo "m03_xoa_tinhieu chính thức xong (script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1111_M03_XOA_TINHIEU.md:"; grep -E "Cổng|^### ft4v|\(b\)|\(b1\)" $MD | tail -10; } \
  | $PY experts/P4/dem/ghi_context.py "§34 m03_xoa_tinhieu chính thức (tự ghi)" "entropy CTC espeak ở kênh xoá: ghep_thu 3 seed @0,5 % — xem N1111_M03_XOA_TINHIEU.md" > /dev/null
echo HET
