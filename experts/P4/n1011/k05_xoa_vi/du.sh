#!/usr/bin/env bash
# k05_xoa_vi chuoi DU (chi chay khi cong DAT, do job 50_ goi): whisper bo bao (GPU) -> bien the chinh whv w0,5 tren bo bao (CPU)
# -> ghep_thu chinh thuc 2 seed (ft4v / ft4vs1) + bao_3_dong (b) + bao_3_dong_en -> T4.5 dieukien / kenh -> N1011_K05_XOA_VI.md + CONTEXT
set -uo pipefail
PY=.venv/bin/python; M=experts/P4/n1011/k05_xoa_vi/k05.py; RS="bash .tmp_v6/wf/run_serial.sh"
O=experts/P4/n1011/k05_xoa_vi/out; MD=experts/P4/dem/N1011_K05_XOA_VI.md; A=k05_xoa_vi_whv50
mkdir -p $O
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_dieukien p4_dieukien_kenh p4_suatay_claude p4_that_ngoai_icsi p4_that_ngoai_yodas2"
$PY -X utf8 -B $M ext --bo $BO || exit 1
$PY -X utf8 -B $M du --bo $BO || exit 1
{ echo; echo "## Chuỗi đủ (tự ghi $(date '+%d/%m %H:%M')) — whv w0,5, chính thức ghep_thu @ 0,4 %"; } >> $MD
for n in ft4v ft4vs1; do
  g=p4_${A}_${n}_ns004; f=experts/P4/oof/${A}_${n}.pkl
  [ -f .tmp_v6/results/ghep_thu_$g.md ] || $RS $PY -m v6.product.ghep_thu --name $g --col ghep=$f:0 --col xoa=$f:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $O/gt_$g.log 2>&1 || exit 1
  { echo; echo "### $n"; $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$g --f03 0.004 --out $O/bao_3_dong_$g.md 2>/dev/null | grep -E "^\| \(b\)";
    $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$g --f03 0.004 --out $O/bao_en_$g.md 2>/dev/null | grep -E "^\| \(b1\)"; } >> $MD
done
echo "(so sánh: vft4v (b) 7a 0,698 / 7b 0,347, vu oan 6/570; vft4vs1 0,698 / 0,285, 8/570 — FT4VS1.md)" >> $MD
for b in p4_dieukien p4_dieukien_kenh; do
  $PY -X utf8 -B -c "import sys; from experts.P4 import common as C; C.DEM='$O'; from experts.P4 import do_dieu_kien as DK
sys.argv=['dk','--tag','${A}_$b','--bo','$b','--oof','experts/P4/oof/${A}_ft4v.pkl','experts/P4/oof/${A}_ft4v_$b.pkl','--rescore','none']; DK.main()" > $O/dk_$b.log 2>&1
  { echo; echo "### T4.5 $b — whv (so với DIEU_KIEN_vft4v_$b.md)"; grep -E "^\|" $O/DIEU_KIEN_${A}_$b.md | head -12; } >> $MD
done
{ echo; echo "### mô phỏng (bộ báo, nền fuse1 vs whv)"; for f in $O/MOPHONG_${A}_ft4v_*.md; do grep -E "^#|xoa|xoá" $f | head -6; done; } >> $MD
{ echo "k05_xoa_vi chuỗi đủ xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K05_XOA_VI.md:"; grep -E "^## Cổng|ĐẠT|^### ft4v|\(b\)|\(b1\)" $MD | tail -12; } \
  | $PY experts/P4/dem/ghi_context.py "§32 k05_xoa_vi chuỗi đủ (tự ghi)" "whisper + lỗ chữ V ở kênh xoá: chính thức 2 seed — xem N1011_K05_XOA_VI.md" > /dev/null
echo HET
