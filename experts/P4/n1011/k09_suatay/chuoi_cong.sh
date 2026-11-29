#!/usr/bin/env bash
# k09_suatay 10/11: CONG dau cong cu cat — dac trung (nat + sinh + dev) -> hoc 5 fold -> cong proxy (chon s tren dev) -> ghep_thu 2 seed -> cong chinh thuc
# -> dat: tu xep 30_k09_suatay_bao.job; truot: ghi N1011_K09_SUATAY.md + CONTEXT roi dung. KHONG sua tep nay khi dang chay.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; M="-m experts.P4.n1011.k09_suatay.dau_cat"; CD=experts/P4/cache/n1011_k09_suatay; RS="bash .tmp_v6/wf/run_serial.sh"
OUT=experts/P4/dem/N1011_K09_SUATAY.md; H=experts/P4/dem/hang
ctx() { $PY experts/P4/dem/ghi_context.py "§32 k09_suatay $1 (tự ghi)" "$2" < $OUT > /dev/null; }
dong() { { $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$1 --f03 0.004 | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$1 --f03 0.004 | grep -E "^\| \(b1\)"; } > $2 2>/dev/null; }
echo "[$(date '+%H:%M')] tinh"; $PY $M tinh --nat --sinh --bo p4_catlang_A p4_suatay_mophong || exit 1
echo "[$(date '+%H:%M')] hoc"; $PY $M hoc || exit 1
echo "[$(date '+%H:%M')] cong"; $PY $M cong > $CD/cong.log 2>&1 || exit 1
S=$($PY -c "import json; c = json.load(open('$CD/cong.json'))['chon']; print(c if c else '')")
hd() { echo "# N1011 K09_SUATAY — dấu công cụ cắt trong lặng (k09, tự ghi $(date '+%d/%m %H:%M'))"; echo; echo "Ghi chép: lanes/P4/nghien_cuu_1011/k09_suatay.md. Mã: experts/P4/n1011/k09_suatay/dau_cat.py."; echo; }
if [ -z "$S" ]; then { hd; cat $CD/CONG.md; } > $OUT; ctx "cổng proxy TRƯỢT" "dấu công cụ cắt (GLR fade + gai LPC + tách sàn nhiễu, HGB trên cắt sinh): trượt cổng proxy mọi s — xem N1011_K09_SUATAY.md"; echo TRUOT_PROXY; exit 0; fi
echo "[$(date '+%H:%M')] chon s = $S -> gop + ghep_thu"
$PY $M gop --s $S --base vft4v vft4vs1 || exit 1
for b in vft4v vft4vs1; do
  n=p4_k09_${b}_dc; f=experts/P4/oof/k09_suatay_${b}_dc.pkl
  $RS $PY -m v6.product.ghep_thu --name $n --col ghep=$f:0 --col xoa=$f:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $CD/gt_$n.log 2>&1 || exit 1
  dong $n $CD/dong_k09_suatay_${b}_dc.txt
  dong p4_${b}_ns004 $CD/dong_$b.txt
done
$PY $M chinh; rc=$?
{ hd; echo "s chọn trên dev = $S"; echo; cat $CD/CHINH.md; echo; cat $CD/CONG.md; } > $OUT
if [ $rc = 0 ]; then
  cat > $H/cho/30_k09_suatay_bao.job <<JOB
# ETA: 70
# GPU: 0
# k09_suatay: cham bo bao / dev voi s = $S (tu tao boi 10_k09_suatay_cong sau khi DAT cong chinh thuc)
bash experts/P4/n1011/k09_suatay/chuoi_bao.sh $S
JOB
  ctx "cổng ĐẠT, xếp 30_ chấm bộ báo" "dấu công cụ cắt: ĐẠT cổng proxy + chính thức (s = $S); đang chấm bộ báo — xem N1011_K09_SUATAY.md"
else
  ctx "cổng chính thức TRƯỢT" "dấu công cụ cắt: qua proxy (s = $S) nhưng trượt ghep_thu 2 seed — xem N1011_K09_SUATAY.md"
fi
echo HET
