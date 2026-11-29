#!/usr/bin/env bash
# k09 huong B buoc 2 (CPU): verify (cham_bo_moi qua lop boc cham_dc) + 8 cot dau cat + ung vien xoa tai dinh dc + hoc them p4_catlang_A,
# 2 seed nen (ft4v, ft4vs1) -> cong proxy dev (khoa truoc) + ghep_thu 2 seed + cong chinh thuc -> DAT: tu xep 30_k09_suatay_b_bao.job. KHONG sua khi dang chay.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K="-m experts.P4.n1011.k09_suatay.dau_cat"; B="-m experts.P4.n1011.k09_suatay.cham_dc"; CD=experts/P4/cache/n1011_k09_suatay
RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/N1011_K09_SUATAY.md; H=experts/P4/dem/hang
ctx() { $PY experts/P4/dem/ghi_context.py "§32 k09_suatay hướng B $1 (tự ghi)" "$2" < $3 > /dev/null; }
dong() { { $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_$1 --f03 0.004 | grep -E "^\| \(b\)"; $RS $PY -X utf8 -B experts/P4/bao_3_dong_en.py --bound gt_$1 --f03 0.004 | grep -E "^\| \(b1\)"; } > $2 2>/dev/null; }
$PY $K tinh --nat --sinh --bo p4_catlang_A p4_suatay_mophong || exit 1             # co roi thi bo qua (dung lai dac trung cua 10_k09_suatay_cong)
[ -f experts/P4/oof/k09_suatay_dc_p4_catlang_A.pkl ] || $PY $K hoc || exit 1
for x in "ft4v k09_suatay_vdc" "ft4vs1 k09_suatay_vdcs1"; do set -- $x
  OMP_NUM_THREADS=1 $RS $PY -X utf8 $B --ban $2 --p6-tron $1 --cham-nat --them-hoc p4_catlang_A --jobs 1 --bo p4_catlang_A p4_suatay_mophong > $CD/cham_$2.log 2>&1 || exit 1
done
$PY $B so --arm k09_suatay_vdc:vft4v k09_suatay_vdcs1:vft4vs1 > $CD/so_b.log 2>&1 || exit 1
for x in "vft4v k09_suatay_vdc" "vft4vs1 k09_suatay_vdcs1"; do set -- $x
  f=experts/P4/oof/$2.pkl; n=p4_$2
  $RS $PY -m v6.product.ghep_thu --name $n --col ghep=$f:0 --col xoa=$f:1 --f03 0.004 --freg 0.005 --fh 0.0025 > $CD/gt_$n.log 2>&1 || exit 1
  dong $n $CD/dong_$2.txt
  [ -s $CD/dong_$1.txt ] || dong p4_$1_ns004 $CD/dong_$1.txt
done
$PY $K chinh --cap vft4v:k09_suatay_vdc vft4vs1:k09_suatay_vdcs1 --ra _B; rc=$?
P=$($PY -c "import json; print(int(json.load(open('$CD/cong_b.json'))['ok']))")
{ echo; echo "## Hướng B — verify + đặc trưng dấu cắt (tự ghi $(date '+%d/%m %H:%M'))"; echo; cat $CD/CHINH_B.md; echo; cat $CD/CONG_B.md; } >> $OUT
if [ $rc = 0 ] && [ "$P" = 1 ]; then
  cat > $H/cho/30_k09_suatay_b_bao.job <<'JOB'
# ETA: 150
# GPU: 0
# k09 huong B: cham bo bao (catlang B, T4.7 chi bao, xoakhop, vangtruoc, dieukien, kenh, ICSI, YODAS2) tren 2 seed (tu tao boi 10_k09_suatay_b_cong khi DAT)
bash experts/P4/n1011/k09_suatay/chuoi_b_bao.sh
JOB
  ctx "ĐẠT cổng, xếp 30_" "verify + đặc trưng dấu cắt: ĐẠT cổng proxy + chính thức 2 seed; đang chấm bộ báo — N1011_K09_SUATAY.md" $CD/CHINH_B.md
else
  ctx "TRƯỢT cổng" "verify + đặc trưng dấu cắt: trượt (proxy ok=$P, chính thức rc=$rc) — N1011_K09_SUATAY.md" $CD/CHINH_B.md
fi
echo HET
