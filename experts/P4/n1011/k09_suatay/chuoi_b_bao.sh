#!/usr/bin/env bash
# k09 huong B buoc 3 (CPU): cham bo bao bang cung cau hinh da khoa (2 seed) -> BAO_B.md noi vao N1011_K09_SUATAY.md + CONTEXT. KHONG sua khi dang chay.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K="-m experts.P4.n1011.k09_suatay.dau_cat"; B="-m experts.P4.n1011.k09_suatay.cham_dc"; CD=experts/P4/cache/n1011_k09_suatay
RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/N1011_K09_SUATAY.md
BB="p4_catlang_B p4_suatay_claude p4_xoakhop_mophong p4_vangtruoc p4_dieukien p4_dieukien_kenh p4_that_ngoai_icsi p4_that_ngoai_yodas2"
$PY $K tinh --bo $BB || exit 1
miss=0; for b in $BB; do [ -f experts/P4/oof/k09_suatay_dc_$b.pkl ] || miss=1; done
[ $miss = 0 ] || $PY $K hoc || exit 1
for x in "ft4v k09_suatay_vdc" "ft4vs1 k09_suatay_vdcs1"; do set -- $x
  OMP_NUM_THREADS=1 $RS $PY -X utf8 $B --ban $2 --p6-tron $1 --them-hoc p4_catlang_A --jobs 1 --bo $BB > $CD/cham_bao_$2.log 2>&1 || exit 1
done
$PY $B so --bao --arm k09_suatay_vdc:vft4v k09_suatay_vdcs1:vft4vs1 > $CD/so_b_bao.log 2>&1 || exit 1
{ echo; echo "## Hướng B — bộ báo (tự ghi $(date '+%d/%m %H:%M'))"; echo; cat $CD/BAO_B.md; } >> $OUT
{ echo "Hướng B bộ báo (T4.7 = p4_suatay_claude, chỉ báo):"; grep -E "^\| (p4_|nat)" $CD/BAO_B.md | grep -v "| that |" | head -30; } > $CD/ctx_b_bao.txt
$PY experts/P4/dem/ghi_context.py "§32 k09_suatay hướng B bộ báo (tự ghi)" "verify + đặc trưng dấu cắt, 2 seed: catlang B / T4.7 / kênh — N1011_K09_SUATAY.md" < $CD/ctx_b_bao.txt > /dev/null
echo HET
