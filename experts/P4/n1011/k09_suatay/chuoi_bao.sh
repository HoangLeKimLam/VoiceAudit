#!/usr/bin/env bash
# k09_suatay 10/11: CHAM bo bao + dev voi s da khoa ($1) tren 2 seed nen -> N1011_K09_SUATAY.md (noi them) + CONTEXT. KHONG sua tep nay khi dang chay.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; M="-m experts.P4.n1011.k09_suatay.dau_cat"; CD=experts/P4/cache/n1011_k09_suatay; OUT=experts/P4/dem/N1011_K09_SUATAY.md; S=$1
BB="p4_catlang_B p4_suatay_claude p4_xoakhop_mophong p4_vangtruoc p4_dieukien p4_dieukien_kenh p4_that_ngoai_icsi p4_that_ngoai_yodas2"
$PY $M tinh --bo $BB || exit 1
$PY $M hoc || exit 1
$PY $M gop --s $S --base vft4v vft4vs1 --bo p4_suatay_mophong $BB || exit 1
$PY $M bao --s $S --base vft4v vft4vs1 > $CD/bao.log 2>&1 || exit 1
{ echo; echo "## Bộ báo (30_, s = $S)"; echo; cat $CD/BAO_vft4v.md; echo; cat $CD/BAO_vft4vs1.md; } >> $OUT
{ echo "Bảng gộp (T4.7 = p4_suatay_claude, chỉ báo):"; grep -E "^\| p4_" $CD/BAO_vft4v.md | head -24; } > $CD/ctx_bao.txt
$PY experts/P4/dem/ghi_context.py "§32 k09_suatay bộ báo (tự ghi)" "dấu công cụ cắt s = $S: catlang B / T4.7 / kênh / ICSI — xem N1011_K09_SUATAY.md" < $CD/ctx_bao.txt > /dev/null
echo HET
