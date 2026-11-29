#!/usr/bin/env bash
# P4 09/11: ghep muon tang verify (ft3_tron.py) — 4 cach dinh truoc: t1 ghep fcombo / xoa ve5 · t2 ghep fcombo / xoa tb{fcombo, ve5}
# · t3 ca hai kenh tb 7 ban · t4 ghep fcombo / xoa tb 7 ban -> ghep_thu + 3 dong + do_tep_dai (b) -> experts/P4/dem/TRON_VERIFY.md
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; OUT=experts/P4/dem/TRON_VERIFY.md
B7="fcombo vft3b vft3d ve3 vebd ve5 ve4"
$PY -m experts.P4.ft3_tron --ten t1 --ghep fcombo --xoa ve5 || exit 1
$PY -m experts.P4.ft3_tron --ten t2 --ghep fcombo --xoa fcombo ve5 || exit 1
$PY -m experts.P4.ft3_tron --ten t3 --ghep $B7 --xoa $B7 || exit 1
$PY -m experts.P4.ft3_tron --ten t4 --ghep fcombo --xoa $B7 || exit 1
echo "# Ghép muộn tầng verify — ngansach3 ($(date '+%d/%m %H:%M'))" > $OUT
for t in t1 t2 t3 t4; do
  $RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$t --out experts/P4/dem/bao_3_dong_p4_${t}_ns3.md > /dev/null 2>&1
  { echo; echo "## $t"; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_p4_$t.md; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_${t}_ns3.md; } >> $OUT
  for b in p4_catlang_B p4_suatay_claude p4_vangtruoc p4_that_ngoai_yodas2 p4_that_ngoai_icsi amilong; do
    $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fcombo $t --khong-vss > $L/td_${t}_${b}_kv.log 2>&1
    echo "### $b (b)" >> $OUT; grep -E "^\| $t " experts/P4/dem/TEP_DAI_${b}_khongvss.md >> $OUT 2>/dev/null
  done
done
echo HET >> $L/run_tron.log
