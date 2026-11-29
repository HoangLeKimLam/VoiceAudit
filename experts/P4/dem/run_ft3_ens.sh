#!/usr/bin/env bash
# P4 08/11 23:00: ensemble FT -> fuse1'' -> verify_v1 hoc lai, thuoc ngansach3. Dung: run_ft3_ens.sh <tag>... (tag da dung bang ft3_ens.py)
# Doi run_ft3_cuoi.sh xong (CPU / khoa run_serial). Ra experts/P4/dem/FT3_ENS.md; cuoi chuoi tu ghi CONTEXT (danh dau «do script tu ghi»).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3_ens.log; RS="bash .tmp_v6/wf/run_serial.sh"
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OUT=experts/P4/dem/FT3_ENS.md
while pgrep -f "run_ft3_cuoi[.]sh" > /dev/null; do sleep 60; done
[ -f $OUT ] || echo "# Ensemble FT -> fuse1'' -> verify_v1 (ngansach3) — so verify_v1 (fcombo)" > $OUT
for t in "$@"; do
  st "$t: fuse1''"
  $PY -m experts.P4.ft3_ghep --tag $t > $L/ft3_ghep_$t.log 2>&1 || { st "$t ghep LOI"; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_f1p_$t --col ghep=experts/P4/oof/f1p_$t.pkl:0 --col xoa=experts/P4/oof/f1p_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_f1p_$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_f1p_$t --out experts/P4/dem/bao_3_dong_p4_f1p_${t}_ns3.md > /dev/null 2>&1
  st "$t: verify_v1 hoc lai (v$t)"
  OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban v$t --p6-tron $t --cham-nat --bo $BO --jobs 16 > $L/cham_v$t.log 2>&1 || { st "v$t cham LOI"; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_v$t --col ghep=experts/P4/oof/v$t.pkl:0 --col xoa=experts/P4/oof/v$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_v$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_v$t --out experts/P4/dem/bao_3_dong_p4_v${t}_ns3.md > /dev/null 2>&1
  { echo; echo "## $t"; echo; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_p4_f1p_$t.md | sed "s/MOI/fuse1'' $t/"; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_p4_v$t.md | sed "s/MOI/v$t/"
    echo; echo "3 dòng vi — fuse1'' / v$t:"; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_f1p_${t}_ns3.md; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_v${t}_ns3.md; } >> $OUT
  for b in p4_catlang_B p4_suatay_claude p4_vangtruoc p4_that_ngoai_yodas2 p4_that_ngoai_icsi amilong; do
    $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fcombo v$t --khong-vss > $L/td_v${t}_${b}_kv.log 2>&1
    echo "### $b (b)" >> $OUT; grep -E "^\| (fcombo|v$t) " experts/P4/dem/TEP_DAI_${b}_khongvss.md >> $OUT 2>/dev/null
  done
  st "$t XONG"
  { echo "Chuỗi run_ft3_ens.sh xong $t (do script tự ghi, Claude chưa đọc lại):"; grep -E "^\| v6nat(vi|en) \| v$t" .tmp_v6/results/ghep_thu_p4_v$t.md; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_v${t}_ns3.md | head -2; } \
    | $PY experts/P4/dem/ghi_context.py "§25 ensemble v$t (tự ghi)" "verify_v1 trên fuse1'' $t — xem FT3_ENS.md" > /dev/null
done
st "HET -> $OUT"
