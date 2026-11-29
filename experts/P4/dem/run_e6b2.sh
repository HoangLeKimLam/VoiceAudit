#!/usr/bin/env bash
# P4 09/11 10:20: chambo 5 thanh vien FT tren p4_hoc_am_mien bang GPU 0 (CPU khong chay duoc: ft.py can CUDA) -> doi run_e6b.sh HET -> vfdt5am
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; LOG=$L/run_e6b.log; OUT=experts/P4/dem/E6B.md; B=p4_hoc_am_mien
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.15
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
st "e6b2: chambo 5 thanh vien tren GPU 0"
for t in ft2 ft3b ft3d ft3bs1 ft3ds1; do for f in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=0 $PY experts/P4/ft3.py chambo --fold $f --tag $t --bo $B >> $L/chambo_${B}_gpu.log 2>&1 || { st "chambo $t f$f LOI"; exit 1; }
done; done
st "e6b2: chambo xong; doi run_e6b.sh"
until grep -q "HET" $LOG; do sleep 60; done
EV="p4_that_ngoai_icsi amilong p4_tepdai_dev_en p4_catlang_B p4_suatay_claude p4_vangtruoc p4_xoakhop_mophong"
t=vfdt5am
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $t --them-hoc $B --ft-dt ft2,ft3b,ft3d,ft3bs1,ft3ds1 --cham-nat --bo $EV --jobs 16 > $L/cham_$t.log 2>&1 || { st "$t LOI"; exit 1; }
$RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
$RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$t --out experts/P4/dem/bao_3_dong_p4_${t}_ns3.md > /dev/null 2>&1
{ echo; echo "## $t"; grep -E "^\| v6nat(vi|en) \| MOI|03_ghep_giong_that" .tmp_v6/results/ghep_thu_p4_$t.md; grep -E "^\| \((a|b)\)" experts/P4/dem/bao_3_dong_p4_${t}_ns3.md; } >> $OUT
for b in p4_that_ngoai_icsi amilong p4_tepdai_dev_en; do
  $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fcombo vam $t > $L/td_${t}_$b.log 2>&1
  echo "### $b (a)" >> $OUT; grep -E "^\| (fcombo|vam|$t) " experts/P4/dem/TEP_DAI_${b}.md >> $OUT 2>/dev/null
done
{ echo "vfdt5am xong (do script tự ghi, Claude chưa đọc lại):"; grep -E "^## vfdt5am" -A7 $OUT | grep -E "MOI|03_ghep|\(b\)"; } | $PY experts/P4/dem/ghi_context.py "§26 E6b vfdt5am (tự ghi)" "vfdt5 + âm miền — xem E6B.md" > /dev/null
st "e6b2 HET"
