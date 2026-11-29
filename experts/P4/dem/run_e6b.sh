#!/usr/bin/env bash
# P4 09/11: E6b am cung DUNG MIEN (p4_hoc_am_mien: EDACC / VoxPopuli dev, nguoi noi ngoai naten).
# (1) trich khung + fuse1 (CPU 12 luong; GPU dang ban) // (2) diem 5 thanh vien FT tren tap do (ft3.py chambo, CPU) ->
# (3) vam = verify_v1 + hoc them am mien; vfdt5am = vfdt5 + hoc them am mien -> ghep_thu, 3 dong, do_tep_dai (icsi, amilong, tep dai en) -> E6B.md, tu ghi CONTEXT
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; LOG=$L/run_e6b.log; OUT=experts/P4/dem/E6B.md; B=p4_hoc_am_mien
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
st "trich khung $B (CPU) // chambo 5 thanh vien (CPU)"
( CUDA_VISIBLE_DEVICES= $PY experts/P4/trich_khung.py chay --bo $B --threads 12 > $L/trich_$B.log 2>&1 && $PY experts/P4/trich_khung.py gop --bo $B > $L/gop_$B.log 2>&1 ) &
P1=$!
( for t in ft2 ft3b ft3d ft3bs1 ft3ds1; do for f in 0 1 2 3 4; do
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 $PY experts/P4/ft3.py chambo --fold $f --tag $t --bo $B >> $L/chambo_$B.log 2>&1 || exit 1; done; done ) &
P2=$!
wait $P1 || { st "trich LOI"; exit 1; }; st "trich xong"
EV="p4_that_ngoai_icsi amilong p4_tepdai_dev_en p4_catlang_B p4_suatay_claude p4_vangtruoc p4_xoakhop_mophong"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban vam --them-hoc $B --cham-nat --bo $EV --jobs 16 > $L/cham_vam.log 2>&1 || st "vam LOI"
wait $P2 || { st "chambo thanh vien LOI"; }
st "chambo xong -> vfdt5am"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban vfdt5am --them-hoc $B --ft-dt ft2,ft3b,ft3d,ft3bs1,ft3ds1 --cham-nat --bo $EV --jobs 16 > $L/cham_vfdt5am.log 2>&1 || st "vfdt5am LOI"
echo "# E6b — âm cứng đúng miền (EDACC / VoxPopuli dev) ($(date '+%d/%m %H:%M'))" > $OUT
for t in vam vfdt5am; do
  [ -f experts/P4/oof/$t.pkl ] || continue
  $RS $PY -m v6.product.ghep_thu --name p4_$t --col ghep=experts/P4/oof/$t.pkl:0 --col xoa=experts/P4/oof/$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$t --out experts/P4/dem/bao_3_dong_p4_${t}_ns3.md > /dev/null 2>&1
  { echo; echo "## $t"; grep -E "^\| v6nat(vi|en) \| MOI|03_ghep_giong_that" .tmp_v6/results/ghep_thu_p4_$t.md; grep -E "^\| \((a|b)\)" experts/P4/dem/bao_3_dong_p4_${t}_ns3.md; } >> $OUT
  for b in p4_that_ngoai_icsi amilong p4_tepdai_dev_en; do
    $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fcombo $t > $L/td_${t}_$b.log 2>&1
    echo "### $b (a)" >> $OUT; grep -E "^\| (fcombo|$t) " experts/P4/dem/TEP_DAI_${b}.md >> $OUT 2>/dev/null
  done
done
{ echo "E6b xong (do script tự ghi, Claude chưa đọc lại):"; grep -E "^## |MOI|03_ghep|^\| \(b\)" $OUT; } | $PY experts/P4/dem/ghi_context.py "§26 E6b âm đúng miền (tự ghi)" "vam / vfdt5am — xem experts/P4/dem/E6B.md" > /dev/null
st HET
