#!/usr/bin/env bash
# P4 08/11 chuoi R: E4b (cham vu oan hoi thoai: datahive, yodas2, icsi) + E6 (hoc them AM CUNG tu tep that ngoai -> amcombo).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; LOG=$L/run_e6.log
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_e6.pid
HT="p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi"
E4="p4_that_ngoai_cvvi p4_that_ngoai_fosd p4_that_ngoai_vlsp p4_that_ngoai_cven"
for b in $HT; do
  g=$(gpu_chon 2600); st "E4b trich khung $b GPU='$g'"
  if [ -n "$g" ]; then CUDA_VISIBLE_DEVICES=$g $PY experts/P4/trich_khung.py chay --bo $b --gpu > $L/trich_$b.log 2>&1
  else CUDA_VISIBLE_DEVICES= $PY experts/P4/trich_khung.py chay --bo $b --threads 8 > $L/trich_$b.log 2>&1; fi || { st "trich loi $b"; continue; }
  $PY experts/P4/trich_khung.py gop --bo $b 2>&1 | tail -1 | tee -a $LOG
done
st "E4b cham verify_v1"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban fcombo --bo $HT --jobs 16 > $L/cham_fcombo_e4b.log 2>&1 || st "E4b cham loi"
while [ ! -f $L/p4_hoc_am_ngoai.xong ]; do sleep 30; done            # tap hoc am do chuoi P trich khung
st "E6 hoc amcombo (+ p4_hoc_am_ngoai) va cham"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban amcombo --them-hoc p4_hoc_am_ngoai --cham-nat \
  --bo $E4 $HT p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_khacnguoi_mophong p4_tepdai_dev_vi p4_tepdai_dev_en amilong --jobs 16 > $L/cham_amcombo.log 2>&1 || { st "E6 cham loi"; exit 1; }
$RS $PY -m v6.product.ghep_thu --name p4_amcombo --col ghep=experts/P4/oof/amcombo.pkl:0 --col xoa=experts/P4/oof/amcombo.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_amcombo.log 2>&1
$RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_amcombo --out experts/P4/dem/bao_3_dong_p4_amcombo_ns3.md > $L/b3_amcombo.log 2>&1
OUT=experts/P4/dem/E6_AM_NGOAI.md
{ echo "# E6 — học thêm âm cứng từ tệp thật ngoài (amcombo) + E4b vu oan hội thoại ($(date '+%d/%m/%Y %H:%M'))"; echo
  echo "amcombo = verify_v1 (fcombo) + học thêm p4_hoc_am_ngoai (2 336 tệp thật CV vi train/other, FOSD 1, VLSP 1-2, CV en dev; chỉ làm âm). Bộ chấm tách hẳn."; echo
  echo "## Clip sạch (ghep_thu ngansach3)"; grep -E "^\| v6nat(vi|en) \| (nen|MOI)" .tmp_v6/results/ghep_thu_p4_amcombo.md; echo
  echo "verify_v1 (MOI của p4_fcombo):"; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_p4_fcombo.md; echo
  echo "## 3 dòng tiếng Việt (amcombo)"; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_amcombo_ns3.md; echo; } > $OUT
for b in $E4 $HT p4_catlang_B p4_tepdai_dev_vi p4_tepdai_dev_en amilong; do
  for kv in "" "--khong-vss"; do
    $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fuse1 fcombo amcombo $kv > $L/td_e6_${b}${kv:+_kv}.log 2>&1 || st "do_tep_dai loi $b $kv"
    echo "## $b ${kv:+(dòng b)}${kv:-(dòng a)}" >> $OUT
    grep -E "^\| (fuse1|fcombo|amcombo) " experts/P4/dem/TEP_DAI_${b}${kv:+_khongvss}.md >> $OUT 2>/dev/null; echo >> $OUT
  done
done
for b in p4_xoakhop_mophong p4_suatay_mophong p4_khacnguoi_mophong; do
  echo "## $b (MOPHONG)" >> $OUT; grep -E "^\| (amcombo|fcombo) " experts/P4/dem/MOPHONG_amcombo_$b.md experts/P4/dem/MOPHONG_fcombo_$b.md 2>/dev/null >> $OUT; echo >> $OUT
done
st "HET E6 -> $OUT"
