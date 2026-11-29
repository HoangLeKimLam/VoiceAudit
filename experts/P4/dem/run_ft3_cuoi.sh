#!/usr/bin/env bash
# P4 08/11: sau 5 fold FT-3r (B, D') + FT-2 — fuse1' = FT-3r (+) TCN; (1) fuse1' dung rieng; (2) verify_v1 hoc lai tren fuse1' (--p6-tron). Thuoc chinh thuc.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; LOG=$L/run_ft3_cuoi.log; RS="bash .tmp_v6/wf/run_serial.sh"
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_ft3_cuoi.pid
du() { for t in ft3b ft3d; do [ -f $L/ft3_$t.xong ] || return 1; for f in 1 2 3 4; do [ -f $L/ft3_${t}_f$f.xong ] || return 1; done; done
       for f in 0 1 2 3 4; do [ -f $L/ft3_ft2_f$f.xong ] || return 1; done; return 0; }
while ! du; do sleep 120; grep -q "LOI" $L/run_ft3_5fold.log && { st "co job LOI trong run_ft3_5fold.log — dung"; exit 1; }; done
BO="p4_catlang_B p4_xoakhop_mophong p4_suatay_mophong p4_vangtruoc p4_tachkenh p4_dieukien p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong"
OUT=experts/P4/dem/FT3_5FOLD.md
echo "# FT-3r 5 fold — fuse1' = FT-3r (+) TCN, thước chính thức ngansach3 ($(date '+%d/%m/%Y %H:%M'))" > $OUT
for t in ft3b ft3d; do
  st "$t: dung fuse1'"
  $PY -m experts.P4.ft3_ghep --tag $t > $L/ft3_ghep_$t.log 2>&1 || { st "$t ghep LOI"; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_f1p_$t --col ghep=experts/P4/oof/f1p_$t.pkl:0 --col xoa=experts/P4/oof/f1p_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_f1p_$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_f1p_$t --out experts/P4/dem/bao_3_dong_p4_f1p_${t}_ns3.md > /dev/null 2>&1
  st "$t: hoc lai verify_v1 tren fuse1' (v$t)"
  OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban v$t --p6-tron $t --cham-nat --bo $BO --jobs 16 > $L/cham_v$t.log 2>&1 || { st "v$t cham LOI"; continue; }
  $RS $PY -m v6.product.ghep_thu --name p4_v$t --col ghep=experts/P4/oof/v$t.pkl:0 --col xoa=experts/P4/oof/v$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/gt_v$t.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_v$t --out experts/P4/dem/bao_3_dong_p4_v${t}_ns3.md > /dev/null 2>&1
  { echo; echo "## $t"; echo; echo "fuse1' dùng riêng (ghep_thu MOI) / verify_v1 trên fuse1' (v$t):"
    grep -E "^\| v6nat(vi|en) \| (nen|MOI)" .tmp_v6/results/ghep_thu_p4_f1p_$t.md; grep -E "^\| v6nat(vi|en) \| MOI" .tmp_v6/results/ghep_thu_p4_v$t.md | sed "s/MOI/MOI v$t/"
    echo; echo "3 dòng vi — fuse1' / v$t:"; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_f1p_${t}_ns3.md; grep -E "^\| \(" experts/P4/dem/bao_3_dong_p4_v${t}_ns3.md; } >> $OUT
  for b in p4_catlang_B p4_suatay_claude p4_that_ngoai_datahive p4_that_ngoai_yodas2 p4_that_ngoai_icsi p4_that_ngoai_cvvi p4_that_ngoai_cven p4_tepdai_dev_vi p4_tepdai_dev_en amilong p4_vangtruoc; do
    for kv in "" "--khong-vss"; do
      $PY -X utf8 -m experts.P4.do_tep_dai --bo $b --arms fcombo v$t $kv > $L/td_v${t}_${b}${kv:+_kv}.log 2>&1
      echo "### $b ${kv:+(b)}${kv:-(a)}" >> $OUT; grep -E "^\| (fcombo|v$t) " experts/P4/dem/TEP_DAI_${b}${kv:+_khongvss}.md >> $OUT 2>/dev/null
    done
  done
  for b in p4_dieukien p4_tachkenh; do
    $PY -X utf8 -m experts.P4.do_dieu_kien --tag v${t}_$b --bo $b --oof experts/P4/oof/v$t.pkl experts/P4/oof/v${t}_$b.pkl --rescore none > $L/dk_v${t}_$b.log 2>&1
    { echo; echo "### $b (v$t, × mức gốc)"; grep -E "^\|" experts/P4/dem/DIEU_KIEN_v${t}_$b.md | head -12; } >> $OUT
  done
done
st "HET -> $OUT"
