#!/usr/bin/env bash
# P4 vong (a) 24/10 — bien the cot XOA KHONG hoc them (nen fcombo) — tach tac dong cua bien the khoi tac dong cua p4_hoc_kenh (kcombo tut), chay SAU run_kcombo.sh (khung + fuse1 da co):
#   kcombo_m1 : --mix-xoa 1.0  (chi HGB, bo tron logit p6)          -> tach phan hut thuoc HGB hay thuoc fuse1
#   kcombo_z  : --de-cu-xoa z   (them ung vien xoa tu buoc nhay khung XLS-R; dac trung natvi/naten tinh lai)
#   kcombo_zm1: ca hai
# Moi bien the: cham_bo_moi --cham-nat (p4_dieukien TRUOC) -> ghep_thu + 3 dong -> T4.5 kenh + dieu kien (chi tron pkl cua CHINH bien the).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"
export OMP_NUM_THREADS=8
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_fvariants.log; }
run() {  # ten  cac-co
  local b=$1; shift
  st "$b BAT DAU"
  $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban $b --cham-nat --bo p4_dieukien p4_dieukien_kenh --jobs 32 "$@" > $L/cham_$b.log 2>&1 || { st "$b cham loi"; return 1; }
  $RS $PY -m v6.product.ghep_thu --name p4_$b --col ghep=experts/P4/oof/$b.pkl:0 --col xoa=experts/P4/oof/$b.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > $L/ghepthu_$b.log 2>&1
  $RS $PY -X utf8 -B experts/P4/bao_3_dong.py --bound gt_p4_$b --out experts/P4/dem/bao_3_dong_p4_${b}_ns3.md > $L/b3_$b.log 2>&1
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag ${b}_kenh --bo p4_dieukien_kenh --oof experts/P4/oof/$b.pkl experts/P4/oof/${b}_p4_dieukien_kenh.pkl --rescore none > $L/dk_${b}_kenh.log 2>&1
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag $b --bo p4_dieukien --oof experts/P4/oof/$b.pkl experts/P4/oof/${b}_p4_dieukien.pkl --rescore none > $L/dk_$b.log 2>&1
  { echo "== $b"; grep "^| (" experts/P4/dem/bao_3_dong_p4_${b}_ns3.md; grep "^| " experts/P4/dem/DIEU_KIEN_${b}_kenh.md; grep "Nguong" experts/P4/dem/DIEU_KIEN_${b}_kenh.md | cut -c1-160; } | tee -a $L/run_fvariants.log
  st "$b XONG"
}
run fm1 --mix-xoa 1.0
run fz --de-cu-xoa z
run fzm1 --de-cu-xoa z --mix-xoa 1.0
st "HET"
