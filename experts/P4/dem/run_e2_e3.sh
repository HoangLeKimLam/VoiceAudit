#!/usr/bin/env bash
# P4 08/11: E2 (sua thuoc: catlang A / B, vang truoc, tach kenh) roi E3 buoc 1 (cong FT-3r) — lanes/P4/NGHIEN_CUU_0711.md §5.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log; RS="bash .tmp_v6/wf/run_serial.sh"; LOG=$L/run_e2_e3.log
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf
source experts/P4/dem/gpu_chon.sh
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $LOG; }
echo $$ > $L/run_e2_e3.pid
SETS="p4_catlang_A p4_catlang_B p4_vangtruoc"
[ -n "${ASR_PID:-}" ] && while kill -0 "$ASR_PID" 2>/dev/null; do sleep 30; done      # doi ASR tieng Anh xong (khong dung pgrep -f: tu khop chinh shell)
st "E2 sinh (a), (b)"
[ -f data_labels/v6/p4_catlang_A/manifest.json ] && [ -f data_labels/v6/p4_vangtruoc/manifest.json ] && st "E2 (a), (b) da co" || $PY -m experts.P4.e2_sua_thuoc sinh 2>&1 | grep -vi warn | tee -a $LOG || { st "E2 sinh loi"; exit 1; }
for b in $SETS; do
  $PY -m v6.data.kiem_bo data_labels/v6/$b/manifest.json --moi 2>&1 | tail -2 | tee -a $LOG
  $PY -m v6.data.lockbox check data_labels/v6/$b/manifest.json 2>&1 | grep -q '"ok": true' && st "$b lockbox ok" || st "$b LOCKBOX KHONG OK"
done
for b in $SETS; do
  g=$(gpu_chon 2600); st "E2 trich khung $b GPU='$g'"
  if [ -n "$g" ]; then CUDA_VISIBLE_DEVICES=$g $PY experts/P4/trich_khung.py chay --bo $b --gpu > $L/trich_$b.log 2>&1
  else CUDA_VISIBLE_DEVICES= $PY experts/P4/trich_khung.py chay --bo $b --threads 8 > $L/trich_$b.log 2>&1; fi || { st "trich loi $b"; continue; }
  $PY experts/P4/trich_khung.py gop --bo $b 2>&1 | tail -1 | tee -a $LOG
done
while [ ! -f $L/p4_tachkenh.xong ]; do sleep 30; done            # tach kenh do chuoi P trich
SETS="$SETS p4_tachkenh"
unset CUDA_VISIBLE_DEVICES
st "E2 cham verify_v1"
OMP_NUM_THREADS=8 $RS $PY -X utf8 -m experts.P4.cham_bo_moi --ban fcombo --bo $SETS --jobs 16 > $L/cham_fcombo_e2.log 2>&1 || st "E2 cham loi"
$PY -X utf8 -m experts.P4.e2_sua_thuoc bao > $L/e2_bao.log 2>&1 || st "E2 bao loi"
$PY -X utf8 -m experts.P4.do_dieu_kien --tag fuse1_tachkenh --bo p4_tachkenh --oof .tmp_v6/cache/boundary_oof_fuse1.pkl experts/P4/oof/fuse1_p4_tachkenh.pkl --rescore none > $L/dk_fuse1_tachkenh.log 2>&1 || st "dk fuse1 loi"
$PY -X utf8 -m experts.P4.do_dieu_kien --tag verify_v1_tachkenh --bo p4_tachkenh --oof experts/P4/oof/fcombo_v_vbal.pkl experts/P4/oof/fcombo_p4_tachkenh.pkl --rescore none > $L/dk_verify_tachkenh.log 2>&1 || st "dk verify loi"
st "E2 XONG -> experts/P4/dem/E2_SUA_THUOC.md, DIEU_KIEN_*_tachkenh.md"
export CUDA_VISIBLE_DEVICES=$(gpu_chon 3000)
st "E3 cong (GPU='${CUDA_VISIBLE_DEVICES}')"
OMP_NUM_THREADS=8 $PY -X utf8 -m experts.P4.e3_cong_ssl chay > $L/e3_cong.log 2>&1 || st "E3 loi"
st "HET E2 + E3"
