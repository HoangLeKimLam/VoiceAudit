#!/usr/bin/env bash
# P4 25/10 (CONTEXT §19.1 + §19.4): du lieu cho H0 (p4_dieukien_loc) va detector chi bien v2 (p4_hoc_bien, p4_hoc_bien_csm).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; L=experts/P4/dem/log
echo $$ > $L/run_bien_data.pid
export PATH=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static:$PATH OMP_NUM_THREADS=1
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a $L/run_bien_data.log; }
kiem() { $PY -m v6.data.lockbox check data_labels/v6/$1/manifest.json 2>&1 | grep -q '"ok": true' && st "$1 lockbox ok" || { st "$1 lockbox KHONG ok -> DUNG"; exit 1; }; }
trich() {  # bo gpu
  CUDA_VISIBLE_DEVICES=$2 OMP_NUM_THREADS=8 $PY experts/P4/trich_khung.py chay --bo $1 --shard 0 --nshard 1 --threads 8 --gpu > $L/trich_$1.log 2>&1 || { st "trich $1 loi"; return 1; }
  $PY experts/P4/trich_khung.py gop --bo $1 2>&1 | tail -1 | tee -a $L/run_bien_data.log
}
st "sinh p4_dieukien_loc"
$PY -m experts.P4.sinh_hoc_bien loc --jobs 24 > $L/sinh_loc.log 2>&1 || { st "sinh loc loi"; exit 1; }
tail -1 $L/sinh_loc.log | tee -a $L/run_bien_data.log
$PY -m v6.data.kiem_bo data_labels/v6/p4_dieukien_loc/manifest.json --moi 2>&1 | tail -1 | tee -a $L/run_bien_data.log
kiem p4_dieukien_loc
( trich p4_dieukien_loc 6 && st "cham loc" && \
  OMP_NUM_THREADS=8 bash .tmp_v6/wf/run_serial.sh $PY -X utf8 -m experts.P4.cham_bo_moi --bo p4_dieukien_loc --ban fcombo --jobs 16 > $L/cham_fcombo_loc.log 2>&1 && \
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag fuse1_loc --bo p4_dieukien_loc --oof .tmp_v6/cache/boundary_oof_fuse1.pkl experts/P4/oof/fuse1_p4_dieukien_loc.pkl --rescore none > $L/dk_fuse1_loc.log 2>&1 && \
  $PY -X utf8 -m experts.P4.do_dieu_kien --tag verify_v1_loc --bo p4_dieukien_loc --oof experts/P4/oof/fcombo_v_vbal.pkl experts/P4/oof/fcombo_p4_dieukien_loc.pkl --rescore none > $L/dk_verify_loc.log 2>&1 && \
  st "H0 loc XONG" ) &
st "sinh p4_hoc_bien (rv + kn/lp)"
$PY -m experts.P4.sinh_hoc_bien hoc --jobs 24 > $L/sinh_hoc_bien.log 2>&1 || { st "sinh hoc loi"; exit 1; }
tail -1 $L/sinh_hoc_bien.log | tee -a $L/run_bien_data.log
kiem p4_hoc_bien
( trich p4_hoc_bien 7 && st "trich p4_hoc_bien XONG" ) &
st "sinh p4_hoc_bien_csm"
$PY -m experts.P4.sinh_hoc_bien csm --n 4000 --jobs 24 > $L/sinh_csm.log 2>&1 || { st "sinh csm loi"; exit 1; }
tail -1 $L/sinh_csm.log | tee -a $L/run_bien_data.log
kiem p4_hoc_bien_csm
wait
trich p4_hoc_bien_csm 6 && st "trich csm XONG"
st "HET"
