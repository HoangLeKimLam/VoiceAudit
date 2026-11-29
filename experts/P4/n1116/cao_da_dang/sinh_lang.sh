#!/usr/bin/env bash
# cao_da_dang: sinh bo tep dai + bo dieu kien cho mot nguon, kiem ca hai (chay tu KHO). Cho job sinh_dk_dd khac xong truoc (CPU <= 3).
#   bash experts/P4/n1116/cao_da_dang/sinh_lang.sh <nguon> <bo_tepdai> <tien_to> <bo_dk> <tien_to_dk>
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PATH=/data/work/longvnm/local/VoiceAudit_dl/ffmpeg_static/ffmpeg-7.0.2-amd64-static:$PATH
PY="taskset -c 20-26 nice -n 10 .venv/bin/python -X utf8 -B -W ignore"
$PY -m experts.P4.n1116.cao_da_dang.sinh_dd --nguon $1 --ten $2 --tien-to $3 && bash experts/P4/n1116/cao_da_dang/kiem.sh $2 || exit 1
while pgrep -f "[s]inh_dk_dd --vao" >/dev/null; do sleep 30; done
$PY -m experts.P4.n1116.cao_da_dang.sinh_dk_dd --vao $2 --ten $4 --tien-to $5 --jobs 3 && bash experts/P4/n1116/cao_da_dang/kiem.sh $4
echo "XONG rc=$?"
