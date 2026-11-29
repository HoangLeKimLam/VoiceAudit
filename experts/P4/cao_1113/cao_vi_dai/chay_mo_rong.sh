#!/usr/bin/env bash
# cao_vi_dai: lo mo rong = liet ke video kenh (kenh.py) -> chon <= N video MOI / kenh (<= 60 phut) -> chay_lo.sh --ngoai-le.
#   bash experts/P4/cao_1113/cao_vi_dai/chay_mo_rong.sh <kenh.tsv> <ten_lo> <N>
# KHONG sua tep nay khi dang chay.
set -uo pipefail
cd "$(dirname "$0")"
PY="../../../../.venv/bin/python -X utf8 -B"
C=../../../../data/scrape/cao_vi_dai/chon
T="taskset -c 33-39 nice -n 10"
$T $PY kenh.py "$1" --max 40
$T $PY chon.py --video "$1" $C/video_$2.txt --moi-kenh $3 --max-dur 3600
bash chay_lo.sh $C/video_$2.txt --ngoai-le
echo "XONG mo rong $2 $(date +%T)"
