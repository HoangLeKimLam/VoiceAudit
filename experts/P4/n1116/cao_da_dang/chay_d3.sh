#!/usr/bin/env bash
# cao_da_dang dot 3 (<lang>): cho dot 2 tai xong -> them <= 3 video MOI / kenh da qua loc o dot 1 (kenh.py da liet ke) + video_d3 (kenh moi, vi)
# -> chay_d.sh. KHONG sua tep nay khi dang chay.   CDD_LANG=<vi|en> bash chay_d3.sh
set -uo pipefail
cd "$(dirname "$0")"
L=$CDD_LANG; C=../../../../data/scrape/cao_dd_$L/chon
until ! ps -eo args | grep -q "[c]hay_d.sh .*cao_dd_$L/chon/video_d[12]" && grep -q "XONG lo" ../../../../data/scrape/cao_dd_$L/log/d2.log; do sleep 60; done
../../../../.venv/bin/python -X utf8 -B chon.py --video $C/kenh_qua_loc_d1.tsv $C/video_d3b.txt --moi-kenh 3 --max-dur 3600
cat $C/video_d3b.txt $( [ -f $C/video_d3.txt ] && echo $C/video_d3.txt ) > $C/video_d3all.txt
bash chay_d.sh $C/video_d3all.txt
