#!/bin/bash
# 05/12: cho p5_sua02b xong -> cham t4bTs tren bo moi (truoc khi hoc) -> hoc t4bTs2 (them p5_sua02b) -> so sanh tren bo P5
cd "$(dirname "$(readlink -f "$0")")"; R=../../..
until grep -q "^XONG" ../du_lieu/sua02b.log 2>/dev/null; do sleep 30; done
P5_E6_FR=xlsr_l4full_p5 nice -n 10 $R/.venv/bin/python -W ignore cham_bo_moi.py _t4bTs tcn p5_sua02b _s3 > chuoi_s2b.log 2>&1
P5_E6_FR=xlsr_l4full_p5 nice -n 10 $R/.venv/bin/python -W ignore cham_bo_moi.py _t4bT tcn p5_sua02,p5_sua02b _s3 >> chuoi_s2b.log 2>&1
./run_t4bTs2.sh
P5_E6_FR=xlsr_l4full_p5 nice -n 10 $R/.venv/bin/python -W ignore so_sanh.py --thuoc-moi --e6 oof_e6_t4bT_s3.pkl --them "E6Ts=oof_e6_t4bTs_s3.pkl,E6Ts2=oof_e6_t4bTs2.pkl" > so_sanh_Ts2.md 2>&1
echo "XONG chuoi $(date)" >> chuoi_s2b.log
