#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
L=experts/P5/du_lieu/cao.log
until grep -q "^XONG_META" $L; do sleep 120; done
for lg in vi en; do nice -n 15 .venv/bin/python experts/P5/du_lieu/cao_giong_may.py tai --lang $lg >> $L 2>&1; done
echo "XONG_TAI $(date)" >> $L
