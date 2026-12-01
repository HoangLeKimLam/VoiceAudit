#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/du_lieu/cao_ht.log
for lg in vi en; do for b in tim meta tai; do nice -n 15 .venv/bin/python experts/P5/du_lieu/cao_giong_may.py $b --lang $lg --kieu hoithoai >> $L 2>&1; done; done
echo "XONG $(date)" >> $L
