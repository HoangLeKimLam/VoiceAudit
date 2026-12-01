#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
L=experts/P5/du_lieu/cao.log
for lg in vi en; do
  nice -n 15 .venv/bin/python experts/P5/du_lieu/cao_giong_may.py tim --lang $lg >> $L 2>&1
  nice -n 15 .venv/bin/python experts/P5/du_lieu/cao_giong_may.py meta --lang $lg >> $L 2>&1
done
echo "XONG_META $(date)" >> $L
