#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train.log 2>&1
echo "EXIT $?" >> experts/P5/e6_l4/train.log
