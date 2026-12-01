#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
OMP_NUM_THREADS=2 nice -n 15 taskset -c 4-7 .venv/bin/python -W ignore experts/P5/du_lieu/xu_ly_sau.py > experts/P5/du_lieu/xu_ly_sau.log 2>&1
echo "EXIT $?" >> experts/P5/du_lieu/xu_ly_sau.log
.venv/bin/python -m v6.data.kiem_bo data_labels/v6/p5_xu_ly/manifest.json --moi >> experts/P5/du_lieu/xu_ly_sau.log 2>&1
.venv/bin/python -m v6.data.lockbox check data_labels/v6/p5_xu_ly/manifest.json >> experts/P5/du_lieu/xu_ly_sau.log 2>&1
echo XONG >> experts/P5/du_lieu/xu_ly_sau.log
