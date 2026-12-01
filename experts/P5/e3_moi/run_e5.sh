#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../../.."
export OMP_NUM_THREADS=4
P5_TAG=_e5 P5_E3_HARDNEG=1 nice -n 15 taskset -c 0-3 .venv/bin/python experts/P5/e3_moi/train.py > experts/P5/e3_moi/train_e5.log 2>&1 || exit 1
nice -n 15 taskset -c 0-3 .venv/bin/python experts/P5/e3_moi/lam_muot.py _e5 >> experts/P5/e3_moi/train_e5.log 2>&1 || exit 1
nice -n 15 taskset -c 0-3 .venv/bin/python -m v6.product.ghep_thu --name p5_e5m --col ttsr=experts/P5/e3_moi/oof_e3m_e5.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_e5.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_e5.log 2>&1
echo XONG >> experts/P5/e3_moi/train_e5.log
