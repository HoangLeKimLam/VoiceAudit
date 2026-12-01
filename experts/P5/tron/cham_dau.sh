#!/bin/bash
# cham ban tron voi COT dau ca tep khac (0 = TB nua tren, 1 = phan vi 90 % (mac dinh cu), 2 = trung binh)   (cham_dau.sh <ten> <cot>)
cd "$(dirname "$(readlink -f "$0")")/../../.."; t=$1; c=$2; n=${t}_h$c; L=experts/P5/tron/cham_$n.log
nice -n 15 .venv/bin/python -m v6.product.ghep_thu --name p5_$n --col ttsr=experts/P5/e3_moi/oof_e3m_$t.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_$t.pkl:$c --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_$n.log 2>&1
nice -n 15 .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py gt_p5_$n 2>&1 | grep -E "^doi_ghep +v6natvi" > $L
nice -n 15 .venv/bin/python experts/P5/phan_tich/so_nen_tat.py gt_p5_$n 2>&1 | grep -E "!|Req4|may_ca_file" >> $L
grep "03_chen_giong_may/toan" .tmp_v6/results/ghep_thu_p5_$n.md >> $L
cat $L
