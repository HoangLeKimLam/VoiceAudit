#!/bin/bash
# 05/12: cham theo THUOC 04/12 (ghep_thu moi: bo VSS, nhan sau 01/12). Dung cot oof_e3m_<ten> + heads_e3m_<ten> co san; ten moi <ten>_t4 de khong de len so thuoc cu.  (cham_t4.sh <ten>)
cd "$(dirname "$(readlink -f "$0")")/../../.."; t=$1; n=${t}_t4; L=experts/P5/tron/cham_$n.log
nice -n 15 .venv/bin/python -m v6.product.ghep_thu --name p5_$n --col ttsr=experts/P5/e3_moi/oof_e3m_$t.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_$n.log 2>&1
nice -n 15 .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py gt_p5_$n 2>&1 | grep -E "^(goc|doi_ghep) " > $L
nice -n 15 .venv/bin/python experts/P5/phan_tich/req10_11_may.py gt_p5_$n >> $L 2>&1
cat $L
