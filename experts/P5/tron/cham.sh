#!/bin/bash
# cham mot ban tron: lam_muot -> ghep_thu -> mo_phong_8a + mo_phong_ghep   (cham.sh <ten>)
cd "$(dirname "$(readlink -f "$0")")/../../.."; t=$1; L=experts/P5/tron/cham_$t.log
nice -n 15 .venv/bin/python experts/P5/e3_moi/lam_muot.py _$t > /dev/null
nice -n 15 .venv/bin/python -m v6.product.ghep_thu --name p5_$t --col ttsr=experts/P5/e3_moi/oof_e3m_$t.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_$t.log 2>&1
nice -n 15 .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py gt_p5_$t 2>&1 | grep -E "^(goc|doi_ghep) " > $L
nice -n 15 .venv/bin/python experts/P5/phan_tich/mo_phong_ghep.py gt_p5_$t experts/P5/e3_moi/oof_e3m_$t.pkl 0.005 2>&1 | grep natvi >> $L
cat $L
