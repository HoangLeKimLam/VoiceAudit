#!/bin/bash
cd /data/work/longvnm/local/VoiceAudit_longvnm
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
P=experts/P4/p4_ghep_xoa_v1
.venv/bin/python -X utf8 -B -m v6.product.ghep_thu --name p4_ghep_xoa_v1_0412nm --col ghep=$P/oof_p4_ghep_xoa_v1.pkl:0 --col xoa=$P/oof_p4_ghep_xoa_v1.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > experts/P4/cache/n1204/ghep_thu.log 2>&1
echo "ghep_thu rc $?"
.venv/bin/python -X utf8 -B v6/product/bao_3_dong.py --bound gt_p4_ghep_xoa_v1_0412nm --out experts/P4/p4_ghep_xoa_v1/bao_3_dong_0412nm.md > experts/P4/cache/n1204/bao3.log 2>&1
echo "bao_3_dong rc $?"
