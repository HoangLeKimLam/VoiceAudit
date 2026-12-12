#!/bin/bash
# 06/12 A3O: xep job cat phan be (3 manh, tep that + vet cat tu tao; phan U0 da xep rieng 9f_a3o_02_cat_u0_*) va trich (2 manh: be, moi tep ds()). $1 = be (gia thuyet cach bang dau phay)
set -euo pipefail
cd /data/work/longvnm/local/VoiceAudit_longvnm
BE="$1"; U0="48000/576/sin,44100/576/sin,44100/1024/sin,48000/1024/sin,44100/1024/sk"; Q=experts/P4/dem/hang/cho
for j in 0 1 2; do cat > $Q/9f_a3o_02_cat_be_s$j.job <<EOF
# ETA: 15
# GPU: 900
# DEP: true
# 06/12 A3O buoc 2b (chi tep THAT + vet cat tu tao): z cho be ($BE), manh $j / 3
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/cache/n1206_a3o
\$PY experts/P4/n1206/a3o/codec.py cat --tag a --phan be --shard $j --nshard 3 --h $BE > \$O/cat_be_s$j.log 2>&1 || exit 1
EOF
done
for j in 0 1; do cat > $Q/9f_a3o_03_trich_s$j.job <<EOF
# ETA: 20
# GPU: 900
# DEP: true
# 06/12 A3O: z cua CA be ($BE) cho moi tep luoi_moi.ds() (that + sua; khong doc nhan), manh $j / 2
set -uo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/cache/n1206_a3o
\$PY experts/P4/n1206/a3o/codec.py trich --tag a --shard $j --nshard 2 --h $BE > \$O/trich_s$j.log 2>&1 || exit 1
EOF
done
ls $Q | grep a3o
