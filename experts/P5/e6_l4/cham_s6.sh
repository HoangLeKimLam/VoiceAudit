#!/bin/bash
# P5 · 07/12: dua MOT luot ve hau to _s6 (OOF + p5_sua02b, vcmulti, p5_ghep_that, p5_may_dai cham bang trong so tung fold; bo nao luot DA CO thi giu nguyen)
#   cham_s6.sh <ten luot> <l4,wh | l4,l12,wh>
cd "$(dirname "$(readlink -f "$0")")"; t=$1
case "$2" in l4,wh) FR=xlsr_l4full_p5,wbase_l6_p5;; l4,l12,wh) FR=xlsr_l4full_p5,xlsr_l12pca_p5,wbase_l6_p5;; *) echo "FR?"; exit 1;; esac
thieu=$(python3 -c "
import json, sys
s = {v['set'] for v in json.load(open('items_e6_$t.json')).values()}
print(','.join(b for b in ('p5_sua02b', 'vcmulti', 'p5_ghep_that', 'p5_may_dai') if b not in s))")
if [ -z "$thieu" ]; then cp oof_e6_$t.pkl oof_e6_${t}_s6.pkl; cp items_e6_$t.json items_e6_${t}_s6.json; echo "$t: du 4 bo -> chep sang _s6"; exit 0; fi
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 P5_E6_FR=$FR nice -n 15 taskset -c ${LOI_CPU:-34-36} ../../../.venv_gpu/bin/python -W ignore cham_bo_moi.py _$t tcn $thieu _s6 2>&1 | tail -n 1 | sed "s/^/$t [$thieu]: /"
