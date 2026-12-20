#!/usr/bin/env bash
B=/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/diar; cd $B
export HF_HOME=$B/.hf OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
( export CUDA_VISIBLE_DEVICES=0
  vdz/bin/python chay_dz.py BUT-FIT/diarizen-wavlm-large-s80-md dz > chay_dz.log 2>&1; echo "dz rc=$?"
  vdz/bin/python chay_dz.py BUT-FIT/diarizen-wavlm-large-s80-md-v2 dz2 > chay_dz2.log 2>&1; echo "dz2 rc=$?" ) &
( export CUDA_VISIBLE_DEVICES=1
  vpy/bin/python chay_py.py pyannote/speaker-diarization-community-1 pyc1 > chay_pyc1.log 2>&1; echo "pyc1 rc=$?"
  vpy/bin/python chay_py.py pyannote/speaker-diarization-3.1 py31 > chay_py31.log 2>&1; echo "py31 rc=$?"
  ./chay_3d.sh > chay_3d.log 2>&1; echo "3d rc=$?" ) &
wait; echo HET
