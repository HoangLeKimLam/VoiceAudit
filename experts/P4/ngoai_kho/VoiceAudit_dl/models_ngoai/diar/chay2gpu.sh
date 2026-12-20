#!/usr/bin/env bash
# Chay lai sau khi ghim torch / torchaudio: GPU 0 = DiariZen x2 + 3D-Speaker; GPU 1 = NeMo Sortformer x2 + pyannote x2 (Long cho dung cuda1 15/11)
B=/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/diar; cd $B
export HF_HOME=$B/.hf OMP_NUM_THREADS=2
( export CUDA_VISIBLE_DEVICES=0
  vdz/bin/python chay_dz.py BUT-FIT/diarizen-wavlm-large-s80-md dz > chay_dz.log 2>&1; echo "dz rc=$?"
  vdz/bin/python chay_dz.py BUT-FIT/diarizen-wavlm-large-s80-md-v2 dz2 > chay_dz2.log 2>&1; echo "dz2 rc=$?"
  ./chay_3d.sh > chay_3d.log 2>&1; echo "3d rc=$?" ) &
( export CUDA_VISIBLE_DEVICES=1
  vnemo/bin/python chay_nemo.py nvidia/diar_streaming_sortformer_4spk-v2 sf2 > chay_sf2.log 2>&1; echo "sf2 rc=$?"
  vnemo/bin/python chay_nemo.py nvidia/diar_sortformer_4spk-v1 sf1 > chay_sf1.log 2>&1; echo "sf1 rc=$?"
  vpy/bin/python chay_py.py pyannote/speaker-diarization-community-1 pyc1 > chay_pyc1.log 2>&1; echo "pyc1 rc=$?"
  vpy/bin/python chay_py.py pyannote/speaker-diarization-3.1 py31 > chay_py31.log 2>&1; echo "py31 rc=$?" ) &
wait; echo HET
