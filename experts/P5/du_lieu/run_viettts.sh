#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 26/11 P5: sinh bo p5tts2_vi bang VietTTS (GPU1) -> QA -> ghep -> kiem_bo / lockbox -> trich lop 4 (GPU1)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export VA_GEN=$P5_LOCAL/va_gen HF_HOME=$P5_LOCAL/hf_cache
L=experts/P5/du_lieu/viettts.log; W=data_labels/v6/p5tts2_vi/_work
echo "== gen $(date)" >> $L
CUDA_VISIBLE_DEVICES=1 nice -n 15 .venv_viettts/bin/python -m v6.tts_multi.run_engine --engine viettts \
  --jobs $W/jobs/viettts.jsonl --out $W/cand/viettts --device cuda --allow-stale-smoke >> $L 2>&1
echo "== qa $(date)" >> $L
OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python -m v6.tts_multi.qa --set p5tts2_vi >> $L 2>&1
echo "== splice $(date)" >> $L
OMP_NUM_THREADS=4 nice -n 15 taskset -c 0-3 .venv/bin/python -m v6.tts_multi.splice --set p5tts2_vi >> $L 2>&1
echo "== kiem $(date)" >> $L
.venv/bin/python -m v6.data.kiem_bo data_labels/v6/p5tts2_vi/manifest.json --moi >> $L 2>&1
.venv/bin/python -m v6.data.lockbox check data_labels/v6/p5tts2_vi/manifest.json >> $L 2>&1
echo "== trich lop 4 $(date)" >> $L
MANS=$PWD/data_labels/v6/p5tts2_vi/manifest.json OUTW=$P5_LOCAL/kaggle/out_l4d CUDA_VISIBLE_DEVICES=1 \
  nice -n 15 taskset -c 8-9 .venv_gpu/bin/python -W ignore $P5_LOCAL/kaggle/k_l4b/run_gpu.py >> $L 2>&1
mv -n $P5_LOCAL/kaggle/out_l4d/feats/*.npy data_labels/realistic_v4/xlsr_l4full_p5/ 2>> $L
echo "XONG $(date)" >> $L
