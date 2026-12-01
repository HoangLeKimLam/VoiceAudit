#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 30/11 P5: ung vien Qwen3-TTS (Kaggle) -> QA -> ghep -> kiem_bo / lockbox -> trich lop 4 (CPU; GPU may chu phai hoi)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export VA_GEN=$P5_LOCAL/va_gen HF_HOME=$P5_LOCAL/hf_cache OMP_NUM_THREADS=6
L=experts/P5/du_lieu/qwen3.log
for s in p5tts3_vi p5tts3_en; do
  echo "== qa $s $(date)" >> $L; nice -n 15 taskset -c 0-5 .venv/bin/python -m v6.tts_multi.qa --set $s >> $L 2>&1
  echo "== splice $s $(date)" >> $L; nice -n 15 taskset -c 0-5 .venv/bin/python -m v6.tts_multi.splice --set $s >> $L 2>&1
  .venv/bin/python -m v6.data.kiem_bo data_labels/v6/$s/manifest.json --moi >> $L 2>&1
  .venv/bin/python -m v6.data.lockbox check data_labels/v6/$s/manifest.json >> $L 2>&1
done
echo "== trich lop 4 (CPU) $(date)" >> $L
sed 's/\.cuda()//g; s/input_values\.cuda()/input_values/' $P5_LOCAL/kaggle/k_l4b/run_gpu.py > ${TMPDIR:-/tmp}/run_cpu.py
MANS=$PWD/data_labels/v6/p5tts3_vi/manifest.json,$PWD/data_labels/v6/p5tts3_en/manifest.json OUTW=$P5_LOCAL/kaggle/out_l4q CUDA_VISIBLE_DEVICES= \
  nice -n 15 taskset -c 0-11 env OMP_NUM_THREADS=12 .venv_gpu/bin/python -W ignore ${TMPDIR:-/tmp}/run_cpu.py >> $L 2>&1
mv -n $P5_LOCAL/kaggle/out_l4q/feats/*.npy data_labels/realistic_v4/xlsr_l4full_p5/ 2>> $L
echo "XONG $(date)" >> $L
