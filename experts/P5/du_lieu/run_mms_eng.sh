#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 07/12 P5: bo p5tts4_en = ho VITS tieng Anh (mms_eng, giong co dinh) -> sinh (CPU) -> QA -> ghep -> kiem_bo / lockbox.
# Ke hoach: .venv/bin/python -m v6.tts_multi.plan --set p5tts4_en --engines mms_eng --per-cell 90   (270 muc, 306 viec)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export VA_GEN=$P5_LOCAL/va_gen HF_HOME=$P5_LOCAL/hf_cache OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
S=p5tts4_en; L=experts/P5/du_lieu/mms_eng.log; W=data_labels/v6/$S/_work; C="nice -n 15 taskset -c ${LOI_CPU:-26-29}"
echo "== gen $(date)" >> $L
$C .venv/bin/python -W ignore -m v6.tts_multi.run_engine --engine mms_eng --jobs $W/jobs/mms_eng.jsonl --out $W/cand/mms_eng --device cpu --allow-stale-smoke >> $L 2>&1 || { echo "LOI gen" >> $L; exit 1; }
echo "== qa $(date)" >> $L
$C .venv/bin/python -W ignore -m v6.tts_multi.qa --set $S >> $L 2>&1 || { echo "LOI qa" >> $L; exit 1; }
echo "== splice $(date)" >> $L
$C .venv/bin/python -W ignore -m v6.tts_multi.splice --set $S >> $L 2>&1 || { echo "LOI splice" >> $L; exit 1; }
echo "== kiem $(date)" >> $L
.venv/bin/python -m v6.data.kiem_bo data_labels/v6/$S/manifest.json --moi >> $L 2>&1
.venv/bin/python -m v6.data.lockbox check data_labels/v6/$S/manifest.json >> $L 2>&1
echo "XONG $(date)" >> $L
