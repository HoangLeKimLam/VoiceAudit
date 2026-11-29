#!/usr/bin/env bash
# P4 H2 LoRA bien the 2 (23/10): hoc tren MOI cfg co wav (goc + 4 kenh ung dung) -> ben voi nen / truyen tai. GPU 7 (fold 0,2,4) + GPU 2 (fold 1,3).
# Quy dinh 23/10: tong <= 3 GPU cung luc (GPU 1 dang chay r16goc fold 4 + infer tren GPU 2).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"; LOG="$ROOT/experts/P4/dem/log"; mkdir -p "$LOG"
TAG=r16all; EXTRA="--epochs 2 --batch 8 --lam_rank 0.5"
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf TORCH_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/torch OMP_NUM_THREADS=6
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a "$LOG/run_lora2.log"; }
run_folds() { local gpu=$1; shift; for f in "$@"; do st "GPU$gpu fold $f BAT DAU"; $PY -m experts.P4.arm_lora train --fold $f --tag $TAG --gpu $gpu $EXTRA > "$LOG/lora_${TAG}_f$f.log" 2>&1; st "GPU$gpu fold $f XONG (ma $?)"; done; }
run_folds 7 0 2 4 &
run_folds 2 1 3 &
wait
st "infer BAT DAU"; $PY -m experts.P4.arm_lora infer --tag $TAG --gpu 7 > "$LOG/lora_${TAG}_infer.log" 2>&1; st "infer XONG (ma $?)"
st "HET run_lora2"
