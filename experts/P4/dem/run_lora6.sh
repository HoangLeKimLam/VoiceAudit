#!/usr/bin/env bash
# P4 H2 LoRA bien the 3 'r16s' (23/10 18:30): sua thieu hoc cua r16goc (AUC khung 0,76 / 0,67, diem tai moc 0,06):
#   pos_weight 8 (khung duong ~3 %), LoRA 12 tang cuoi, lr 3e-4, 4 epoch, goc_only. 3 GPU: GPU1 fold 0,3 · GPU2 fold 1,4 · GPU7 fold 2 -> infer GPU7.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"; LOG="$ROOT/experts/P4/dem/log"; mkdir -p "$LOG"
TAG=r16saug25; EXTRA="--aug --aug-p 0.25 --goc_only --epochs 6 --batch 8 --lam_rank 0.5 --pos_weight 8 --lora_layers 12 --lr 3e-4"
export HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf TORCH_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/torch OMP_NUM_THREADS=4
st() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a "$LOG/run_lora6.log"; }
run_folds() { local gpu=$1; shift; for f in "$@"; do st "GPU$gpu fold $f BAT DAU"; $PY -m experts.P4.arm_lora train --fold $f --tag $TAG --gpu $gpu $EXTRA > "$LOG/lora_${TAG}_f$f.log" 2>&1; st "GPU$gpu fold $f XONG (ma $?)"; done; }
run_folds 1 0 3 &
run_folds 2 1 4 &
run_folds 3 2 &
wait
st "infer BAT DAU"; $PY -m experts.P4.arm_lora infer --tag $TAG --gpu 3 --lora_layers 12 > "$LOG/lora_${TAG}_infer.log" 2>&1; st "infer XONG (ma $?)"
st "HET run_lora6"
