#!/usr/bin/env bash
# P4 - chay xuyen dem cac arm (CPU, tuan tu qua run_serial.sh). Moi arm ghi mot dong experts/P4/dem/LEDGER.md; loi mot arm khong chan arm sau.
# Dung: cd <goc kho> && setsid nohup bash experts/P4/dem/run_dem.sh > experts/P4/dem/log/run_dem.out 2>&1 &
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/experts/P4/dem/log"
mkdir -p "$LOG"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 NUMBA_NUM_THREADS=16
arm() {                    # arm <ten> <lenh...>
  local name=$1; shift
  echo "[$(date '+%d/%m %H:%M:%S')] BAT DAU $name: $*" | tee -a "$LOG/run_dem.log"
  bash .tmp_v6/wf/run_serial.sh "$@" > "$LOG/$name.log" 2>&1
  echo "[$(date '+%d/%m %H:%M:%S')] XONG $name (ma $?)" | tee -a "$LOG/run_dem.log"
}
# 0. kiem tra nhanh
for m in common arm_hgb arm_surprise arm_verify arm_stack; do $PY -m experts.P4.$m selftest || exit 2; done
# 1. H3 do bat ngo (nhanh, Ridge) -> surprise.pkl + surp_mean
arm surprise      $PY -m experts.P4.arm_surprise --K 4 --c 4.0
# 2. HGB khung: tai lap kieu detect.py (ctx 0) -> doi chung; roi cac bien the
arm hgb_ctx0      $PY -m experts.P4.arm_hgb --tag hgb_ctx0 --ctx 0
arm hgb_ctx8_s0   $PY -m experts.P4.arm_hgb --tag hgb_ctx8_s0 --ctx 8
arm hgb_ctx8_hard $PY -m experts.P4.arm_hgb --tag hgb_ctx8_hard5 --ctx 8 --hardneg 5
arm hgb_ctx8_bal  $PY -m experts.P4.arm_hgb --tag hgb_ctx8_bal --ctx 8 --balanced
arm hgb_ctx16     $PY -m experts.P4.arm_hgb --tag hgb_ctx16_neg08 --ctx 16 --neg 0.08 --iters 300
# 3. H1 kiem chung vien: dac trung song song (40 nhan) roi 3 bien the
arm verify_feats  $PY -m experts.P4.arm_verify feats --jobs 36
arm verify        $PY -m experts.P4.arm_verify fit --tag verify
arm verify_mix    $PY -m experts.P4.arm_verify fit --tag verify_mix --mix
arm verify_bal    $PY -m experts.P4.arm_verify fit --tag verify_bal --balanced --mix
# 4. hat giong them + ensemble + stack
arm hgb_ctx8_s1   $PY -m experts.P4.arm_hgb --tag hgb_ctx8_s1 --ctx 8 --seed 1
arm hgb_ctx8_s2   $PY -m experts.P4.arm_hgb --tag hgb_ctx8_s2 --ctx 8 --seed 2
arm ens_hgb       $PY -m experts.P4.arm_stack ens --tag ens_hgb_ctx8 --arms hgb_ctx8_s0 hgb_ctx8_s1 hgb_ctx8_s2
arm ens_hgb_f1    $PY -m experts.P4.arm_stack ens --tag ens_hgb_fuse1 --arms hgb_ctx8_s0 hgb_ctx8_s1 hgb_ctx8_s2 fuse1
arm stack1        $PY -m experts.P4.arm_stack stack --tag stack_hgb_surp --arms hgb_ctx8_s0 surprise
arm stack2        $PY -m experts.P4.arm_stack stack --tag stack_all --arms hgb_ctx8_s0 surprise verify_mix
echo "[$(date '+%d/%m %H:%M:%S')] HET run_dem" | tee -a "$LOG/run_dem.log"
