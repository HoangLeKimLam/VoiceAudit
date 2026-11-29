#!/usr/bin/env bash
# P4 dot 2 (22/10 sang): hat giong them cho kiem chung vien H1 + arm ghep cot, cham tren tap co wav -> experts/P4/dem/LEDGER_WAV.md
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"
LOG="$ROOT/experts/P4/dem/log"
mkdir -p "$LOG"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
arm() { local name=$1; shift; echo "[$(date '+%d/%m %H:%M:%S')] BAT DAU $name" | tee -a "$LOG/run_sang.log"
        bash .tmp_v6/wf/run_serial.sh "$@" > "$LOG/$name.log" 2>&1; echo "[$(date '+%d/%m %H:%M:%S')] XONG $name (ma $?)" | tee -a "$LOG/run_sang.log"; }
$PY -m experts.P4.danh_gia_wav selftest || exit 2
for s in 1 2; do
  arm verify_s$s      $PY -m experts.P4.arm_verify fit --tag verify_s$s --seed $s
  arm verify_mix_s$s  $PY -m experts.P4.arm_verify fit --tag verify_mix_s$s --mix --seed $s
  arm verify_bal_s$s  $PY -m experts.P4.arm_verify fit --tag verify_bal_s$s --balanced --mix --seed $s
done
arm cham_wav   $PY -m experts.P4.danh_gia_wav fuse1 verify verify_s1 verify_s2 verify_mix verify_mix_s1 verify_mix_s2 verify_bal verify_bal_s1 verify_bal_s2
arm combo1     $PY -m experts.P4.danh_gia_wav --combo combo_v_vbal --ghep verify verify_s1 verify_s2 --xoa verify_bal verify_bal_s1 verify_bal_s2
arm combo2     $PY -m experts.P4.danh_gia_wav --combo combo_vmix_vbal --ghep verify_mix verify_mix_s1 verify_mix_s2 --xoa verify_bal verify_bal_s1 verify_bal_s2
echo "[$(date '+%d/%m %H:%M:%S')] HET run_sang" | tee -a "$LOG/run_sang.log"
