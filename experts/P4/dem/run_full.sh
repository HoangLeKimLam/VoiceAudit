#!/usr/bin/env bash
# P4 buoc 1 (23/10): H1 tren DU 9 010 tep goc (da co wav) -> combo -> bootstrap -> ghep_thu chinh thuc. Log: experts/P4/dem/log/run_full.log
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
PY="$ROOT/.venv/bin/python"; LOG="$ROOT/experts/P4/dem/log"; mkdir -p "$LOG"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
arm() { local n=$1; shift; echo "[$(date '+%d/%m %H:%M:%S')] BAT DAU $n" | tee -a "$LOG/run_full.log"
        bash .tmp_v6/wf/run_serial.sh "$@" > "$LOG/$n.log" 2>&1; echo "[$(date '+%d/%m %H:%M:%S')] XONG $n (ma $?)" | tee -a "$LOG/run_full.log"; }
mv -f experts/P4/cache/verify_feats.pkl experts/P4/cache/verify_feats_5350.pkl 2>/dev/null
arm full_feats     $PY -m experts.P4.arm_verify feats --jobs 36
for s in 0 1 2; do
  arm full_verify_s$s     $PY -m experts.P4.arm_verify fit --tag fverify_s$s --seed $s
  arm full_verify_bal_s$s $PY -m experts.P4.arm_verify fit --tag fverify_bal_s$s --balanced --mix --seed $s
done
arm full_combo  $PY -m experts.P4.danh_gia_wav --combo fcombo_v_vbal --ghep fverify_s0 fverify_s1 fverify_s2 --xoa fverify_bal_s0 fverify_bal_s1 fverify_bal_s2
arm full_boot   $PY -m experts.P4.bootstrap_wav fcombo_v_vbal --n 1000
arm full_ghepthu $PY -m v6.product.ghep_thu --name p4_fcombo --col ghep=experts/P4/oof/fcombo_v_vbal.pkl:0 --col xoa=experts/P4/oof/fcombo_v_vbal.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
echo "[$(date '+%d/%m %H:%M:%S')] HET run_full" | tee -a "$LOG/run_full.log"
