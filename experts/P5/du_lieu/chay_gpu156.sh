#!/usr/bin/env bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# P5 · sinh giong may tren gpu156, CHI GPU0 (GPU1 cua nguoi khac), nice + it luong CPU.
#   bash experts/P5/du_lieu/chay_gpu156.sh <env> <may:bo> [<may:bo> ...]
#   vd: bash experts/P5/du_lieu/chay_gpu156.sh f5 f5_vi:ttsmulti_vi f5_en:ttsmulti_en
# env = $P5_LOCAL/va_gen/envs/<env>; ra data_labels/v6/<bo>/_work/cand/<may>/ (+ logs/, summary).
# Chay lai: run_engine bo qua ung vien da co (.json).
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
L=$P5_LOCAL
ENV=$1; shift
PY=$L/va_gen/envs/$ENV/bin/python
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export VA_GEN=$L/va_gen VA_CACHE=$L/va_cache VA_TMP=$L/va_tmp HF_HOME=$L/va_cache PYTHONPATH=$REPO
cd "$REPO"
for pair in "$@"; do
  eng=${pair%%:*}; st=${pair##*:}
  W=data_labels/v6/$st/_work
  mkdir -p $W/cand/$eng $W/logs
  echo "== $eng ($st) $(date '+%F %T')"
  nice -n 15 "$PY" -m v6.tts_multi.run_engine --engine "$eng" --jobs $W/jobs/$eng.jsonl --out $W/cand/$eng \
    --device cuda --allow-pagefile-growth --summary $W/logs/gen_${eng}_summary.json > $W/logs/gen_${eng}.log 2>&1
  echo "   exit $? · $(ls $W/cand/$eng/*.wav 2>/dev/null | wc -l) wav · $(date '+%T')"
  tail -1 $W/logs/gen_${eng}.log | cut -c1-400
done
