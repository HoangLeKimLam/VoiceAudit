#!/usr/bin/env bash
# P4 10/11 21:45: S6 soup 2 seed — 5 fold noi tiep tren mot GPU roi cham. 1 process tai moi thoi diem. Dung: run_ssoup_all.sh <gpu>
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for f in 0 1 2 3 4; do bash experts/P4/dem/run_ssoup_fold.sh $f $1 || exit 1; done
bash experts/P4/dem/run_ssoup_cham.sh
