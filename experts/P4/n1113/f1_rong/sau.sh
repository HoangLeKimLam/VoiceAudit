#!/usr/bin/env bash
# F1 (CONTEXT #252): sau khi co pred<TAG>_f0..4 cua thanh vien moi -> zipwh -> chong day du (thay dong vi cua q02_wx) -> ghep_thu 3 seed nen.
# Dung: sau.sh <TAG> <loai: wh|zip>
#   wh : whisper moi o CD A1 (pred<TAG>_f*); Zipformer = seed 0 goc (chep pred_f* -> pred<TAG>_f* trong CD a2z)
#   zip: Zipformer moi o CD rieng (chep sang CD a2z goc thanh pred<TAG>_f*); whisper = seed 0 goc (chep pred_f* -> pred<TAG>_f* trong CD A1)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PY=".venv/bin/python -X utf8 -B -W ignore"; RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
A=experts/P4/cache/n1111_m01_nen_vi; Z=$A/a2z; TAG=$1; LOAI=$2
for f in 0 1 2 3 4; do
  if [ "$LOAI" = wh ]; then cp -n $Z/pred_f$f.npy $Z/pred${TAG}_f$f.npy; else cp -n $A/pred_f$f.npy $A/pred${TAG}_f$f.npy; fi
  test -f $A/pred${TAG}_f$f.npy && test -f $Z/pred${TAG}_f$f.npy || { echo "thieu pred $TAG f$f"; exit 1; }
done
$PY -m experts.P4.n1111.m01_nen_vi.a2z gop --ban zipwh --tag $TAG --tag1 $TAG || exit 1
$PY -m experts.P4.n1111.bag.bag chong --out $TAG || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_q02_zwxx0${TAG}_${s}_ns005 --col ghep=$O/q02_zwx${TAG}_$s.pkl:0 --col xoa=$O/q03x0_$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
echo HET
