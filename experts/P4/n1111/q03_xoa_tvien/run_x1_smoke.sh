#!/usr/bin/env bash
# q03 X1 smoke (GPU): fbank + nhan bang X0 (dung cho ca 5 fold) -> hoc fold 0 10 buoc -> cong (chi bao) -> gop thu 1 nen (tag _smk)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.q03_xoa_tvien.x1; CD=experts/P4/cache/n1111_q03_xoa_tvien/x1; mkdir -p $CD
[ -f $CD/lab_x.npz ] || $PY -m $K fb
$PY -m $K hoc --fold 0 --steps 40 --tag _smk
$PY -m $K cong --tag _smk
$PY -m $K gop --tag _smk --nen vft4v
rm -f experts/P4/oof/q03x1_smk_vft4v.pkl
touch $CD/smoke.xong; echo "smoke dat"
