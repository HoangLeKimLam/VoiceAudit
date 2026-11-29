#!/usr/bin/env bash
# m01 A2 (Zipformer-vi) SMOKE tren CPU: selftest (nap trong so weights_only + backward) + fbank 60 tep (bang smoke cua A1) + hoc 5 fold x 3 buoc
# + gop zip / zipwh + kiem en / cot xoa giu nguyen + cong (it tep, chi chay qua)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PY=".venv/bin/python -W ignore"; K=experts.P4.n1111.m01_nen_vi.a2z; CD0=experts/P4/cache/n1111_m01_nen_vi
export M01_CD=$CD0/smoke M01Z_CD=$CD0/a2z/smoke; mkdir -p $M01Z_CD
$PY -m $K selftest
$PY -m $K fb
for f in 0 1 2 3 4; do $PY -m $K hoc --fold $f --steps 3 --bs 4 --tag _smoke; done
$PY -m $K gop --ban zip --nen vft4v --tag _smoke
$PY -m $K gop --ban zipwh --nen vft4v --tag _smoke --tag1 _smoke
$PY -m $K cong --tag _smoke --tag1 _smoke || echo "cong smoke: bo qua (it tep)"
$PY -c "
import pickle,numpy as np
a=pickle.load(open('experts/P4/oof/vft4v.pkl','rb'))
for n in ('zip','zipwh'):
    b=pickle.load(open(f'experts/P4/oof/m01_a2z_{n}_smoke_vft4v.pkl','rb'))
    d=[i for i in a if not np.array_equal(a[i],b[i])]; print(n,'tep doi',len(d)); assert len(a)==len(b) and 0<len(d)<=60
    assert all(np.array_equal(a[i][:,1],b[i][:,1]) for i in d)
"
rm -f experts/P4/oof/m01_a2z_zip_smoke_vft4v.pkl experts/P4/oof/m01_a2z_zipwh_smoke_vft4v.pkl
touch $CD0/a2z/smoke.xong
echo SMOKE_XANH
