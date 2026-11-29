#!/usr/bin/env bash
# m01 A1 SMOKE: selftest + bang ung vien 60 tep + hoc 5 fold x vai buoc (GPU) + gop + cong tren thu muc smoke rieng
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python; K=experts.P4.n1111.m01_nen_vi.a1; CD0=experts/P4/cache/n1111_m01_nen_vi
mkdir -p $CD0/smoke
$PY -m $K selftest
export M01_CD=$CD0/smoke
$PY -m $K ung --lim 60
for f in 0 1 2 3 4; do $PY -m $K hoc --fold $f --steps 6 --bs 16 --tag _smoke; done
$PY -m $K gop --nen vft4v --tag _smoke
$PY -m $K cong --tag _smoke || echo "cong smoke: bo qua (it tep)"
$PY -c "
import pickle,numpy as np
a=pickle.load(open('experts/P4/oof/vft4v.pkl','rb')); b=pickle.load(open('experts/P4/oof/m01_nen_vi_smoke_vft4v.pkl','rb'))
from experts.P4 import common as C
it=C.items_nat(); en=[i for i in a if it[i]['meta'].get('lang')=='en']; vi=[i for i in a if it[i]['meta'].get('lang')=='vi']
assert len(a)==len(b) and all(np.array_equal(a[i],b[i]) for i in en[:2000]), 'en phai giu nguyen'
assert all(np.array_equal(a[i][:,1],b[i][:,1]) for i in vi[:2000]), 'cot xoa phai giu nguyen'
d=sum(not np.array_equal(a[i][:,0],b[i][:,0]) for i in vi); print('vi doi cot ghep:',d,'/',len(vi))
"
rm -f experts/P4/oof/m01_nen_vi_smoke_vft4v.pkl
touch $CD0/smoke.xong
echo SMOKE_XANH
