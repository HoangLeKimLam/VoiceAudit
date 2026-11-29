#!/usr/bin/env bash
# q10 M2 SMOKE (CPU): selftest; hoc 5 fold x 3 buoc tren bang smoke cua A1 / A2 (174 ung vien); gop smoke (chi vi cot 0 doi);
# nhan bien day du (kiem khop cua so cache); gop / zwx khong dau moi phai TAI LAP DUNG oof cu; bao --smoke --limit; rtf
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
PY=".venv/bin/python -W ignore -X utf8 -B"; K=experts.P4.n1111.q10_m2.m2; CD0=experts/P4/cache/n1111_m01_nen_vi; M2=experts/P4/cache/n1111_q10_m2; O=experts/P4/oof
$PY -m $K selftest
( export M01_CD=$CD0/smoke M01Z_CD=$CD0/a2z/smoke M2_CD=$M2/smoke; mkdir -p $M2_CD
  for tv in wh zf; do for f in 0 1 2 3 4; do [ -f $M2_CD/$tv/pred_f$f.npy ] || $PY -m $K hoc --tv $tv --fold $f --steps 3; done; done
  $PY -m $K cong --tv wh zf || echo "cong smoke: bo qua (it ung vien)"
  $PY -m $K gop --moi wh zf --ten _m2smoke --nen vft4v )
$PY -c "
import pickle,numpy as np
a=pickle.load(open('$O/vft4v.pkl','rb')); b=pickle.load(open('$O/m01_a2z_zipwh_m2smoke_vft4v.pkl','rb'))
d=[i for i in a if not np.array_equal(a[i],b[i])]; print('smoke gop: tep doi',len(d)); assert len(a)==len(b) and 0<len(d)<=60
assert all(np.array_equal(a[i][:,1],b[i][:,1]) for i in d)
"
rm -f $O/m01_a2z_zipwh_m2smoke_vft4v.pkl
$PY -c "from experts.P4.n1111.q10_m2 import m2; t=m2.ung(); m2.nhan_bien('wh', t); m2.nhan_bien('zf', t)"
$PY -m $K gop --ten _m2kiem --nen vft4vs2
$PY -m $K zwx --ten _m2kiem --ra q10m2kiem_zwx --nen vft4vs2
$PY -c "
import pickle,numpy as np
for x,y in (('m01_a2z_zipwh_m2kiem_vft4vs2','m01_a2z_zipwh_vft4vs2'),('q10m2kiem_zwx_vft4vs2','q02_zwx_vft4vs2')):
    a=pickle.load(open(f'$O/{x}.pkl','rb')); b=pickle.load(open(f'$O/{y}.pkl','rb'))
    d=sum(not np.array_equal(a[i],b[i]) for i in b); print('tai lap',x,'vs',y,': khac',d,'/',len(b)); assert d==0 and len(a)==len(b)
"
rm -f $O/m01_a2z_zipwh_m2kiem_vft4vs2.pkl $O/q10m2kiem_zwx_vft4vs2.pkl
$PY -m $K bao --smoke --limit 20 --seeds vft4v --out $M2/smoke/bao.md
$PY -m $K rtf
touch $M2/smoke.xong
echo SMOKE_XANH
