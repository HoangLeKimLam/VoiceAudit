#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 30/11: doi loi -> AntiDeepfake MMS-300M lop 12: trich toan kho (GPU0) -> E6 -> so sanh / chinh thuc (+ ghep voi E7 luot 1)
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/ad.log; K=$P5_LOCAL/kaggle
echo "== trich $(date)" >> $L
STAGES=$K/e7_stage,$K/e7q_stage OUTW=$K/out_ad nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore $K/k_l4b/run_ad.py >> $L 2>&1
mkdir -p data_labels/realistic_v4/adf300_l12 && mv -n $K/out_ad/feats/*.npy data_labels/realistic_v4/adf300_l12/ 2>> $L
echo "== E6 AD $(date) $(ls data_labels/realistic_v4/adf300_l12 | wc -l) tep" >> $L
P5_TAG=_ad P5_E6_FR=adf300_l12 nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_ad.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_q3.pkl --them "E6ad=oof_e6_ad.pkl" > experts/P5/e6_l4/so_sanh_ad.md 2>&1
cp experts/P5/e6_l4/oof_e6_ad.pkl experts/P5/e3_moi/oof_e3_e6ad.pkl
.venv/bin/python -c "
import pickle,numpy as np
A=pickle.load(open('experts/P5/e6_l4/oof_e6_ad.pkl','rb'));B=pickle.load(open('experts/P5/e7_ft/oof_e7k.pkl','rb'));o={}
for k in A:
  x=A[k][:,0].astype(np.float32).copy()
  if k in B: y=B[k][:,0].astype(np.float32);n=min(len(x),len(y));x[:n]=(x[:n]+y[:n])/2
  o[k]=x[:,None].astype(np.float16)
pickle.dump(o,open('experts/P5/e3_moi/oof_e3_e6ad7k.pkl','wb'))"
for t in e6ad e6ad7k; do
  nice -n 15 taskset -c 8-11 .venv/bin/python experts/P5/e3_moi/lam_muot.py _$t > /dev/null
  nice -n 15 taskset -c 8-11 .venv/bin/python -m v6.product.ghep_thu --name p5_$t --col ttsr=experts/P5/e3_moi/oof_e3m_$t.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_$t.log 2>&1
  echo "== $t" >> $L; nice -n 15 taskset -c 8-11 .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py gt_p5_$t 2>&1 | grep -E "^(goc|doi_ghep) " >> $L
done
echo "XONG $(date)" >> $L
