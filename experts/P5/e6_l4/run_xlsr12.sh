#!/bin/bash
export P5_LOCAL="${P5_LOCAL:-$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)}"   # thu muc chua kho (mac dinh: cha cua kho)
# 30/11: LOI SACH wav2vec2-xls-r-300m (Apache-2.0, chua hoc du lieu gia giong) lop 12: trich toan kho (GPU0) -> E6 -> so sanh / chinh thuc -> giu lai qwen3
cd "$(dirname "$(readlink -f "$0")")/../../.."
export HF_HOME=$P5_LOCAL/hf_cache OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
L=experts/P5/e6_l4/xlsr12.log; K=$P5_LOCAL/kaggle; F=data_labels/realistic_v4/xlsr300_l12
while pgrep -f "k_l4b/run_ad.py" > /dev/null; do sleep 60; done      # 30/11: luot trich dau dang chay (het quota giua chung)
.venv/bin/python - >> $L 2>&1 <<'PY'
import glob, os, numpy as np
bad = 0
for f in glob.glob(os.environ["P5_LOCAL"] + "/kaggle/out_x12/feats/*.npy"):
    try:
        z = np.load(f, mmap_mode="r"); assert z.ndim == 2 and z.shape[1] == 1024 and z.shape[0] > 0; float(z[-1, 0])
    except Exception:
        os.remove(f); bad += 1
print("tep dac trung hong (ghi do luc het quota) da xoa:", bad)
PY
echo "== trich (bu tep loi) $(date)" >> $L
ADF=$P5_LOCAL/va_gen/models/wav2vec2-xls-r-300m-st LAYER=12 STAGES=$K/e7_stage,$K/e7q_stage OUTW=$K/out_x12 \
  nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore $K/k_l4b/run_ad.py >> $L 2>&1
N=$(ls $K/out_x12/feats | wc -l); echo "dac trung: $N / 29184" >> $L
[ "$N" -lt 29184 ] && { echo "THIEU dac trung -> dung" >> $L; exit 1; }
rm -rf $F; mv $K/out_x12/feats $F 2>> $L
echo "== E6 $(date) $(ls $F | wc -l) tep" >> $L
P5_TAG=_x12 P5_E6_FR=xlsr300_l12 nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_x12.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/so_sanh.py --e6 oof_e6_q3.pkl --them "E6x12=oof_e6_x12.pkl" > experts/P5/e6_l4/so_sanh_x12.md 2>&1
cp experts/P5/e6_l4/oof_e6_x12.pkl experts/P5/e3_moi/oof_e3_e6x12.pkl
for t in e6x12; do
  nice -n 15 taskset -c 8-11 .venv/bin/python experts/P5/e3_moi/lam_muot.py _$t > /dev/null
  nice -n 15 taskset -c 8-11 .venv/bin/python -m v6.product.ghep_thu --name p5_$t --col ttsr=experts/P5/e3_moi/oof_e3m_$t.pkl:0 --head ttsf=experts/P5/e3_moi/heads_e3m_$t.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025 > experts/P5/e3_moi/ghep_$t.log 2>&1
  echo "== $t" >> $L; nice -n 15 taskset -c 8-11 .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py gt_p5_$t 2>&1 | grep -E "^(goc|doi_ghep) " >> $L
done
echo "== giu lai qwen3 $(date)" >> $L
P5_TAG=_x12_lofo_qwen3_codec12hz P5_E6_FR=xlsr300_l12 P5_E6_GIU_HO=qwen3_codec12hz nice -n 15 taskset -c 8-11 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_x12_lofo_q3.log 2>&1
nice -n 15 .venv/bin/python -W ignore experts/P5/e6_l4/lofo_cham.py --goc oof_e6_x12.pkl --items items_e6_x12.json --mau "oof_e6_x12_lofo_{ho}.pkl" qwen3_codec12hz >> $L 2>&1
echo "XONG $(date)" >> $L
