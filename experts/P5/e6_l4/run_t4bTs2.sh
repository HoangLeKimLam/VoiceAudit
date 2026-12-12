#!/bin/bash
# 05/12 E6T = dau ra TCN tren CUNG du lieu / dac trung voi t4b (lop 4, bo VSS, VC_KEEP 0,5, + p5_voc_doan, Kokoro giu lai). GPU0.
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/t4bTs2.log
chay() {   # chay <tag> <giu_ho>
  CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 P5_T_EP=8 P5_TAG=$1 P5_E6_LUU=1 P5_E6_GIU_HO=$2 P5_E6_FR=xlsr_l4full_p5 P5_E6_W_KHO=4 \
    P5_E6_BO_NGUON=vss P5_E6_VC_KEEP=0.5 P5_E6_THEM_BO=p5_voc_doan,p5_sua02,p5_sua02b \
    nice -n 10 taskset -c 36-39 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train_tcn.py > experts/P5/e6_l4/train$1.log 2>&1
}
echo "== t4bTs2 $(date)" > $L
chay _t4bTs2 kokoro || { echo LOI chinh >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_t4bTs2.pkl experts/P5/e3_moi/oof_e3_t4bTs2.pkl
nice -n 15 .venv/bin/python experts/P5/e3_moi/lam_muot.py _t4bTs2 > /dev/null
echo "## cham thuoc moi" >> $L; experts/P5/tron/cham_t4.sh t4bTs2 >> $L 2>&1
grep -E "doi_giong_ai|may_ca_file|giong_cuc_bo_ky" .tmp_v6/results/ghep_thu_p5_t4bTs2_t4.md >> $L
echo "XONG $(date)" >> experts/P5/e6_l4/t4bTs2.log
