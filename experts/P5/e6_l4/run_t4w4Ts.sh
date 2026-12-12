#!/bin/bash
# 06/12 E6w4Ts = nhu t4wTs nhung whisper-base CAT O LOP 4 (RTF re hon ~4/6; t4wTs: natvi 8a 0,936, vieneu vi tut 20). GPU0.
# Ly do: L12 (t4cTs) tang bat tren bo P5 nhung vo o doi giong AI natvi -> thu backbone thu hai khac ho (Whisper, Kawa 2023) trong ngan sach.
# Cho trich whisper xong (PID $1) roi hoc; cham thuoc moi + bo P5 (so voi Ts). GPU0.
cd "$(dirname "$(readlink -f "$0")")/../../.."; L=experts/P5/e6_l4/t4w4Ts.log; FR=xlsr_l4full_p5,wbase_l4_p5
echo "== t4w4Ts $(date)" > $L
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 P5_T_EP=8 P5_TAG=_t4w4Ts P5_E6_LUU=1 P5_E6_GIU_HO=kokoro P5_E6_FR=$FR P5_E6_W_KHO=4 \
  P5_E6_BO_NGUON=vss P5_E6_VC_KEEP=0.5 P5_E6_THEM_BO=p5_voc_doan,p5_sua02 \
  nice -n 10 taskset -c 28-31 .venv_gpu/bin/python -W ignore experts/P5/e6_l4/train_tcn.py > experts/P5/e6_l4/train_t4w4Ts.log 2>&1 || { echo LOI chinh >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_t4w4Ts.pkl experts/P5/e3_moi/oof_e3_t4w4Ts.pkl
nice -n 15 .venv/bin/python experts/P5/e3_moi/lam_muot.py _t4w4Ts > /dev/null
echo "## cham thuoc moi" >> $L; experts/P5/tron/cham_t4.sh t4w4Ts >> $L 2>&1
grep -E "doi_giong_ai|may_ca_file|giong_cuc_bo_ky" .tmp_v6/results/ghep_thu_p5_t4w4Ts_t4.md >> $L
cd experts/P5/e6_l4
P5_E6_FR=$FR nice -n 10 ../../../.venv/bin/python -W ignore cham_bo_moi.py _t4w4Ts tcn p5_sua02b _s3 >> t4w4Ts.log 2>&1
P5_E6_FR=xlsr_l4full_p5 nice -n 10 ../../../.venv/bin/python -W ignore so_sanh.py --thuoc-moi --e6 oof_e6_t4bTs_s3.pkl --them "E6cTs=oof_e6_t4cTs_s3.pkl,E6wTs=oof_e6_t4wTs_s3.pkl,E6w4Ts=oof_e6_t4w4Ts_s3.pkl" > so_sanh_w4Ts.md 2>&1
echo "XONG $(date)" >> t4w4Ts.log
