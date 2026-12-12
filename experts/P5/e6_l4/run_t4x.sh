#!/bin/bash
# 05/12 (ban x: FR=<dac trung> tu env) HOC LAI THEO THUOC MOI (quyet dinh 22 + nhan 01/12 + ngan sach RTF 0,06):
#   chi Gustking lop 4 (dung chung san pham) · bo moi tep nguon VSS khoi hoc · giu 50 % khung doi giong ca tep (x W_KHO 4)
#   · Kokoro luon giu lai · luu trong so. Cau hinh DAT TRUOC, khong do tren natvi.
#   run_t4.sh a            -> ban sach        (tag _t4a)
#   run_t4.sh b p5_voc_doan -> + doan vocoder  (tag _t4b)
# Moi chuoi: luot chinh -> cham thuoc moi (cham_t4.sh) -> LOFO xtts, cosyvoice -> lofo_cham --bo-nguon vss. CPU (GPU0 dang co job nguoi khac).
cd "$(dirname "$(readlink -f "$0")")/../../.."
v=$1; them=$2; cores=${CORES_OVERRIDE:-$3}; L=experts/P5/e6_l4/t4$v.log
chay() {   # chay <tag> <giu_ho>
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 P5_TAG=$1 P5_E6_LUU=1 P5_E6_GIU_HO=$2 P5_E6_FR=${FR:-xlsr_l4full_p5} P5_E6_W_KHO=4 \
    P5_E6_BO_NGUON=vss P5_E6_VC_KEEP=0.5 P5_E6_THEM_BO=$them \
    nice -n 10 taskset -c $cores .venv/bin/python -W ignore experts/P5/e6_l4/train.py > experts/P5/e6_l4/train$1.log 2>&1
}
echo "== t4$v them=$them $(date)" > $L
chay _t4$v kokoro || { echo LOI chinh >> $L; exit 1; }
cp experts/P5/e6_l4/oof_e6_t4$v.pkl experts/P5/e3_moi/oof_e3_t4$v.pkl
nice -n 15 .venv/bin/python experts/P5/e3_moi/lam_muot.py _t4$v > /dev/null
echo "## cham thuoc moi" >> $L; experts/P5/tron/cham_t4.sh t4$v >> $L 2>&1
for h in xtts cosyvoice; do chay _t4${v}_lofo_$h kokoro,$h || echo "LOI lofo $h" >> $L; done
cd experts/P5/e6_l4
nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --bo-nguon vss --goc oof_e6_t4$v.pkl --items items_e6_t4$v.json --mau "oof_e6_t4${v}_lofo_{ho}.pkl" xtts cosyvoice >> t4$v.log 2>&1
echo "XONG $(date)" >> t4$v.log
