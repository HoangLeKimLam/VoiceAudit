#!/bin/bash
# 07/12 16:45: DIEU CHUAN - lich hoc NGAN (4 epoch thay vi 8). Ly do: loss hoc cuoi luot ~0,007 (thuoc long tap hoc) trong khi nguong FA 0,25 % do
# ~3 tep that diem cao nhat dat (0,45-0,5) va diem dinh cua cong cu la trai 0,2-0,8. Cap doi chung: t4cwTsCk2p (cung du lieu, 8 epoch).
# Cho t4cwTsCXVGk2 hoc xong (tra RAM ~40 GB) roi moi phong (toi da 4 luot cung luc tren GPU0).
cd "$(dirname "$(readlink -f "$0")")/../../.."; E=experts/P5/e6_l4
until grep -qE '^xong ' $E/train_t4cwTsCXVGk2.log 2>/dev/null || grep -qE '^LOI hoc' $E/t4cwTsCXVGk2.log 2>/dev/null; do sleep 30; done
LOI_CPU=0-39 SO_LUONG=2 setsid nohup $E/chay_gpu.sh t4cwTsCk2pE4 xlsr_l4full_p5,xlsr_l12pca_p5,wbase_l6_p5 p5_voc_doan,p5_sua02,p5_codec_doan p5_sua02b,vcmulti P5_E6_VC_KEEP=2.0 P5_E6_IM_TRONG=1 P5_T_EP=4 > /dev/null 2>&1 &
echo "$(date +%H:%M) da phong t4cwTsCk2pE4" > $E/hang_doi_0712c.log
