#!/bin/bash
# 07/12 chieu: xep hang 2 luot hoc co bo am ban SONG SINH p5_ghep_that (ghep giong that cung vi tri / cach noi voi doan may), chay sau khi
# t4cwTsCk2 va t4wTsCq xong (toi da 2 luot hoc / GPU - 4 luot cung GPU cham gap 8 lan).
#  - t4wTsG     = t4wTs + p5_ghep_that: tac dung RIENG cua am ban song sinh (so voi t4wTs / k4wTs da co): dong may sai o cho sua co giam khong
#  - t4cwTsCXVG = du moi du lieu (L12, codec, TTS truot cong, vcmulti 220) + p5_ghep_that
cd "$(dirname "$(readlink -f "$0")")/../../.."; E=experts/P5/e6_l4
until [ "$(cat $E/t4cwTsCk2.log $E/t4wTsCq.log 2>/dev/null | grep -cE '^XONG |^LOI hoc')" -ge 2 ]; do sleep 60; done
n=$(.venv/bin/python -c "
import json, os
M = json.load(open('data_labels/v6/p5_ghep_that/manifest.json')); D = 'data_labels/realistic_v4'
print(sum(all(os.path.exists(os.path.join(D, d, e['id'] + '.npy')) for d in ('xlsr_l4full_p5', 'xlsr_l12pca_p5', 'wbase_l6_p5')) for e in M))")
echo "$(date +%H:%M) bat dau hang doi · p5_ghep_that du dac trung: $n muc" > $E/hang_doi_0712.log
[ "$n" -lt 500 ] && { echo "THIEU dac trung p5_ghep_that -> dung" >> $E/hang_doi_0712.log; exit 1; }
LOI_CPU=0-39 SO_LUONG=2 setsid nohup $E/chay_gpu.sh t4wTsG xlsr_l4full_p5,wbase_l6_p5 p5_voc_doan,p5_sua02,p5_ghep_that p5_sua02b,p5_codec_doan,vcmulti > /dev/null 2>&1 &
LOI_CPU=0-39 SO_LUONG=2 setsid nohup $E/chay_gpu.sh t4cwTsCXVG xlsr_l4full_p5,xlsr_l12pca_p5,wbase_l6_p5 p5_voc_doan,p5_sua02,p5_codec_doan,p5_tts_truot,vcmulti,p5_ghep_that p5_sua02b > /dev/null 2>&1 &
echo "$(date +%H:%M) da phong t4wTsG, t4cwTsCXVG" >> $E/hang_doi_0712.log
