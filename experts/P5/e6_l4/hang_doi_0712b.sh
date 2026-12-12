#!/bin/bash
# 07/12 16:20: sau khi t4wTsG xong (GPU0 con 1 luot) -> phong luot DU MOI DU LIEU + doan may dai (p5_may_dai) + ngat nghi ben trong la duong (IM_TRONG) + VC_KEEP 2
cd "$(dirname "$(readlink -f "$0")")/../../.."; E=experts/P5/e6_l4
until grep -qE '^XONG |^LOI hoc' $E/t4wTsG.log 2>/dev/null; do sleep 30; done
LOI_CPU=0-39 SO_LUONG=2 setsid nohup $E/chay_gpu.sh t4cwTsCXVGMk2p xlsr_l4full_p5,xlsr_l12pca_p5,wbase_l6_p5 p5_voc_doan,p5_sua02,p5_codec_doan,p5_tts_truot,vcmulti,p5_ghep_that,p5_may_dai p5_sua02b P5_E6_VC_KEEP=2.0 P5_E6_IM_TRONG=1 > /dev/null 2>&1 &
echo "$(date +%H:%M) da phong t4cwTsCXVGMk2p" > $E/hang_doi_0712b.log
