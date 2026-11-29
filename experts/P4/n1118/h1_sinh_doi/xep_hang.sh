#!/usr/bin/env bash
# LUU Y 18/11 21:55 (luat Long): chuoi da sua tay — seed 1/2 o hang/hoan/, 9w1_40_xn thay bang 9w1_40_nhan (BAO §4). KHONG chay lai script nay.
# H1: sinh chuoi job 9w1_* vao hang doi (chay MOT lan tu goc kho, sau khi smoke qua). ETA_HOC / GPU_HOC lay tu smoke (9w1_01).
#   bash experts/P4/n1118/h1_sinh_doi/xep_hang.sh <ETA_HOC phut> <GPU_HOC MiB>
set -euo pipefail
EH=$1; GH=$2
Q=experts/P4/dem/hang; X=$Q/xong; CK=experts/P4/cache/n1118_h1
HDR='set -uo pipefail
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=".venv/bin/python -X utf8 -B -W ignore"; H=experts/P4/n1118/h1_sinh_doi/h1.py'
BO="p4_tepdai_dev_vi p4_tepdai_dev_en p4_vangtruoc p4_that_ngoai_icsi p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_vlsp2 p4_that_ngoai_fosd p4_that_ngoai_fosd2 p4_that_ngoai_yodas2 p4_that_ngoai_cvvi p4_that_ngoai_datahive p4_suatay_claude p4_suatay_mophong p4_dieukien_kenh p4_catlang_B p4_xoakhop_mophong p4_tachkenh"
SMOKE="test -f $X/9w1_01_smoke.job && test -f $X/9w1_02_smoke_cpu.job"
CONG="test -f $CK/QUA || test -f $CK/TRUOT"
BO_="test -f $CK/TRUOT && { echo 'bo: sang loc TRUOT'; exit 0; }"

hoc() {  # ten hang seed fold dep
  local d=$Q/cho; [ $(( $4 % 2 )) = 1 ] && d=$Q/cho1
  { echo "# ETA: $EH"; echo "# GPU: $GH"; echo "# DEP: $5"
    echo "# H1 sinh doi: hoc LoRA w2v-BERT cot xoa (cong thuc FTBE + am sinh doi + margin cap) fold $4, FT_SEED $3, tag $2"
    echo "$HDR"; [ "$3" != 0 ] && echo "$BO_"
    echo "FT_SEED=$3 \$PY \$H hoc --fold $4 --tag $2"; } > $d/$1.job
}
# ---- sang loc: seed 0
for f in 0 1 2 3 4; do hoc 9w1_1${f}_hoc_f$f _h1 0 $f "$SMOKE"; done
cat > $Q/cho/9w1_15_day.job <<EOF
# ETA: 40
# GPU: 2000
# DEP: for f in 0 1 2 3 4; do test -f $X/9w1_1\${f}_hoc_f\$f.job || exit 1; done
# H1: cham DAY natvi / naten (tep that + tep co moc xoa) bang LoRA _h1 -> cache/n1118_h1/day_ft_h1.pkl (cho bao: bat o tau + cap tren diem day)
$HDR
\$PY \$H day --tag _h1
EOF
cat > $Q/cho/9w1_16_sang.job <<EOF
# ETA: 120
# GPU: 0
# DEP: test -f $X/9w1_15_day.job
# H1 sang loc (CPU): bao AUC -> h6 cong thuc FTBE voi LoRA _h1 (3 nen) -> ghep_thu 3 nen (cot 0 fbgme3) -> thuoc cuoi so FBGME3_FTBE3 -> CONG sang -> $CK/QUA|TRUOT
#   -> experts/P4/dem/N1118_H1_AUC.md, experts/P4/dem/N1118_H1_SANG.md
$HDR
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof
\$PY \$H bao --tag _h1 > experts/P4/dem/N1118_H1_AUC.md || exit 1
FT_CD=$CK FT_TAG=_h1 \$PY experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6h1be || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  \$RS \$PY -m v6.product.ghep_thu --name p4_h1be_\${s}_ns005 --col ghep=\$O/fbgme3_\$s.pkl:0 --col xoa=\$O/h6h1be_\$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
\$RS \$PY experts/P4/n1112/thuoc_cuoi/tc.py --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 H1BE=gt_p4_h1be_{s}_ns005 --thuoc cuoi --md experts/P4/dem/N1118_H1_SANG.md || exit 1
\$PY experts/P4/n1118/h1_sinh_doi/cong.py sang --ref gt_p4_ge_fbgme3f3_{s}_ns005 --moi gt_p4_h1be_{s}_ns005 --md experts/P4/dem/N1118_H1_SANG.md
EOF
# ---- xac nhan: seed 1, 2 (chi chay khi QUA; TRUOT -> moi job thoat 0 ngay)
for s in 1 2; do for f in 0 1 2 3 4; do hoc 9w1_2${s}${f}_hoc_s${s}_f$f _h1s$s $s $f "$CONG"; done; done
cat > $Q/cho1/9w1_30_day_bo.job <<EOF
# ETA: 150
# GPU: 2000
# DEP: $CONG
# H1: cham day bo thuc te bang LoRA _h1 seed 0 (thuc_te/ft.py, FT_CD/FT_TAG) + hang so z (ft.py hs) -> cache/n1116_thuc_te/ft/day_ft_h1_<bo>.pkl, hs_ft_h1.json
$HDR
$BO_
export FT_CD=\$PWD/$CK FT_TAG=_h1
\$PY experts/P4/n1116/thuc_te/ft.py day --bo $BO p4_dieukien_kenh__goc p4_dd_tepdai_vi || exit 1
CUDA_VISIBLE_DEVICES= \$PY experts/P4/n1116/thuc_te/ft.py hs
EOF
cat > $Q/cho/9w1_40_xn.job <<EOF
# ETA: 240
# GPU: 0
# DEP: $CONG && for s in 1 2; do for f in 0 1 2 3 4; do test -f $X/9w1_2\${s}\${f}_hoc_s\${s}_f\$f.job || exit 1; done; done && test -f $X/9w1_30_day_bo.job
# H1 xac nhan (CPU): bao s1/s2 -> h6 3 seed LoRA ghep cap nen (s0 vft4v, s1 vft4vs1, s2 vft4vs2) -> ghep_thu -> thuoc cuoi -> bao_kv FBG_FTBE vs FBG_H1 -> dinh -> CONG xac nhan
#   -> experts/P4/dem/N1118_H1_TC.md, experts/P4/dem/N1118_H1_THUC_TE.md, $CK/XN_QUA|XN_TRUOT
$HDR
test -f $CK/TRUOT && { cp experts/P4/dem/N1118_H1_SANG.md experts/P4/dem/N1118_H1_TC.md; echo 'bo: sang loc TRUOT -> bang cuoi = bang sang loc'; exit 0; }
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RS="bash .tmp_v6/wf/run_serial.sh"; O=experts/P4/oof; G=experts/P4/n1118/h1_sinh_doi/cong.py; KV=experts/P4/n1116/nen_cuc_bo/bao_kv.py
for t in _h1s1 _h1s2; do \$PY \$H bao --tag \$t > experts/P4/dem/N1118_H1_AUC\$t.md || exit 1; done
FT_CD=$CK FT_TAG=_h1 \$PY experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6h1be3 --seeds vft4v || exit 1
FT_CD=$CK FT_TAG=_h1s1 \$PY experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6h1be3 --seeds vft4vs1 || exit 1
FT_CD=$CK FT_TAG=_h1s2 \$PY experts/P4/n1116/vong_1118/h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6h1be3 --seeds vft4vs2 || exit 1
for s in vft4v vft4vs1 vft4vs2; do
  \$RS \$PY -m v6.product.ghep_thu --name p4_h1be3_\${s}_ns005 --col ghep=\$O/fbgme3_\$s.pkl:0 --col xoa=\$O/h6h1be3_\$s.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 || exit 1
done
\$RS \$PY experts/P4/n1112/thuoc_cuoi/tc.py --arms FBGME3_FTBE3=gt_p4_ge_fbgme3f3_{s}_ns005 H1BE=gt_p4_h1be_{s}_ns005 H1BE3=gt_p4_h1be3_{s}_ns005 --thuoc cuoi --md experts/P4/dem/N1118_H1_TC.md || exit 1
\$PY \$KV --ban FBG_FTBE --bo $BO p4_dd_tepdai_vi --md $CK/kv_ref.md || exit 1
FT_CD=\$PWD/$CK FT_TAG=_h1 FT_NAT=h6h1be_vft4v \$PY \$KV --ban FBG_H1 --bo $BO p4_dd_tepdai_vi --md $CK/kv_h1.md || exit 1
\$PY \$G dinh --ban FTBE --ra $CK/dinh_ref.json || exit 1
FT_CD=\$PWD/$CK FT_TAG=_h1 FT_NAT=h6h1be_vft4v \$PY \$G dinh --ban H1 --ra $CK/dinh_h1.json || exit 1
\$PY \$G xn --ref gt_p4_ge_fbgme3f3_{s}_ns005 --moi gt_p4_h1be3_{s}_ns005 --md experts/P4/dem/N1118_H1_TC.md --tt_ref $CK/kv_ref.md --tt_moi $CK/kv_h1.md \\
  --dinh_ref $CK/dinh_ref.json --dinh_moi $CK/dinh_h1.json --md_tt experts/P4/dem/N1118_H1_THUC_TE.md
EOF
ls $Q/cho $Q/cho1 | grep 9w1
