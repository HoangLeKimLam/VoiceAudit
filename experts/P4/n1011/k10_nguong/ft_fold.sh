#!/usr/bin/env bash
# k10_nguong: FT-4v + am kho YouTube vi, MOT fold (tag k10ft4vy): hoc tiep tu ft_ft4v_f<F>.pt 2 epoch (thay ft3d, cung RIR / kieu bien dang nhu FT-4v),
# tep that vi goc (natvi + hoc_am = p4_hoc_tepdai_vi that) lap x3 -> ft3.py eval -> ft3.py chambo (bo can cho verify / T4.5 / vu oan). Dung: ft_fold.sh <fold>  (GPU = CUDA_VISIBLE_DEVICES cua hang doi)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT" || exit 1
PY=.venv/bin/python; K=experts/P4/n1011/k10_nguong; S=experts/P4/cache/n1011_k10_nguong; L=$S/ft; tag=k10ft4vy; f=$1; mkdir -p $L
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf FT_MEM_FRAC=0.45
export FT4_BANK=rir_bank_day.npz FT4_KIEU=vang:0.7,vang_on:0.3 FT3_THEM=p4_hoc_ft3 K10_AM=$S/hoc_am/manifest.json K10_AM_K=3 K10_INIT=ft4v K10_HLR=3e-4
[ -f $L/${tag}_f$f.xong ] && { echo "f$f da xong"; exit 0; }
$PY $K/ft4_am.py train --fold $f --tag $tag --thay ft3d --layers 12 --rank 16 --lr 5e-5 --epochs 2 > $L/train_f$f.log 2>&1 || { tail -20 $L/train_f$f.log; exit 1; }
export FT_MEM_FRAC=0.30
$PY experts/P4/ft3.py eval --fold $f --tag $tag > $L/eval_f$f.log 2>&1 || { tail -20 $L/eval_f$f.log; exit 1; }
$PY experts/P4/ft3.py chambo --fold $f --tag $tag --bo p4_that_ngoai_yodas2 p4_tepdai_dev_vi p4_that_ngoai_datahive p4_dieukien p4_dieukien_kenh > $L/chambo_f$f.log 2>&1 || { tail -20 $L/chambo_f$f.log; exit 1; }
touch $L/${tag}_f$f.xong; echo "f$f XONG"
