#!/bin/bash
# DM3L 24/11 (lanes/P4/moi_1116/BAO_LS.md): cot dm3 x LOAI -> ghep_thu 3 nen -> thuoc cuoi
set -uo pipefail
cd /data/work/longvnm/local/VoiceAudit_longvnm
export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
RS="bash .tmp_v6/wf/run_serial.sh"; PY=".venv/bin/python -X utf8 -B -W ignore"; O=experts/P4/oof; MD=experts/P4/dem/N1124_DM3L_TC.md
$PY - <<'PYEOF' || exit 1
import os, pickle, sys, numpy as np
sys.path.insert(0, "experts/P4/n1122/loai"); import ap
Ld = pickle.load(open(os.path.join(ap.FT8, "day_ft_loai_tatca.pkl"), "rb")); U = pickle.load(open(os.path.join(ap.O, "dm3.pkl"), "rb")); out = {}; ha = 0
for i, P in U.items():
    P = np.asarray(P, np.float32).copy(); n = P[:, 1].copy(); P[:, 1] = ap.ap_dung(n, np.asarray(Ld[i], np.float32)); ha += int((P[:, 1] < n - 1e-6).any()); out[i] = P.astype(np.float16)
p = os.path.join(ap.O, "dm3l.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(len(out), "tep,", ha, "tep co dinh bi ha")
PYEOF
for s in vft4v vft4vs1 vft4vs2; do
  $RS $PY -m v6.product.ghep_thu --name p4_dm3l_${s}_ns005 --col ghep=$O/fbgme3_$s.pkl:0 --col xoa=$O/dm3l.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025 > /dev/null || exit 1
done
$RS $PY experts/P4/n1112/thuoc_cuoi/tc.py --arms W6B2M3=gt_p4_w6b2m3_{s}_ns005 DM3=gt_p4_dm3_{s}_ns005 DM3L=gt_p4_dm3l_{s}_ns005 --thuoc cuoi --md $MD || exit 1
for s in vft4v vft4vs1 vft4vs2; do $PY experts/P4/n1116/giai_phau_1118/gp_nat.py thu --bound gt_p4_dm3l_${s}_ns005 > /dev/null || exit 1; done
echo XONG
