#!/bin/bash
# 02/12: tron (E6 sach + E6 sach+p5_voc_doan) giu bao nham nhu cu, chua thay vi 0,41 -> 0,55, en 0,49 -> 0,60.
# Do thuoc chon (giau tung ho) cho ban tron: hoc vocdoan giau XTTS / CosyVoice (song song, luu trong so) -> tron voi sach_lofo cung ho -> lofo_cham.
cd "$(dirname "$(readlink -f "$0")")/../../.."
export CUDA_VISIBLE_DEVICES=0; PY=".venv_gpu/bin/python -W ignore"
for h in xtts cosyvoice; do
  P5_TAG=_sach_vocdoan_lofo_$h P5_E6_LUU=1 P5_E6_GIU_HO=kokoro,$h P5_E6_FR=xlsr_l4full_p5,xlsr300_l12 P5_E6_W_KHO=4 P5_E6_THEM_BO=p5_voc_doan \
    nice -n 10 taskset -c 8-23 $PY experts/P5/e6_l4/train.py > experts/P5/e6_l4/train_sach_vocdoan_lofo_$h.log 2>&1 &
done
wait
cd experts/P5/e6_l4
../../../.venv/bin/python - <<'PY'
import pickle, numpy as np
def tron(a, b, ra):
    A, B = pickle.load(open(a, "rb")), pickle.load(open(b, "rb")); O = {}
    for i, x in A.items():
        if i in B:
            T = min(len(x), len(B[i])); O[i] = ((x[:T].astype(np.float32) + B[i][:T].astype(np.float32)) / 2).astype(np.float16)
    pickle.dump(O, open(ra, "wb"))
for h in ("xtts", "cosyvoice"):
    tron(f"oof_e6_sach_lofo_{h}.pkl", f"oof_e6_sach_vocdoan_lofo_{h}.pkl", f"oof_e6_tron_vocdoan_lofo_{h}.pkl")
PY
nice -n 15 ../../../.venv/bin/python -W ignore lofo_cham.py --goc oof_e6_tron_sach_vocdoan.pkl --items items_e6_sach.json --mau "oof_e6_tron_vocdoan_lofo_{ho}.pkl" xtts cosyvoice > lofo_tron_vocdoan.md 2>&1
echo "XONG $(date)" >> voc_run.log
