# -*- coding: utf-8 -*-
"""11/12 luong R (do them, khong cong): su kien LEN tinh lai tren CPU (sin = mdct_nb, KBD = FFT fp64) so voi cache GPU fp32 cua TTCUR (ev_<lg>.pkl, cung theta).
  python len_kiem.py --lg vi|en --n 40"""
import argparse, os, pickle, sys, time
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--lg", required=True); ap.add_argument("--n", type=int, default=40); a = ap.parse_args(); sys.argv = sys.argv[:1]
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
for q in ("experts/P4/n1211/r", "experts/P4/n1206/a3k", "experts/P4/n1209/len2", "experts/P4/n1209/len4"):
    sys.path.insert(0, os.path.join(KHO, q))
import mdct_nb as NB, aac as A, len2 as L  # noqa: E401,E402
if a.lg == "vi":
    import len4 as L4  # noqa: F401  (L.vit = vit troi)
    L4.D = 12; L.HS["vi"] = ("48000/576/sin", "44100/576/sin", "44100/1024/sk")
L.LG = a.lg
A.ma_tran = lambda x, rate, N, w="sin", f0=3000.0, f1=7500.0, nguong=-4.0: (NB.ma_tran_nb(x, rate, N, f0, f1, nguong) if w == "sin" else NB.ma_tran_fft(x, rate, N, w, f0, f1, nguong))
for q in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, q))
import tt, score  # noqa: E401,E402
E = pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1210_ttcur/ev_{a.lg}.pkl"), "rb")); th = E["theta"]; R = E["tep"]
BO = ("p4_vangtruoc p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_fosd p4_suatay_claude p4_suatay_mophong p4_catlang_B p4_xoakhop_mophong p4_tachkenh").split()
F = {}
for b in BO:
    for i, v in tt.tep_bo(b).items():
        if i in R and str(v[1].get("lang", ""))[:2] == a.lg:
            F[i] = v[0]
co = sorted(i for i in F if R[i]["ev"]); khong = sorted(i for i in F if not R[i]["ev"] and R[i]["zg"] >= L.G0)
rng = np.random.default_rng(20261211); chon = list(rng.choice(co, min(len(co), a.n // 2), replace=False)) + list(rng.choice(khong, min(len(khong), a.n // 2), replace=False))
khop = lech = 0; dzg = 0.0; t0 = time.time(); am = 0.0
for i in chon:
    x = score.doc_wav(F[i]).astype(np.float64); am += len(x) / 16000; r = R[i]
    zg, u, hop = L.tot(x, "cpu")
    ev = [(t, round(float(p), 3), round(float(q), 3)) for t, p, q in (L.su_kien(L.vit(u, th[r["fold"]]), u, hop) if zg >= L.G0 else [])]
    ev0 = [(t, round(p, 3), round(q, 3)) for t, p, q in r["ev"]]; ok = ev == ev0; khop += ok; lech += not ok; dzg = max(dzg, abs(zg - r["zg"]))
    if not ok:
        print("LECH", i, "cpu", ev, "gpu", ev0, f"zg {zg:.3f} / {r['zg']:.3f}", flush=True)
print(f"{a.lg}: {len(chon)} tep ({min(len(co), a.n // 2)} co su kien), {am:.0f} s am; su kien trung {khop} / {len(chon)}, lech {lech}; max|dzg| {dzg:.4f}; {time.time() - t0:.0f} s", flush=True)
