# -*- coding: utf-8 -*-
"""04/12 (P0 tra loi 04/12 §5 viec 4, huong (ii)): DAC TRUNG NHAT QUAN HAI BEN MOI — buoc DINH GIA (chua hoc, chua doi cot nao).
Cau hoi: dac trung so hai phia (sau nen, dap ung kenh, pho tieng nen) co tach moi XOA khoi khoang giua tu / diem bat ky cua loi THAT khong,
nhat la nhom moi «khong ung vien» (cot xoa ung vien h6w6b2m3 max +-0,5 s < 0,02)?
  python experts/P4/n1204/hai_ben/hai_ben.py   -> experts/P4/n1204/hai_ben/DINH_GIA_HAI_BEN.md (+ cache/n1204_hai_ben/dac_trung.pkl)
Hai cua so L = [t - 0,8, t - 0,05] s, R = [t + 0,05, t + 0,8] s; khung 25 ms buoc 10 ms; log-mel 40 dai.
  f_san  = |p10 nang luong L - p10 nang luong R| (dB)                 — buoc nhay san nhieu
  f_kenh = khoang cach pho TB khung CO TIENG (nang luong > trung vi) hai ben, bo muc chung (tru TB theo dai)  — dap ung kenh
  f_nen  = nhu f_kenh tren khung LANG (nang luong < p20)                — pho tieng nen
  f_tong = TB z-score ba dac trung (z theo am)
Duong: moi xoa that (joints2[1]) tep goc khong VSS. Am: tam khoang giua tu (CTC, cache/n1204_khe) tren tep THAT khong VSS; khong co CTC -> 5 diem
ngau nhien / tep that. Bo VSS (thuoc 04/12)."""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1204", "khe_asr"))
from experts.P4 import common as C  # noqa: E402

SR, W, G = 16000, 0.8, 0.05
CD = os.path.join(KHO, "experts", "P4", "cache", "n1204_hai_ben")


def dac(x: np.ndarray, t: float, mel: np.ndarray, E: np.ndarray) -> tuple | None:
    """(f_san, f_kenh, f_nen) tai t (s); None neu thieu khung mot ben (ham thuan tren mel (40, F) log, E (F,) dB, khung 10 ms)."""
    f = lambda s: int(round(s / 0.01))  # noqa: E731
    a0, a1, b0, b1 = f(t - W), f(t - G), f(t + G), f(t + W)
    if a0 < 0 or b1 > E.shape[0] or a1 - a0 < 20 or b1 - b0 < 20:
        return None
    EL, ER, ML, MR = E[a0:a1], E[b0:b1], mel[:, a0:a1], mel[:, b0:b1]

    def pho(Mx, Ex, chon):
        m = chon(Ex)
        if m.sum() < 5:
            return None
        v = Mx[:, m].mean(1); return v - v.mean()
    out = [abs(np.percentile(EL, 10) - np.percentile(ER, 10))]
    for chon in (lambda e: e > np.median(e), lambda e: e < np.percentile(e, 20)):
        u, v = pho(ML, EL, chon), pho(MR, ER, chon)
        out.append(np.nan if u is None or v is None else float(np.sqrt(np.mean((u - v) ** 2))))
    return tuple(out)


def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg])) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def tpr_at(pos, neg, fpr) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    return float(np.mean(pos > np.quantile(neg, 1 - fpr))) if len(pos) and len(neg) else float("nan")


def main() -> None:
    import librosa
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    import khe as K
    items = C.items_nat(); O = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb")); rng = np.random.default_rng(0)
    os.makedirs(CD, exist_ok=True); R = {lg: {"pos": [], "khong": [], "neg": []} for lg in ("vi", "en")}; t0 = time.time()
    for lg, bo in (("vi", "v6natvi"), ("en", "v6naten")):
        p = os.path.join(K.CD, f"ctc_{lg}.pkl"); ctc = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
        ids = sorted(i for i, it in items.items() if it["set"] == bo and it["cfg"] == "goc" and it.get("wav") and str(it["meta"].get("source")) != "vss" and i in O)
        for n, i in enumerate(ids):
            it = items[i]; xo = C.joints2(it["meta"])[1]
            if not it["real"] and not xo:
                continue
            x = doc_wav(it["wav"]); S = librosa.feature.melspectrogram(y=x, sr=SR, n_fft=400, hop_length=160, win_length=400, n_mels=40)
            mel = np.log(S + 1e-10); E = 10 * np.log10(S.sum(0) + 1e-10); dur = len(x) / SR
            if it["real"]:
                if i in ctc:
                    c = ctc[i]; ts = [((a + b) / 2 + 0.5) * 0.02 for a, b in K.khe(c["am"].astype(int), c["blank"], c["ws"], 2)]
                else:
                    ts = list(rng.uniform(1.0, max(dur - 1.0, 1.01), 5))
                R[lg]["neg"] += [d for d in (dac(x, t, mel, E) for t in ts) if d is not None]
            c1 = np.asarray(O[i], np.float32)[:, 1]
            for j in xo:
                d = dac(x, j, mel, E)
                if d is None:
                    continue
                R[lg]["pos"].append(d); f = int(j / 0.02); w = c1[max(0, f - 25):f + 26]
                if (w.max() if len(w) else 0) < 0.02:
                    R[lg]["khong"].append(d)
            if n % 1000 == 0:
                print(f"  {lg} {n}/{len(ids)} tep, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(R, open(os.path.join(CD, "dac_trung.pkl"), "wb"))
    L = ["# Định giá đặc trưng nhất quán hai bên mối xoá — 04/12", "", __doc__.split("\n", 1)[1].strip().replace("\n", "  \n"), "",
         "AUC: mối xoá (dương) so với âm (khoảng giữa từ trên tệp thật). TPR @ FPR = tỉ lệ mối vượt ngưỡng đặt ở phân vị (1 − FPR) của âm.", ""]
    for lg in ("vi", "en"):
        P, Kh, N = (np.array(R[lg][k], float).reshape(-1, 3) for k in ("pos", "khong", "neg"))
        mu, sd = np.nanmean(N, 0), np.nanstd(N, 0) + 1e-9; z = lambda A: np.nanmean((A - mu) / sd, 1)  # noqa: E731
        L += [f"## {lg} — {len(P)} mối xoá ({len(Kh)} không ứng viên), {len(N)} điểm âm", "",
              "| đặc trưng | AUC mọi mối | AUC mối không ứng viên | TPR @ FPR 5 % (mọi / không ứng viên) | TPR @ FPR 1 % |", "|---|---|---|---|---|"]
        for k, ten in enumerate(("f_san", "f_kenh", "f_nen")):
            L.append(f"| {ten} | {auc(P[:, k], N[:, k]):.3f} | {auc(Kh[:, k], N[:, k]):.3f} | {tpr_at(P[:, k], N[:, k], .05):.3f} / {tpr_at(Kh[:, k], N[:, k], .05):.3f} | "
                     f"{tpr_at(P[:, k], N[:, k], .01):.3f} / {tpr_at(Kh[:, k], N[:, k], .01):.3f} |")
        L.append(f"| f_tong | {auc(z(P), z(N)):.3f} | {auc(z(Kh), z(N)):.3f} | {tpr_at(z(P), z(N), .05):.3f} / {tpr_at(z(Kh), z(N), .05):.3f} | "
                 f"{tpr_at(z(P), z(N), .01):.3f} / {tpr_at(z(Kh), z(N), .01):.3f} |")
        L.append("")
    ra = os.path.join(os.path.dirname(os.path.abspath(__file__)), "DINH_GIA_HAI_BEN.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
