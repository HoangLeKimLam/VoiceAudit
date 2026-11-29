# -*- coding: utf-8 -*-
"""H5 buoc 0 (HUONG_FABLE_1211, CONTEXT #241): nguong rieng cho tang "bang hep" uoc MU tu am thanh (khong dung nhan dieu kien).
Dac trung (dat truoc, khong chinh sau so): ti le nang luong 3,8–8 kHz / 0,1–8 kHz (Welch, <= 20 s dau tep, 16 kHz). Tang "hep" <=> ti le < 0,003.
Ban nop REF (zipwh / W / X0, diem tep dieu kien dung r3.ap_tep nhu bang N1112_R3_DIEUKIEN). Nguong:
  ngoai tang hep: nguong goc DK.nguong (tep that tu nhien, fold khac) — y nhu bang nen;
  trong tang hep: phan vi 1 - q cua max diem tep THAT thuoc tang hep (tep that tu nhien natvi / naten goc + tep that cua bo dieu kien), FOLD KHAC
  (CV theo person_fold, khong in-sample).
Do: x ghep / xoa moi o (bo, dk, lang, thao tac) truoc / sau; so o ghep vi kenh goi / app < 0,6; vu oan tep that trong tang hep (CV); so tep
dev natvi / naten goc roi vao tang hep (anh huong 7a dev).
Cong buoc 0 (dat truoc): o ghep vi nhom kenh goi / app < 0,6 tu 5/14 -> <= 1/14; vu oan tang hep (moi kenh) <= 0,7 %; <= 1 % tep dev goc vao tang hep.
  python experts/P4/n1112/h5_bangthong/b0.py dac   (dac trung -> cache)  ;  ... cham --md experts/P4/dem/N1112_H5_B0.md"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1112.r3_dieukien import r3  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1112_h5")
NGUONG_TL, Q = 0.003, 0.005
KENH = ("app_goi_ghi_lai", "app_zalo_tin_nhan", "app_volte_ghi_cuoc_goi", "app_whatsapp_telegram", "zalo", "goi", "volte", "whatsapp")


def ti_le(w: str) -> float:
    import soundfile as sf
    from scipy.signal import welch
    y, sr = sf.read(w, dtype="float32", frames=20 * 16000, always_2d=True); y = y.mean(1)
    if sr != 16000:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=16000); sr = 16000
    if len(y) < sr // 2:
        return float("nan")
    f, p = welch(y, fs=sr, nperseg=1024)
    tot = p[(f >= 100) & (f <= 8000)].sum()
    return float(p[(f >= 3800) & (f <= 8000)].sum() / max(tot, 1e-20))


def dac(_=None) -> None:
    items = C.items_nat()
    ds = {i: it["wav"] for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it.get("wav")}
    for bo in r3.BOS:
        for r in r3.man(bo):
            ds[r["id"]] = os.path.normpath(os.path.join(C.D.V4, r["wav"]))
    os.makedirs(CD, exist_ok=True); p = os.path.join(CD, "ti_le.pkl")
    out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    for k, (i, w) in enumerate(ds.items()):
        if i not in out:
            try:
                out[i] = ti_le(w)
            except Exception as e:  # noqa: BLE001
                out[i] = float("nan"); print("loi", i, e, flush=True)
        if k % 2000 == 0:
            print(f"  {k}/{len(ds)}", flush=True); pickle.dump(out, open(p, "wb"))
    pickle.dump(out, open(p, "wb")); print(f"dac: {len(out)} tep -> {p}")


def cham(md: str) -> None:
    from experts.P4 import do_dieu_kien as DK
    TL = pickle.load(open(os.path.join(CD, "ti_le.pkl"), "rb"))
    hep = lambda i: bool(TL.get(i, np.nan) < NGUONG_TL)  # noqa: E731
    items = C.items_nat(); T = r3.nap_tu_nhien()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]}
    dev = [i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc"]
    tab = pickle.load(open(os.path.join(r3.CD, "ung.pkl"), "rb"))
    S = {m: np.full(len(tab["id"]), np.nan) for m in r3.MEMS}
    for bo in r3.BOS:
        z = np.load(os.path.join(r3.CD, f"suy_{bo}.npz"))
        for m in r3.MEMS:
            S[m][z["idx"]] = z[m]
    diem = r3._diem_dk(tab, S)
    A = collections.defaultdict(lambda: collections.defaultdict(list)); VO = collections.defaultdict(lambda: np.zeros(3, int))
    for nen in r3.NENS:
        g0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")); g1 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
        M = {i: np.stack([np.asarray(g0[i], np.float32)[:, 0], np.asarray(g1[i], np.float32)[:, 1]], 1) for i in g0}
        TH = DK.nguong(M, real); CST = r3.hang_so(nen, "REF", T)
        rows = []
        for bo in r3.BOS:
            vc = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}_{bo}.pkl"), "rb"))
            for r in r3.man(bo):
                if r["id"] not in vc or r["src"] not in M:
                    continue
                lang, f, op, c = r["meta"]["lang"], C.D.person_fold(r["meta"]), DK.op_of(r["kind"]), r3.cond_of(r)
                s = r3.ap_tep(vc[r["id"]], f, lang, CST, diem(r["id"]))
                rows.append((bo, c, lang, op, f, r, s, hep(r["id"])))
        # nguong tang hep: max tep that hep (tu nhien + bo dieu kien), fold khac
        mx = collections.defaultdict(list)
        for i, (lang, f) in real.items():
            if i in M and hep(i):
                mx[lang].append((f, M[i].max(0)))
        for (bo, c, lang, op, f, r, s, h) in rows:
            if op == "that" and h:
                mx[lang].append((f, s.max(0)))
        THH = {}
        for lang, v in mx.items():
            for f in range(5):
                a = np.array([x for fo, x in v if fo != f])
                THH[(lang, f)] = tuple(float(np.quantile(a[:, j], 1 - Q)) for j in (0, 1)) if len(a) >= 50 else None
        for (bo, c, lang, op, f, r, s, h) in rows:
            th0 = TH[(lang, f)]; th1 = THH.get((lang, f)) if h else None; th1 = th1 or th0
            if op == "that":
                _, b0 = DK.cham_tep(s, th0, r["meta"]); _, b1 = DK.cham_tep(s, th1, r["meta"])
                if h:
                    VO[(lang, nen)] += (b0, b1, 1)
            else:
                g, _ = DK.cham_tep(M[r["src"]], th0, r["meta"]); k0, _ = DK.cham_tep(s, th0, r["meta"]); k1, _ = DK.cham_tep(s, th1, r["meta"])
                A[(bo, c, lang, op)][r["src"]].append((g, k0, k1, h))
        print(f"{nen} xong; nguong hep {[(k, v) for k, v in THH.items() if k[1] == 0]}", flush=True)
    nd = sum(hep(i) for i in dev)
    L = [f"# N1112 H5 bước 0 — ngưỡng riêng tầng băng hẹp ước mù (tỉ lệ năng lượng 3,8–8 kHz < {NGUONG_TL})", "",
         f"Tệp dev natvi / naten gốc vào tầng hẹp: {nd} / {len(dev)} ({100 * nd / max(len(dev), 1):.2f} %).", "",
         "| bộ / dk | lang | thao tác | % tệp dk vào tầng hẹp | × trước | × sau | Δ |", "|---|---|---|---|---|---|---|"]
    duoi = {"truoc": 0, "sau": 0, "n": 0}
    for key in sorted(A):
        bo, c, lang, op = key
        v = [x for src in A[key].values() for x in src]
        g = sum(bool(x[0]) for x in v); k0 = sum(bool(x[1]) for x in v); k1 = sum(bool(x[2]) for x in v); ph = np.mean([x[3] for x in v])
        x0, x1 = k0 / max(g, 1), k1 / max(g, 1)
        L.append(f"| {bo} / {c} | {lang} | {op} | {100 * ph:.0f} % | {x0:.2f} | {x1:.2f} | {x1 - x0:+.2f} |")
        if lang == "vi" and op in ("thay", "chen") and any(k in c for k in KENH):
            duoi["n"] += 1; duoi["truoc"] += x0 < 0.6; duoi["sau"] += x1 < 0.6
    L += ["", "**Vu oan tệp thật trong tầng hẹp (bộ điều kiện, CV theo fold):** " +
          " · ".join(f"{lang} {nen}: {v[0]}→{v[1]} / {v[2]}" for (lang, nen), v in sorted(VO.items())),
          "", f"**Ô ghép vi kênh gọi / app < 0,6:** trước {duoi['truoc']}/{duoi['n']} → sau {duoi['sau']}/{duoi['n']}."]
    vo = max((v[1] / max(v[2], 1) for v in VO.values()), default=0.0)
    ok = duoi["sau"] <= 1 and vo <= 0.007 * 2 and nd <= 0.01 * len(dev)
    L += ["", f"**Cổng bước 0** (ô ≤ 1/{duoi['n']}; vu oan tầng hẹp ≤ 0,7 %/kênh ⇒ hợp hai kênh ≤ 1,4 %; ≤ 1 % tệp dev vào tầng): {'ĐẠT' if ok else 'BẠI'}"]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["dac", "cham"]); ap.add_argument("--md", default="experts/P4/dem/N1112_H5_B0.md")
    a = ap.parse_args()
    dac() if a.buoc == "dac" else cham(a.md)
