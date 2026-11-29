# -*- coding: utf-8 -*-
"""q11_distill (P4 12/11, CONTEXT #215): chung cat bag seed (s0+s1+s2) thanh 1 hoc tro / kien truc (whisper A1, Zipformer A2).
Cong thuc DAT TRUOC (lanes/P4/nghien_cuu_1111b/q11_distill.md §1): y* = A*y + (1-A)*TB_s sigmoid(z_s/T), A = 0,5, T = 2, hoc tro seed 0.
Khong ro: thay fold f (m<tag>_f<f>.pt, hoc tren fold != f) chi suy luan tren ung vien fold != f; dong fold f giu nhan cung.
  nhan  --kt a1|zip --fold f   -> cache/n1111_q11_distill/<kt>_f<f>/ung.pkl (y mem tren dong hoc) + thay.npy
                                  roi hoc bang a1/a2z `hoc` y nguyen (BCE-with-logits nhan y mem) --tag _dst
  buoc0                        -> cong buoc 0 (fold 0, do nhu cong A-0)
  bao   --md <md>              -> cong nhan ZW(dst)+X0+W+X vs ZW(bag2)+X0+W+X, 3 seed, @ 0,5 % + dai 0,2 / 1 / 2 %
  selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import time

import numpy as np

from experts.P4 import common as C

A, T = 0.5, 2.0
THAY = ("", "_s1", "_s2")
D1 = os.path.join(C.P4, "cache", "n1111_m01_nen_vi"); DZ = os.path.join(D1, "a2z")
OUT = os.path.join(C.P4, "cache", "n1111_q11_distill")


def nhan_mem(y: np.ndarray, z: np.ndarray, a: float = A, t: float = T) -> np.ndarray:
    """y (n,), z (seed, n) logit thay -> a*y + (1-a)*TB_s sigmoid(z_s/t) (ham thuan)."""
    return a * y + (1 - a) * (1 / (1 + np.exp(-np.asarray(z, np.float64) / t))).mean(0)


def du_doan(kt: str, pt: str, idx: np.ndarray) -> np.ndarray:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if kt == "a1":
        from experts.P4.n1111.m01_nen_vi import a1 as M
        m = M.mo_hinh(dev); X = np.load(os.path.join(D1, "mel.npy"), mmap_mode="r")
        k = torch.tensor(pickle.load(open(os.path.join(D1, "ung.pkl"), "rb"))["k"]); bs = 256
    else:
        from experts.P4.n1111.m01_nen_vi import a2z as M
        m = M.mo_hinh(dev, nap=False); X = np.load(os.path.join(DZ, "fb.npy"), mmap_mode="r"); k = torch.tensor(np.load(os.path.join(DZ, "kz.npy"))); bs = 128
    m.load_state_dict(torch.load(pt, map_location="cpu", weights_only=True)); m.eval()
    out = np.zeros(len(idx), np.float32)
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            out[s:s + bs] = m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev)).cpu().numpy()
    del m; torch.cuda.empty_cache()
    return out


def nhan(a) -> None:
    tab = pickle.load(open(os.path.join(D1, "ung.pkl"), "rb"))
    tr = np.where(tab["fold"] != a.fold)[0]; d = os.path.join(OUT, f"{a.kt}_f{a.fold}"); os.makedirs(d, exist_ok=True)
    cd = D1 if a.kt == "a1" else DZ; t0 = time.time()
    z = np.stack([du_doan(a.kt, os.path.join(cd, f"m{t}_f{a.fold}.pt"), tr) for t in THAY])   # thay fold f: chi dong fold != f
    np.save(os.path.join(d, "thay.npy"), np.vstack([tr, z]).astype(np.float64))
    y = tab["y"].astype(np.float64); y[tr] = nhan_mem(tab["y"][tr], z)
    tab = dict(tab, y=y); pickle.dump(tab, open(os.path.join(d, "ung.pkl"), "wb"))
    from sklearn.metrics import roc_auc_score
    yh = pickle.load(open(os.path.join(D1, "ung.pkl"), "rb"))["y"][tr]
    print(f"nhan {a.kt} fold {a.fold}: {len(tr)} dong hoc; AUC thay tren tap hoc {[round(roc_auc_score(yh, x), 3) for x in z]}; "
          f"corr giua seed {np.corrcoef(z)[np.triu_indices(3, 1)].round(3).tolist()}; y* duong TB {y[tr][yh == 1].mean():.3f} am TB {y[tr][yh == 0].mean():.3f}; "
          f"|y*-y| > 0,25: {(np.abs(y[tr] - yh) > 0.25).mean():.2%}; {time.time() - t0:.0f}s -> {d}", flush=True)


def buoc0(a) -> None:
    """Do nhu a1.cong / a2z.cong: fold 0, vi, bo (that va VSS), dinh vft4v p > 2e-4."""
    from sklearn.metrics import roc_auc_score
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    from experts.P4.n1111.m01_nen_vi import a2z as AZ
    tab = pickle.load(open(os.path.join(D1, "ung.pkl"), "rb")); v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    m = (tab["fold"] == 0) & tab["vi"] & ~(tab["real"] & tab["vss"])
    pv = np.array([float(v[i][t, 0]) for i, t in zip(tab["id"][m], tab["t"][m])]); keep = pv > 2e-4; y = tab["y"][m][keep]
    L = ["| kiến trúc | AUC s0 | AUC s1 | AUC s2 | AUC bag2 | AUC bag3 | AUC học trò | ngưỡng (s0+bag2)/2 | (chỉ báo) (s0+bag3)/2 | kết luận |", "|---|---|---|---|---|---|---|---|---|---|"]
    ok = {}
    for kt in a.kt:
        au = {t: roc_auc_score(y, (A1.nap_pred(t, [0]) if kt == "a1" else AZ.nap_pred(DZ, t, [0]))[m][keep]) for t in ("", "_s1", "_s2", "_bag2", "_bag3", "_dst")}
        ng = (au[""] + au["_bag2"]) / 2; ok[kt] = au["_dst"] >= ng
        L.append(f"| {kt} | {au['']:.4f} | {au['_s1']:.4f} | {au['_s2']:.4f} | {au['_bag2']:.4f} | {au['_bag3']:.4f} | **{au['_dst']:.4f}** | {ng:.4f} | {(au[''] + au['_bag3']) / 2:.4f} | {'ĐẠT' if ok[kt] else 'BẠI'} |")
    L.append(f"\nn {int(keep.sum())} ứng viên (dương {int(y.sum())}). " + " ".join(f"BUOC0_{k}_{'OK' if x else 'BAI'}" for k, x in ok.items()))
    print("\n".join(L))
    if a.md:
        open(a.md, "a", encoding="utf-8").write(f"\n## Bước 0 (fold 0, {time.strftime('%d/%m %H:%M')})\n\n" + "\n".join(L) + "\n")


def bao(a) -> None:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    S = wx.SEEDS; arms = {"bag2": "gt_p4_q02_zwxx0_bag2_{s}_ns005", "dst": "gt_p4_q02_zwxx0" + a.arm + "_{s}_ns005"}
    R = {(nm, s): wx.do_bound(b.format(s=s), {"A2X"}, a.limit) for s in S for nm, b in arms.items()}
    g = lambda nm, s, f, lg: R[(nm, s)][("A2X", f, lg)]  # noqa: E731
    L = [f"\n## Cổng nhận @ 0,5 % ({time.strftime('%d/%m %H:%M')})", "",
         "Hai arm cùng giải mã A1 + A2X, chồng ZW+X0+W+X; chỉ thành viên gộp muộn vi (zipwh) khác: **bag2** = TB logit s0+s1; **dst** = học trò 1 seed / kiến trúc. vi = (b) không VSS, en = toàn bộ naten. Δ Req 10 ghép: SE bootstrap 2 000 theo tệp.", "",
         "| seed | arm | lang | 7a | 7b | Req 10 ghép (Δ, SE, fold +/−) | Req 10 xoá | Req 11 ghép | vu oan ghép / 03 trên tệp thật |", "|---|---|---|---|---|---|---|---|---|"]
    for s in S:
        for lg in ("vi", "en"):
            for nm in arms:
                x = g(nm, s, 0.005, lg); d = KCD.dsel(x["per"], g("bag2", s, 0.005, lg)["per"], R[("bag2", s)]["fold"]) if nm == "dst" else None
                L.append(f"| {s} | {nm} | {lg} | {x['7a']:.3f} | {x['7b']:.3f} | {x['10g']:.3f}" + (f" ({d[0]:+.4f}, {d[1]:.4f}, {d[2]}/{d[3]})" if d else "")
                         + f" | {x['10x']:.3f} | {x['11g']:.3f} | {x['vg']} / {x['v03']} trên {x['nt']} |")
    L += ["", "Dải đuôi — 7a · 7b · Req 10 ghép · vu oan ghép / 03 (bag2 → dst):", "", "| seed | lang | f03 | bag2 | dst | Δ7a |", "|---|---|---|---|---|---|"]
    for s in S:
        for lg in ("vi", "en"):
            for f in wx.BAND:
                c = [g(nm, s, f, lg) for nm in arms]
                L.append(f"| {s} | {lg} | {f:.1%} | " + " | ".join(f"{x['7a']:.3f} · {x['7b']:.3f} · {x['10g']:.3f} · {x['vg']}/{x['v03']}" for x in c) + f" | {c[1]['7a'] - c[0]['7a']:+.3f} |")
    tb = lambda nm, k, lg="vi": np.mean([g(nm, s, 0.005, lg)[k] for s in S])  # noqa: E731
    sv = lambda nm: sum(g(nm, s, 0.005, "vi")["vg"] for s in S)  # noqa: E731
    seed7a = [g("dst", s, 0.005, "vi")["7a"] - g("bag2", s, 0.005, "vi")["7a"] for s in S]
    ok = [("7a vi TB ≥ bag2 − 0,002", tb("dst", "7a"), tb("bag2", "7a"), tb("dst", "7a") >= tb("bag2", "7a") - 0.002),
          ("không seed 7a vi < bag2 cùng seed − 0,005 (Δ min)", min(seed7a), 0.0, min(seed7a) >= -0.005),
          ("vu oan (b) ghép tổng 3 seed ≤ bag2 + 1", sv("dst"), sv("bag2"), sv("dst") <= sv("bag2") + 1),
          ("7b vi TB ≥ bag2 − 0,01", tb("dst", "7b"), tb("bag2", "7b"), tb("dst", "7b") >= tb("bag2", "7b") - 0.01),
          ("Req 10 ghép vi TB ≥ bag2 − 0,005", tb("dst", "10g"), tb("bag2", "10g"), tb("dst", "10g") >= tb("bag2", "10g") - 0.005),
          ("Req 10 ghép en TB ≥ bag2 − 0,005", tb("dst", "10g", "en"), tb("bag2", "10g", "en"), tb("dst", "10g", "en") >= tb("bag2", "10g", "en") - 0.005)]
    L += ["", "**Cổng nhận (đặt trước, CONTEXT #215)**", "", "| mục | dst | bag2 | kết luận |", "|---|---|---|---|"]
    L += [f"| {k} | {x:.4g} | {y:.4g} | {'ĐẠT' if o else 'BẠI'} |" for k, x, y, o in ok]
    L += ["", f"Δ7a vi theo seed: {' / '.join(f'{x:+.3f}' for x in seed7a)}. ⇒ **{'ĐẠT' if all(o for *_, o in ok) else 'BẠI'}**", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def selftest() -> None:
    y = np.array([1, 0]); z = np.array([[4.0, -4.0], [0.0, 0.0], [8.0, -8.0]])
    m = nhan_mem(y, z)
    assert abs(m[0] + m[1] - 1) < 1e-9 and 0.8 < m[0] < 0.9, m           # doi xung; 0,5 + 0,5*TB(0,881; 0,5; 0,982)
    assert np.allclose(nhan_mem(y, z, a=1.0), y)
    print("q11 dst selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--kt", nargs="+", default=["a1", "zip"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--md"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--arm", default="_dst")  # --arm/--limit: chi smoke
    a = ap.parse_args(); a.kt = a.kt if a.cmd == "buoc0" else a.kt[0]
    {"nhan": nhan, "buoc0": buoc0, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
