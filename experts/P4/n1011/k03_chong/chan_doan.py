# -*- coding: utf-8 -*-
"""k03 (10/11): chan doan T4.5 'chong' (= vang 0,6 + on 25 dB + Opus 24k, sinh_dieu_kien.py) theo TANG cua vft4v, 0 GPU, chi doc OOF co san.
  Bang 1: moi tang (FT-4v rieng, TCN = 2 lg(fuse1) - lg(ft2), fu = p6 de cu, vft4v) dung rieng, nguong 0,5 % tu tep that KHO fold khac
          (nhu do_dieu_kien) -> % bat + trung vi phan vi diem tai moc so voi max tep that kho.
  Bang 2: can tren LAC QUAN (in-sample): nguong = phan vi 1-q cua max tep that CUNG dieu kien, gop moi fold, q 0,5 % / 2 %.
  Bang 3: de cu: moc trong top-8 dinh fu (<= 0,1 s) + trung vi diem verify khi duoc de cu.
  python -m experts.P4.n1011.k03_chong.chan_doan [--out experts/P4/dem/N1011_K03_CHONG.md]"""
import collections
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C
from experts.P4 import do_dieu_kien as DK

BO = "p4_dieukien"
CONDS = ("goc", "vang03", "vang06", "on25", "opus24", "chong")
O = C.OOF_DIR
L = lambda f: pickle.load(open(f, "rb"))                                       # noqa: E731
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))   # noqa: E731


def folds(pat):
    o = {}
    for f in range(5):
        if os.path.exists(pat.format(f=f)):
            o.update(L(pat.format(f=f)))
    return o


def cond_of(r):
    return r["id"].split("_")[1]


def tai(dk, real):
    """{tang: {id: (T, 2) float32}} cho tep that kho + tep goc + tep dieu kien."""
    want = set(real) | {r["src"] for r in dk} | {r["id"] for r in dk if cond_of(r) in CONDS}
    pick = lambda *ds: {i: np.asarray(v, np.float32)[:, :2] for d in ds for i, v in d.items() if i in want}   # noqa: E731
    st = {"ft4v": pick(folds(".tmp_v6/cache/boundary_oof_ft4v_f{f}.pkl"), folds(O + "/ft_ft4v_f{f}_" + BO + ".pkl"))}
    f1, f2 = pick(L(".tmp_v6/cache/boundary_oof_fuse1.pkl"), L(O + f"/fuse1_{BO}.pkl")), \
        pick(folds(".tmp_v6/cache/boundary_oof_ft2_f{f}.pkl"), folds(O + "/ft_ft2_f{f}_" + BO + ".pkl"))
    st["tcn"] = {}
    for i in set(f1) & set(f2):
        n = min(len(f1[i]), len(f2[i]))
        st["tcn"][i] = 1 / (1 + np.exp(-(2 * lg(f1[i][:n]) - lg(f2[i][:n]))))
    st["fu"] = pick(L(O + "/fu_ft4v.pkl"), L(O + f"/fu_ft4v_{BO}.pkl"))
    st["vft4v"] = pick(L(O + "/vft4v.pkl"), L(O + f"/vft4v_{BO}.pkl"))
    return st


def cap(dk):
    """[(cond, id diem, ban ghi)] tep SUA; hang goc lay mot lan (qua vang06)."""
    out = []
    for r in dk:
        if r["kind"].startswith("nguyen") or cond_of(r) not in CONDS:
            continue
        out.append((cond_of(r), r["id"], r))
        if cond_of(r) == "vang06":
            out.append(("goc", r["src"], r))
    return out


def moc(P, meta):
    """[(cot, khung moc)]"""
    return [(0 if c == 1 else 1, int(round(t / C.DT))) for t, c in C.D.joints(meta)]


def bang1(st, dk, real):
    L1 = ["| tang | cond | vi thay | vi chen | vi xoa | en thay | en chen | en xoa |", "|---" * 8 + "|"]
    for name, sc in st.items():
        th = DK.nguong(sc, real)
        mx = {l: np.sort([sc[i].max(0) for i, (lx, _) in real.items() if i in sc and lx == l], axis=0) for l in ("vi", "en")}
        agg = collections.defaultdict(lambda: [0, 0, []])
        for cond, i, r in cap(dk):
            if i not in sc:
                continue
            l = r["meta"]["lang"]
            bat, _ = DK.cham_tep(sc[i], th[(l, C.D.person_fold(r["meta"]))], r["meta"])
            pc = [np.searchsorted(mx[l][:, c], sc[i][max(0, k - 5):k + 6, c].max(initial=0)) / len(mx[l]) for c, k in moc(sc[i], r["meta"])]
            a = agg[(cond, l, DK.op_of(r["kind"]))]
            a[0] += bool(bat); a[1] += 1; a[2].append(min(pc) if pc else 0)
        for cond in CONDS:
            cell = lambda l, op: (lambda a: f"{a[0] / a[1]:.0%} · p{np.median(a[2]):.2f}" if a[1] else "-")(agg[(cond, l, op)])   # noqa: E731
            L1.append(f"| {name} | {cond} | " + " | ".join(cell(l, op) for l in ("vi", "en") for op in ("thay", "chen", "xoa")) + " |")
    return L1


def bang2(st, dk, real):
    L2 = ["| tang | cond | ngu | q 0,5 %: thay / chen / xoa | q 2 %: thay / chen / xoa |", "|---|---|---|---|---|"]
    for name in ("ft4v", "fu", "vft4v"):
        sc = st[name]
        for cond in ("goc", "vang03", "vang06", "chong"):
            for l in ("vi", "en"):
                if cond == "goc":
                    ids_r = [i for i, (lx, _) in real.items() if lx == l and i in sc]
                else:
                    ids_r = [r["id"] for r in dk if cond_of(r) == cond and r["kind"].startswith("nguyen") and r["meta"]["lang"] == l and r["id"] in sc]
                M = np.array([sc[i].max(0) for i in ids_r])
                cells = []
                for q in (0.005, 0.02):
                    th = tuple(float(np.quantile(M[:, c], 1 - q)) for c in (0, 1))
                    k, n = collections.Counter(), collections.Counter()
                    for c2, i, r in cap(dk):
                        if c2 == cond and r["meta"]["lang"] == l and i in sc:
                            op = DK.op_of(r["kind"]); k[op] += bool(DK.cham_tep(sc[i], th, r["meta"])[0]); n[op] += 1
                    cells.append(" / ".join(f"{k[o] / max(n[o], 1):.0%}" for o in ("thay", "chen", "xoa")))
                L2.append(f"| {name} | {cond} | {l} (n that {len(M)}) | {cells[0]} | {cells[1]} |")
    return L2


def bang3(st, dk):
    fu, vf = st["fu"], st["vft4v"]
    agg = collections.defaultdict(lambda: [0, 0, []])
    for cond, i, r in cap(dk):
        if i not in fu or i not in vf:
            continue
        for c, k in moc(fu[i], r["meta"]):
            pk = C.peaks(fu[i][:, c]); nom = bool(len(pk) and np.abs(pk - k).min() <= 5)
            a = agg[(cond, r["meta"]["lang"], ("ghep", "xoa")[c])]
            a[0] += nom; a[1] += 1
            if nom:
                a[2].append(float(vf[i][max(0, k - 5):k + 6, c].max()))
    L3 = ["| cond | vi ghep | vi xoa | en ghep | en xoa |", "|---|---|---|---|---|"]
    for cond in CONDS:
        L3.append(f"| {cond} | " + " | ".join(
            (lambda a: f"{a[0] / a[1]:.0%} · v{np.median(a[2]) if a[2] else 0:.2f}")(agg[(cond, l, ch)]) for l in ("vi", "en") for ch in ("ghep", "xoa")) + " |")
    return L3


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(C.DEM, "N1011_K03_CHONG.md")
    it = C.items_nat()
    real = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]}
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", BO, "manifest.json"), encoding="utf-8"))
    st = tai(dk, real)
    md = ["# N1011 k03_chong — chẩn đoán T4.5 «chong» theo tầng vft4v (0 GPU, tự sinh bởi `experts/P4/n1011/k03_chong/chan_doan.py`)", "",
          "chong = vang RT60 yêu cầu 0,6 s (đo lại 0,807 s, cùng RIR với vang06) → ồn MUSAN 25 dB → Opus 24k (`experts/P4/sinh_dieu_kien.py`).", "",
          "## 1. Từng tầng dùng riêng, ngưỡng 0,5 % từ tệp thật KHÔ fold khác (như do_dieu_kien): % bắt · p = trung vị phân vị điểm tại mốc so với max tệp thật khô", ""] \
        + bang1(st, dk, real) + ["", "## 2. Cận trên LẠC QUAN: ngưỡng từ tệp thật CÙNG điều kiện, gộp mọi fold (in-sample)", ""] + bang2(st, dk, real) \
        + ["", "## 3. Đề cử: % mốc nằm trong top-8 đỉnh fu (≤ 0,1 s) · v = trung vị điểm vft4v tại mốc khi được đề cử", ""] + bang3(st, dk)
    open(out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md)); print("->", out)


if __name__ == "__main__":
    main()
