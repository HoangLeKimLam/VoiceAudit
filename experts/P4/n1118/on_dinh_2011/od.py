# -*- coding: utf-8 -*-
"""20/11 (Long: «research diem nghen ... lam cho diem on dinh»): DO vi sao diem @ 0,5 % khong on dinh. Chi CPU, chi doc OOF da ghep (boundary_oof_gt_*).
Nguong cua thuoc (fuse9.Ctx9.th): tau[(lang, fold)] = phan vi 0,995 "higher" cua MAX-theo-tep diem tep THAT cac fold khac  => thong ke thu tu cuc tri.
Proxy bat (khong qua giai ma A2X): tep co moc xoa bat neu max cot 1 trong +-0,5 s quanh moc >= tau; tep ghep: max cot 0 trong +-0,5 s quanh bien >= tau.
  python experts/P4/n1118/on_dinh_2011/od.py > experts/P4/dem/N1120_ON_DINH.md"""
from __future__ import annotations

import ast
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from v6.boundary import detect as D  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
ARMS = {"UNG_VIEN": "gt_p4_ge_fbgme3f3_{s}_ns005", "VA8": "gt_p4_and_{s}_ns005", "W6": "gt_p4_w6be_{s}_ns005", "W8": "gt_p4_w8be_{s}_ns005", "W12": "gt_p4_w12be_{s}_ns005"}
Q, W, B = 0.005, 25, 2000
rng = np.random.default_rng(0)
items = D.load_items()


def nap(tag):
    return pickle.load(open(D.tagged(D.OOFP, tag), "rb"))


def edits(it):
    e = it["meta"].get("edits") or []
    return ast.literal_eval(e) if isinstance(e, str) else e


def lang(it):
    return str(it["meta"].get("lang") or ("en" if it["set"] == "v6naten" else "vi"))[:2]


ob0 = nap(ARMS["UNG_VIEN"].format(s="vft4v"))
IDS = [i for i, it in items.items() if it["set"] in ("v6natvi", "v6naten") and it["cfg"] == "goc" and i in ob0
       and not (it["set"] == "v6natvi" and str(it["meta"].get("source")) == "vss")]
REAL = {lg: [i for i in IDS if items[i]["real"] and lang(items[i]) == lg] for lg in ("vi", "en")}
FOLD = {i: items[i]["fold"] for i in IDS}
MOC = {0: {}, 1: {}}     # cot -> {id: [khung moc]}
for i in IDS:
    if items[i]["real"]:
        continue
    for e in edits(items[i]):
        xoa = str(e.get("op", "")).startswith("xoa") or e.get("sub") == "cat_bo"
        ts = [e["joint"]] if (xoa and e.get("joint") is not None) else [e.get("start"), e.get("end")]
        MOC[1 if xoa else 0].setdefault(i, []).extend(int(round(t / 0.02)) for t in ts if t is not None)


def dac(ob, c):
    """(mx tep that {id: max}, pk {id: dinh quanh moc})"""
    mx = {i: float(ob[i][:, c].max()) for lg in REAL for i in REAL[lg]}
    pk = {}
    for i, fs in MOC[c].items():
        fs = [f for f in fs if 0 <= f < len(ob[i]) + W]
        if not fs:
            continue
        x = ob[i][:, c]; pk[i] = max(float(x[max(0, f - W):f + W + 1].max()) for f in fs if len(x[max(0, f - W):f + W + 1]))
    return mx, pk


def tau(mx, real, w=None):
    """{fold: nguong}; w = so lan lap cua tung tep that (bootstrap) hoac None."""
    out = {}
    f = np.array([FOLD[i] for i in real]); v = np.array([mx[i] for i in real])
    for k in range(5):
        m = f != k
        vv = v[m] if w is None else np.repeat(v[m], w[m])
        out[k] = float(np.quantile(vv, 1 - Q, method="higher")) if len(vv) else np.inf
    return out


def bat(pk, th, lg):
    ids = [i for i in pk if lang(items[i]) == lg]
    return float(np.mean([pk[i] >= th[FOLD[i]] for i in ids])), len(ids)


def boot(mx, pk, lg):
    real = REAL[lg]; n = len(real); out = np.zeros(B)
    ids = [i for i in pk if lang(items[i]) == lg]; p = np.array([pk[i] for i in ids]); f = np.array([FOLD[i] for i in ids])
    for b in range(B):
        w = np.bincount(RS[lg][b], minlength=n); th = tau(mx, real, w)
        out[b] = np.mean(p >= np.array([th[k] for k in range(5)])[f])
    return out


RS = {lg: rng.integers(0, len(REAL[lg]), (B, len(REAL[lg]))) for lg in REAL}
print("# N1120 — vì sao điểm @ 0,5 % không ổn định (proxy bắt quanh mốc, không qua giải mã A2X)\n")
print(f"Tệp thật: vi (b) {len(REAL['vi'])}, en {len(REAL['en'])}. Ngưỡng mỗi fold = phân vị 0,995 «higher» của max-theo-tệp trên tệp thật 4 fold còn lại "
      f"(≈ {len(REAL['vi']) * 4 // 5} / {len(REAL['en']) * 4 // 5} tệp) = **giá trị lớn thứ 3**. Bootstrap {B} lần lấy lại tệp thật (cùng chỉ số cho mọi bản ⇒ so cặp).\n")
OB = {(a, s): nap(p.format(s=s)) for a, p in ARMS.items() for s in SEEDS}
for a in ARMS:      # ban GOP 3 nen: trung binh diem khung cua 3 nen (mot he thong duy nhat)
    OB[(a, "TB3")] = {i: np.mean([OB[(a, s)][i][:, :2] for s in SEEDS], 0) for i in IDS if all(i in OB[(a, s)] for s in SEEDS)}
BO = {}
for c, ten in ((1, "xoá"), (0, "ghép")):
    print(f"## Cột {c} ({ten})\n")
    print("| bản | nền | vi: bắt | vi: bootstrap TB ± sd [5–95 %] | en: bắt | en: bootstrap TB ± sd [5–95 %] |\n|---|---|---|---|---|---|")
    for a in ARMS:
        for s in SEEDS + ("TB3",):
            mx, pk = dac(OB[(a, s)], c); cell = []
            for lg in ("vi", "en"):
                r, n = bat(pk, tau(mx, REAL[lg]), lg); bo = boot(mx, pk, lg); BO[(c, a, s, lg)] = bo
                cell += [f"{r:.3f} (n {n})", f"{bo.mean():.3f} ± {bo.std():.3f} [{np.quantile(bo, .05):.3f}–{np.quantile(bo, .95):.3f}]"]
            print(f"| {a} | {s} | " + " | ".join(cell) + " |")
    print()
    print("So cặp trên cùng mẫu bootstrap (Δ = bản − UNG_VIEN, cùng nền; TB3 so TB3):\n")
    print("| bản | nền | vi: Δ TB ± sd, P(Δ > 0) | en: Δ TB ± sd, P(Δ > 0) |\n|---|---|---|---|")
    for a in ARMS:
        if a == "UNG_VIEN":
            continue
        for s in SEEDS + ("TB3",):
            cell = []
            for lg in ("vi", "en"):
                d = BO[(c, a, s, lg)] - BO[(c, "UNG_VIEN", s, lg)]; cell.append(f"{d.mean():+.3f} ± {d.std():.3f}, {np.mean(d > 0):.2f}")
            print(f"| {a} | {s} | " + " | ".join(cell) + " |")
    print()
    print("Dao động GIỮA 3 nền (sd của 3 số điểm) so với sd bootstrap trong một nền:\n")
    for a in ARMS:
        for lg in ("vi", "en"):
            v = [bat(dac(OB[(a, s)], c)[1], tau(dac(OB[(a, s)], c)[0], REAL[lg]), lg)[0] for s in SEEDS]
            print(f"- {a} {lg}: 3 nền {' / '.join(f'{x:.3f}' for x in v)} (sd {np.std(v, ddof=1):.3f}); sd bootstrap TB {np.mean([BO[(c, a, s, lg)].std() for s in SEEDS]):.3f}; "
                  f"TB3 {bat(dac(OB[(a, 'TB3')], c)[1], tau(dac(OB[(a, 'TB3')], c)[0], REAL[lg]), lg)[0]:.3f}")
    print()
    print("Tệp thật đứng đầu (max-theo-tệp) và độ nhạy khi BỎ k tệp đầu (bản UNG_VIEN và W6, nền vft4v):\n")
    for a in ("UNG_VIEN", "W6"):
        mx, pk = dac(OB[(a, "vft4v")], c)
        for lg in ("vi", "en"):
            top = sorted(REAL[lg], key=lambda i: -mx[i])[:8]
            print(f"- **{a} {lg}** top 8: " + "; ".join(f"{mx[i]:.3f} {items[i]['meta'].get('source')} {len(OB[(a, 'vft4v')][i]) * 0.02:.0f}s f{FOLD[i]}" for i in top))
            sen = []
            for k in (0, 1, 2, 3, 5):
                rl = [i for i in REAL[lg] if i not in top[:k]]; sen.append(f"bỏ {k}: {bat(pk, tau(mx, rl), lg)[0]:.3f}")
            print("  - bắt " + " | ".join(sen))
    print()
    print("Trùng nhau của top-10 tệp thật giữa các nền / các bản:\n")
    for lg in ("vi", "en"):
        T = {(a, s): set(sorted(REAL[lg], key=lambda i: -dac(OB[(a, s)], c)[0][i])[:10]) for a in ("UNG_VIEN", "W6") for s in SEEDS}
        print(f"- {lg}: UNG_VIEN vft4v∩vft4vs1 {len(T[('UNG_VIEN', 'vft4v')] & T[('UNG_VIEN', 'vft4vs1')])}/10, vft4v∩vft4vs2 {len(T[('UNG_VIEN', 'vft4v')] & T[('UNG_VIEN', 'vft4vs2')])}/10; "
              f"UNG_VIEN∩W6 (vft4v) {len(T[('UNG_VIEN', 'vft4v')] & T[('W6', 'vft4v')])}/10; chung cả 6: {len(set.intersection(*T.values()))}/10")
    print()
print("## Độ dài tệp và max-theo-tệp (tệp thật, UNG_VIEN vft4v)\n")
for c in (0, 1):
    for lg in ("vi", "en"):
        mx = dac(OB[("UNG_VIEN", "vft4v")], c)[0]; L = np.array([len(OB[("UNG_VIEN", "vft4v")][i]) for i in REAL[lg]]); v = np.array([mx[i] for i in REAL[lg]])
        from scipy.stats import spearmanr
        print(f"- cột {c} {lg}: Spearman(độ dài, max) {spearmanr(L, v)[0]:+.3f}; độ dài TB top-10 {L[np.argsort(-v)[:10]].mean() * 0.02:.1f} s so với toàn bộ {L.mean() * 0.02:.1f} s")
