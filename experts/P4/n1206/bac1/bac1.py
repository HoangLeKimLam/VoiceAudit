# -*- coding: utf-8 -*-
"""06/12 BAC1 (lanes/P4/moi_0612/BAO_BAC1.md): 7b / 7a / Req 10-11 phan P4 THEO BAC sua (vung / trung binh / ky / da) bang ham P0
(req_check.contrib / metrics, s5b.chi / p4, report_natural.by_concealment). Bac = kieu tep nhu report_natural: hau to _ky / _vung, con lai
= trung binh; da_* bao rieng.
  rec  --ten T [T ...]   (TRONG CAY VA_i8du) thuoc cuoi A2X + A1R (on_dinh.ghi_rec) -> cache/n1206_bac1/rec_<T>_<s>.pkl  {lg: [records]}
  bang --cd D --md M [--B 500]  bang theo bac + bootstrap «7b khong ky» vi (doc pkl, chay duoc o kho goc)"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"     # job sed -> cay
CAY = "/data/work/longvnm/local/VA_i8du"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
from v6.natural import req_check as RC  # noqa: E402

S3 = ("vft4v", "vft4vs1", "vft4vs2")
PAT = {"nen": "gt_p4_w6b2m3_{s}_ns005", "mulcqg": "gt_p4_w6b2m3mulcqg_{s}_ns005", "mulcqk": "gt_p4_w6b2m3mulcqk_{s}_ns005", "luc": "gt_p4_w6b2m3luc_{s}_ns005"}
GMH = {"nen": "", "mulcqg": "mulcqg/", "mulcqk": "mulcqk/", "luc": "luc/"}     # cache/n1126_gmh/<.>cuoi_A1R_<s>.json (kiem cheo)
BAC = ("vung", "tb", "ky", "da")
FADE = ("0", "≤5", "≤20", "30–50")


def bac(r: dict) -> str:
    k = r["kind"]
    if r["expected"] == "01":
        return "that"
    if k.startswith("da_"):
        return "da"
    if k.split("_")[0] not in ("ghep", "xoa", "nen", "giong") or k in ("nen_toan_cuc", "giong_toan_cuc"):
        return "khac"
    return "ky" if k.endswith("_ky") else "vung" if k.endswith("_vung") else "tb"


def fade(ms) -> str:
    f = float(ms or 0)
    return "0" if f == 0 else "≤5" if f <= 5 else "≤20" if f <= 20 else "30–50"


def p4s(r: dict) -> Counter:
    """= s5b.p4 cho MOT tep, tach ghep / xoa: k10g n10g k10x n10x s11 n11 (ham P0)."""
    c = Counter()
    rows = RC.live_rows(r); rt = [RC.row_type(x) for x in rows]
    for e in (r.get("_m") or {}).get("edits") or []:
        t = RC.edit_type(e)
        if t not in ("ghep", "xoa") or not RC.is_segment(e):
            continue
        same = [x for x, tt in zip(rows, rt) if tt == t and RC.is_segment(x)]
        q = "g" if t == "ghep" else "x"
        c["n10" + q] += 1; c["k10" + q] += any(RC.edge_ok(e, x, t) for x in same)
        if t == "ghep":
            ov = [v for v in (RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same) if v > 0]
            if ov:
                c["s11"] += max(ov); c["n11"] += 1
    return c


def f1(tp, fp, hr, nr):
    P = tp / (tp + fp) if tp + fp else 0.0; R = hr / nr if nr else float("nan")
    return 2 * P * R / (P + R) if P + R else 0.0, P, R


# ---------------- rec (trong cay) ----------------
def rec(a) -> None:
    import on_dinh as OD
    os.makedirs(CD0, exist_ok=True)
    for t in a.ten:
        for s in S3:
            b = PAT[t].format(s=s); p = os.path.join(CD0, f"rec_{t}_{s}.pkl")
            if os.path.exists(p):
                print("co roi", p, flush=True); continue
            if not os.path.exists(OD.za1(b)):
                print("THIEU A1R", OD.za1(b), flush=True); continue
            o = OD.ghi_rec(b, OD.za1(b))
            d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
            pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
            print(t, s, {lg: len(v) for lg, v in d.items()}, flush=True)


CD0 = os.path.join(KHO, "experts", "P4", "cache", "n1206_bac1")


# ---------------- bang ----------------
def mot_nen(rs: list) -> dict:
    """Moi so theo bac cho MOT nen, MOT ngon ngu."""
    import s5b
    sc = [r for r in rs if RC.constraint_reasons(r) is None]
    T = defaultdict(Counter); B = defaultdict(lambda: np.zeros(2))
    for r in sc:
        b = bac(r); c = RC.contrib(r)
        for k in ("tp_xoa", "fp_xoa", "nr_xoa", "hr_xoa", "tp_ghep", "fp_ghep", "nr_ghep", "hr_ghep"):
            T[b][k] += c[k]
        T[b].update(p4s(r)); T[b]["tep"] += 1
        rows = RC.live_rows(r)
        for e in (r.get("_m") or {}).get("edits") or []:
            if RC.edit_type(e) == "xoa" and RC.is_segment(e):
                hit = any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.seg_match(e, x, "xoa") for x in rows)
                src = str(r["_m"].get("source"))
                for key in ((b, fade(e.get("fade_ms")), src), (b, fade(e.get("fade_ms")), "*"), (b, "*", src), (b, "*", "*"), ("*", "*", "*")):
                    B[key] += (hit, 1)
    out = {"bac": {}, "bat": {"|".join(k): v.tolist() for k, v in B.items()}}
    tot = Counter()
    for b in T:
        tot.update(T[b])
    for typ in ("xoa", "ghep"):
        FP, NR = tot[f"fp_{typ}"], tot[f"nr_{typ}"]
        for b in list(BAC) + ["*"]:
            t = tot if b == "*" else T[b]
            if not t[f"nr_{typ}"]:
                continue
            fpb = FP if b == "*" else FP * t[f"nr_{typ}"] / NR
            F, P, R = f1(t[f"tp_{typ}"], fpb, t[f"hr_{typ}"], t[f"nr_{typ}"])
            out["bac"][f"{typ}|{b}"] = {"F1": F, "P": P, "R": R, "nr": t[f"nr_{typ}"], "hr": t[f"hr_{typ}"], "tp": t[f"tp_{typ}"], "fp_chia": fpb,
                                        "fp_trong_tep_bac": t[f"fp_{typ}"]}
        out[f"fp_{typ}_nguon"] = {b: T[b][f"fp_{typ}"] for b in T}
    for b in list(BAC) + ["*"]:
        t = tot if b == "*" else T[b]
        n10 = t["n10g"] + t["n10x"]
        out["bac"][f"req|{b}"] = {"10P4": (t["k10g"] + t["k10x"]) / n10 if n10 else float("nan"), "n10": n10,
                                  "10g": t["k10g"] / t["n10g"] if t["n10g"] else float("nan"), "n10g": t["n10g"],
                                  "10x": t["k10x"] / t["n10x"] if t["n10x"] else float("nan"), "n10x": t["n10x"],
                                  "11P4": t["s11"] / t["n11"] if t["n11"] else float("nan"), "n11": t["n11"]}
    noky = [r for r in rs if not r["kind"].endswith("_ky")]
    out["chi"] = {"gop": s5b.chi(rs), "khong_ky": s5b.chi(noky), "khong_xoa_ky": s5b.chi([r for r in rs if r["kind"] != "xoa_loi_ky"])}
    out["n_tep"] = {"gop": len(rs), "khong_ky": len(noky), "ky_xoa_cham": T["ky"]["nr_xoa"]}
    return out


def kcd_kiem(rs: list) -> dict:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    c = KCD._chi(rs); return {k: float(c[k]) for k in ("7a", "7b", "10g", "10x", "11g", "4")}


def p0_bac(rs: list) -> list:
    """Bang muc 8 cua report_natural (P0) chay nguyen ham by_concealment tren records cua lane (chi tep goc)."""
    from v6.natural.report_natural import Report
    R = Report.__new__(Report); R.L = []
    R.ins = [r for r in rs if not r["_m"].get("ngoai_pham_vi")]
    for r in R.ins:
        r["_g"] = r["_m"]["speaker"]
        if "correct" not in r:
            r["correct"] = r["final"] == r["expected"]
    R.by_concealment(); return R.L


def boot(XS: dict, real: np.ndarray, B: int, keys=("7b",)) -> dict:
    """XS {ten: [X seed]} cung chi muc; tep that / sua lay rieng, CUNG mau cho moi ten (cap). -> {ten: {k: (B,)}} = TB 3 nen."""
    rng = np.random.default_rng(0); ir, ie = np.where(real)[0], np.where(~real)[0]; n = len(real)
    W = np.zeros((B, n))
    for b in range(B):
        j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]; W[b] = np.bincount(j, minlength=n)
    out = {}
    for t, Xs in XS.items():
        v = []
        for S in (W @ X for X in Xs):
            d = RC.finish({k: S[:, i] for i, k in enumerate(RC.FEATS)})[0]; d["10P4"] = S[:, -2] / np.maximum(S[:, -1], 1); v.append(d)
        out[t] = {k: np.mean([x[k] for x in v], 0) for k in keys}
    return out


def X_of(rs: list) -> np.ndarray:
    """cot RC.FEATS + (k10, n10) phan P4 (ghep + xoa, = s5b.p4); tep Constraint = 0."""
    z = dict.fromkeys(RC.FEATS, 0.0); out = []
    for r in rs:
        if RC.constraint_reasons(r) is None:
            c, q = RC.contrib(r), p4s(r); out.append([c[k] for k in RC.FEATS] + [q["k10g"] + q["k10x"], q["n10g"] + q["n10x"]])
        else:
            out.append([0.0] * (len(RC.FEATS) + 2))
    return np.array(out, float)


def bang(a) -> None:
    J, L = {}, []
    have = {t: [s for s in S3 if os.path.exists(os.path.join(a.cd, f"rec_{t}_{s}.pkl"))] for t in PAT}
    ten = [t for t in PAT if len(have[t]) == 3]
    L.append(f"bound du 3 nen: {ten}; thieu: { {t: v for t, v in have.items() if len(v) < 3} }")
    D = {t: {s: pickle.load(open(os.path.join(a.cd, f"rec_{t}_{s}.pkl"), "rb")) for s in S3} for t in ten}
    for t in ten:                                           # cung tap id moi nen / bound
        for lg in ("vi", "en"):
            ids = [r["id"] for r in D[t][S3[0]][lg]]
            assert all([r["id"] for r in D[u][s][lg]] == ids for u in ten for s in S3), (t, lg)
    for t in ten:
        for lg in ("vi", "en"):
            J[f"{t}|{lg}"] = {s: mot_nen(D[t][s][lg]) for s in S3}
            J[f"{t}|{lg}"]["kcd"] = {s: kcd_kiem(D[t][s][lg]) for s in S3}
            gm = os.path.join(CAY, "experts", "P4", "cache", "n1126_gmh", GMH[t])
            J[f"{t}|{lg}"]["gmh"] = {s: (lambda p: json.load(open(p))[lg] if os.path.exists(p) else None)(os.path.join(gm, f"cuoi_A1R_{s}.json")) for s in S3}
            print(t, lg, "xong", flush=True)
        L += [f"\n### P0 report_natural.by_concealment — {t} vft4v vi (nguyen van)"] + p0_bac(D[t]["vft4v"]["vi"])
        L += [f"\n### P0 report_natural.by_concealment — {t} vft4v en (nguyen van)"] + p0_bac(D[t]["vft4v"]["en"])
    # bootstrap 7b khong ky vi (va gop de doi chieu build.py so)
    bt = [t for t in ("nen", "mulcqg") if t in ten]
    for lg in ("vi", "en") if bt else ():
        rs0 = D[bt[0]][S3[0]][lg]
        for nm, keep in (("khong_ky", lambda r: not r["kind"].endswith("_ky")), ("gop", lambda r: True)):
            m = np.array([keep(r) for r in rs0]); real = np.array([r["expected"] == "01" for r in rs0])[m]
            XS = {t: [X_of([r for r, k in zip(D[t][s][lg], m) if k]) for s in S3] for t in bt}
            bs = boot(XS, real, a.B, keys=("7b", "10P4"))
            for t in bt:
                for key, c in (("7b", 0.65), ("10P4", 0.78)):
                    x = bs[t][key]; tag = f"boot|{t}|{nm}" + ("" if (key, lg) == ("7b", "vi") else f"|{key}|{lg}")
                    J[tag] = {"q05": float(np.quantile(x, .05)), "q95": float(np.quantile(x, .95)), "p065": float(np.mean(x >= c)), "tb": float(x.mean())}
            if len(bt) == 2 and lg == "vi":
                d = bs["mulcqg"]["7b"] - bs["nen"]["7b"]; J[f"boot|delta|{nm}"] = {"q05": float(np.quantile(d, .05)), "q95": float(np.quantile(d, .95))}
    json.dump(J, open(a.md.replace(".md", ".json"), "w"), indent=1, ensure_ascii=False, default=float)
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


TENV = {"vung": "vụng", "tb": "trung bình", "ky": "kỹ", "da": "đa thao tác", "*": "gộp"}
BT = {"nen": "nền DU", "mulcqg": "MULCQG DU", "mulcqk": "A3K vi (mulcqk)", "luc": "LUC"}


def viet(a) -> None:
    """json cua bang -> cac bang gon (Markdown, so thap phan dau phay)."""
    J = json.load(open(a.md.replace(".md", ".json"), encoding="utf-8"))
    ten = [t for t in PAT if f"{t}|vi" in J]
    v = lambda x, d=4: "–" if x is None or x != x else f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    tb = lambda t, lg, f: float(np.mean([f(J[f"{t}|{lg}"][s]) for s in S3]))  # noqa: E731
    L = [f"bound: {', '.join(BT[t] for t in ten)}"]
    for lg in ("vi", "en"):
        x0 = J[f"nen|{lg}"]["vft4v"]["bac"]
        L += ["", f"### 7b {lg} theo bậc — cách (i) chia FP theo số mối, TB 3 nền", "",
              "| bậc | mối | " + " | ".join(f"{BT[t]} R | {BT[t]} F1" for t in ten) + " |", "|---|---|" + "---|---|" * len(ten)]
        for b in list(BAC) + ["*"]:
            k = f"xoa|{b}"
            L.append(f"| {TENV[b]} | {x0[k]['nr']:.0f} | " + " | ".join(f"{v(tb(t, lg, lambda d: d['bac'][k]['R']), 3)} | {v(tb(t, lg, lambda d: d['bac'][k]['F1']), 3)}" for t in ten) + " |")
        L += ["", f"### Chỉ tiêu {lg}: gộp vs «không kỹ» (bỏ mọi tệp `*_ky`), TB 3 nền", "",
              "| chỉ tiêu | cần | " + " | ".join(f"{BT[t]} gộp | {BT[t]} không kỹ" for t in ten) + " |", "|---|---|" + "---|---|" * len(ten)]
        for k, c in (("7b", "≥ 0,65"), ("7a", "≥ 0,80"), ("10P4", "≥ 0,78"), ("11P4", "≥ 0,80"), ("10", "≥ 0,78"), ("11", "≥ 0,80"), ("4", "≤ 3 %")):
            w = (lambda z: v(100 * z, 2) + " %") if k == "4" else v
            L.append(f"| {k} | {c} | " + " | ".join(f"{w(tb(t, lg, lambda d: d['chi']['gop'][k]))} | {w(tb(t, lg, lambda d: d['chi']['khong_ky'][k]))}" for t in ten) + " |")
        L.append(f"| 7b chỉ bỏ `xoa_loi_ky` (độ nhạy) | ≥ 0,65 | " + " | ".join(f"– | {v(tb(t, lg, lambda d: d['chi']['khong_xoa_ky']['7b']))}" for t in ten) + " |")
        L += ["", f"### 7a và Req 10 / 11 phần P4 {lg} theo bậc (7a cách i), TB 3 nền", ""]
        for t in ten:
            L += [f"{BT[t]}:", "", "| bậc | 7a F1 | 10P4 (n) | 10 ghép | 10 xoá | 11P4 |", "|---|---|---|---|---|---|"]
            for b in list(BAC) + ["*"]:
                r0 = J[f"{t}|{lg}"]["vft4v"]["bac"][f"req|{b}"]
                L.append(f"| {TENV[b]} | {v(tb(t, lg, lambda d: d['bac'][f'ghep|{b}']['F1']), 3)} | {v(tb(t, lg, lambda d: d['bac'][f'req|{b}']['10P4']), 3)} ({r0['n10']:.0f}) | "
                         f"{v(tb(t, lg, lambda d: d['bac'][f'req|{b}']['10g']), 3)} | {v(tb(t, lg, lambda d: d['bac'][f'req|{b}']['10x']), 3)} | {v(tb(t, lg, lambda d: d['bac'][f'req|{b}']['11P4']), 3)} |")
            L.append("")
        L += [f"### Bắt mối xoá {lg} theo bậc × fade × nguồn — bắt / mối, cộng 3 nền", "",
              "| bậc | fade ms | " + " | ".join(f"{BT[t]} celeb | {BT[t]} vox | {BT[t]} tổng" for t in ten) + " |", "|---|---|" + "---|---|---|" * len(ten)]
        def cel(t, key):
            h = sum(J[f"{t}|{lg}"][s]["bat"].get(key, [0, 0])[0] for s in S3); n = sum(J[f"{t}|{lg}"][s]["bat"].get(key, [0, 0])[1] for s in S3)
            return f"{100 * h / n:.0f} % ({n / 3:.0f})".replace(".", ",") if n else "–"
        for b in BAC:
            for f in FADE + ("*",):
                if f"{b}|{f}|*" not in J[f"nen|{lg}"]["vft4v"]["bat"]:
                    continue
                L.append(f"| {TENV[b]} | {'mọi' if f == '*' else f} | " + " | ".join(" | ".join(cel(t, f"{b}|{f}|{q}") for q in ("celeb", "vox", "*")) for t in ten) + " |")
        L.append(f"| gộp | mọi | " + " | ".join(f"– | – | {cel(t, '*|*|*')}" for t in ten) + " |")
        L += ["", f"FP dòng xoá {lg} theo nơi nằm (nền DU, TB 3 nền): " + ", ".join(f"{b} {tb('nen', lg, lambda d: d['fp_xoa_nguon'].get(b, 0)):.1f}" for b in ("that", "vung", "tb", "ky", "da", "khac"))]
    L += ["", "### Bootstrap «không kỹ» (500 lần, tệp thật / sửa lấy riêng, cùng mẫu cho 2 bound; ngưỡng 7b 0,65, 10P4 0,78)", "", "| bound, chỉ tiêu | tập | TB | KTC 90 % | P(đạt) |", "|---|---|---|---|---|"]
    for k, x in J.items():
        if k.startswith("boot|") and "delta" not in k:
            t, nm, *kl = k.split("|")[1:]
            L.append(f"| {BT[t]} {' '.join(kl) or '7b vi'} | {'không kỹ' if nm == 'khong_ky' else 'gộp'} | {v(x['tb'])} | [{v(x['q05'])}; {v(x['q95'])}] | {v(x['p065'], 2)} |")
    for nm in ("khong_ky", "gop"):
        if f"boot|delta|{nm}" in J:
            x = J[f"boot|delta|{nm}"]; L.append(f"| Δ MULCQG − nền | {nm} | | [{v(x['q05'])}; {v(x['q95'])}] | |")
    L += ["", "### Kiểm chéo gộp (vft4v / vft4vs1 / vft4vs2)", ""]
    for t in ten:
        for lg in ("vi", "en"):
            g, k_ = J[f"{t}|{lg}"]["gmh"], J[f"{t}|{lg}"]["kcd"]
            d = max((abs(g[s][q] - k_[s][q]) for s in S3 if g[s] for q in ("7a", "7b", "10g", "10x", "11g", "4")), default=float("nan"))
            L.append(f"- {BT[t]} {lg}: 7b " + " / ".join(v(k_[s]["7b"]) for s in S3) + f"; max |Δ| với cuoi_A1R json (7a 7b 10g 10x 11g 4) = {d:.2e}")
    s = "\n".join(L); open(a.md.replace(".md", "_gon.md"), "w", encoding="utf-8").write(s + "\n"); print(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["rec", "bang", "viet"]); ap.add_argument("--ten", nargs="+", default=["nen", "mulcqg"])
    ap.add_argument("--cd", default=CD0); ap.add_argument("--md"); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(); {"rec": rec, "bang": bang, "viet": viet}[a.cmd](a)
