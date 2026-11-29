# -*- coding: utf-8 -*-
"""giai_phau_1118: bang tu cache/n1118_giai_phau/{nat_*, tt_*, nang_luong}.pkl -> markdown (in ra stdout, de chep vao GIAI_PHAU_1118.md).
  python experts/P4/n1116/giai_phau_1118/bang.py nat  --ung gt_p4_ge_fbgme3f3_{s}_ns005 --ref gt_p4_tr3_{s}_ns005
  python experts/P4/n1116/giai_phau_1118/bang.py tt   --bo p4_xoakhop_mophong ..."""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gp_nat import CD, f1, tran  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
NX = ("ok", "khong_ung_vien", "duoi_tau", "vuot_tau_khong_dong", "lech_xoa", "nham_loai", "tep_04")
NF = ("fp_tep_that", "fp_mep_ghep", "fp_gan_moi_xoa", "fp_tep_02", "fp_giong_may", "fp_khac")
NG = ("ok", "z0_025", "z025_05", "z05_1", "mat_dong", "nham_loai", "lech_hep", "lech_rong", "lech_hai_cho", "c04")
DICH = {"7b": 0.65, "10": 0.78}


def nap(b: str) -> dict:
    return pickle.load(open(os.path.join(CD, f"nat_{b}.pkl"), "rb"))


def _dem(d: dict, lg: str) -> tuple:
    X = [o for o in d["xoa"] if o["lg"] == lg]; Dg = [o for o in d["dong"] if o["lg"] == lg]
    tp = sum(o["cat"] == "tp" for o in Dg); fp = len(Dg) - tp; hr = sum(o["cat"] == "ok" for o in X)
    return X, Dg, tp, fp, len(X), hr


def p(x, n) -> str:
    return f"{x / n:.1%}" if n else "-"


def bang_7b(pat: str, ref: str) -> list:
    L = []
    for lg in ("vi", "en"):
        L += [f"#### 7b {lg} — ứng viên (TB 3 seed; trong ngoặc: TR3 cùng seed)", "",
              "| | n / tỉ lệ | % phần thiếu (của miss hoặc fp) | 7b nếu sửa HẾT nhóm (Δ) | lấp % khoảng tới 0,65 |", "|---|---|---|---|---|"]
        acc = collections.defaultdict(list)
        for s in SEEDS:
            d = nap(pat.format(s=s)); X, Dg, tp, fp, nr, hr = _dem(d, lg); F = f1(tp, fp, nr, hr)
            acc["F"].append(F); acc["P"].append(tp / max(tp + fp, 1)); acc["R"].append(hr / nr); acc["nr"].append(nr); acc["fp"].append(fp); acc["tp"].append(tp)
            miss = nr - hr
            for g in NX[1:]:
                n = sum(o["cat"] == g for o in X); acc[g].append((n, n / max(miss, 1), tran(tp, fp, nr, hr, them_bat=n) - F))
            for g in NF:
                n = sum(o["cat"] == g for o in Dg); acc[g].append((n, n / max(fp, 1), tran(tp, fp, nr, hr, bot_fp=n) - F))
            acc["Pmax"].append(tran(tp, fp, nr, hr, bot_fp=fp) - F); acc["Rmax"].append(tran(tp, fp, nr, hr, them_bat=miss) - F)
            r = nap(ref.format(s=s)); Xr, Dr, tpr, fpr, nrr, hrr = _dem(r, lg); acc["Fr"].append(f1(tpr, fpr, nrr, hrr))
            acc["Rr"].append(hrr / nrr); acc["Pr"].append(tpr / max(tpr + fpr, 1))
            for g in NX[1:]:
                acc["r" + g].append(sum(o["cat"] == g for o in Xr) / max(nrr - hrr, 1))
            for g in NF:
                acc["r" + g].append(sum(o["cat"] == g for o in Dr) / max(fpr, 1))
        F = np.mean(acc["F"]); gap = DICH["7b"] - F
        L.append(f"| **7b** (F1) | **{F:.3f}** ({np.mean(acc['Fr']):.3f}) · P {np.mean(acc['P']):.3f} ({np.mean(acc['Pr']):.3f}) · R {np.mean(acc['R']):.3f} ({np.mean(acc['Rr']):.3f}) "
                 f"· {np.mean(acc['nr']):.0f} mối · {np.mean(acc['tp']) + np.mean(acc['fp']):.0f} dòng xoá | | | |")
        L.append(f"| *R = 1 (bắt hết, giữ fp)* | | | +{np.mean(acc['Rmax']):.3f} | {np.mean(acc['Rmax']) / gap:.0%} |")
        L.append(f"| *P = 1 (bỏ hết fp)* | | | +{np.mean(acc['Pmax']):.3f} | {np.mean(acc['Pmax']) / gap:.0%} |")
        for g in NX[1:] + NF:
            v = np.array(acc[g]); n, sh, dF = v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()
            if n == 0:
                continue
            L.append(f"| {'miss' if g in NX else 'fp'}: {g} | {n:.1f} | {sh:.1%} ({np.mean(acc['r' + g]):.1%}) | {dF:+.3f} | {dF / gap:.0%} |")
        L.append("")
    return L


def bang_xoa_lat(pat: str, ref: str, lg: str, nang: dict) -> list:
    """Theo lat (muc sua, so tu, fade, vi tri nang luong, nguon, fold): n, R ung vien (TR3), % khong ung vien / duoi tau / vuot tau / lech+nham."""
    rows = []
    for s in SEEDS:
        for tag, b in (("u", pat), ("r", ref)):
            for o in nap(b.format(s=s))["xoa"]:
                if o["lg"] != lg:
                    continue
                e = dict(o, tag=tag, seed=s)
                db = [x for j, x in nang.get(o["id"], []) if abs(j - o["joint"]) < 1e-3]
                e["db"] = db[0] if db else np.nan
                rows.append(e)

    def lat(o):
        k = o["kind"]; nw = o["n_words"]; db = o["db"]
        return {"mức": "ky" if k.endswith("_ky") else "vung" if k.endswith("_vung") else "da_*" if k.startswith("da_") else "thuong",
                "số từ xoá": "1" if nw <= 1 else "2–3" if nw <= 3 else "4–6" if nw <= 6 else "≥ 7",
                "fade ms": "0" if o["fade"] == 0 else "5" if o["fade"] <= 5 else "20" if o["fade"] <= 20 else "30–50",
                "dB tại mối − trung vị tệp": "n/a" if np.isnan(db) else "< −20 (lặng)" if db < -20 else "−20…−10" if db < -10 else "−10…0" if db < 0 else "≥ 0 (giữa lời)",
                "nguồn": o["src"], "fold": str(o["fold"])}
    L = []
    for ax in ("mức", "số từ xoá", "fade ms", "dB tại mối − trung vị tệp", "nguồn", "fold"):
        g = collections.defaultdict(list)
        for o in rows:
            g[(lat(o)[ax], o["tag"])].append(o)
        L += [f"| {ax} | n mối | R ứng viên (TR3) | không ứng viên | dưới τ | vượt τ không dòng | lệch / nhầm loại / 04 |", "|---|---|---|---|---|---|---|"]
        for v in sorted({k[0] for k in g}):
            u, r = g[(v, "u")], g[(v, "r")]
            if not u:
                continue
            n = len(u)
            c = collections.Counter(o["cat"] for o in u)
            L.append(f"| {v} | {n / 3:.0f} | {c['ok'] / n:.2f} ({sum(o['cat'] == 'ok' for o in r) / max(len(r), 1):.2f}) | {p(c['khong_ung_vien'], n)} | {p(c['duoi_tau'], n)} | "
                     f"{p(c['vuot_tau_khong_dong'], n)} | {p(c['lech_xoa'] + c['nham_loai'] + c['tep_04'], n)} |")
        L.append("")
    # nguoi noi: do tap trung
    u = [o for o in rows if o["tag"] == "u" and o["seed"] == "vft4v"]
    per = collections.defaultdict(list)
    for o in u:
        per[o["person"]].append(o["cat"] == "ok")
    ns = np.array([len(v) for v in per.values()]); ks = np.array([sum(v) for v in per.values()]); Rm = ks.sum() / ns.sum()
    var_obs = np.sum((ks - ns * Rm) ** 2); var_bin = np.sum(ns * Rm * (1 - Rm))
    miss = ns - ks; o_ = np.argsort(-miss); top = o_[: max(1, len(o_) // 5)]
    L.append(f"Người nói (seed vft4v): {len(ns)} người, R {Rm:.3f}; tỉ lệ phương sai quan sát / nhị thức = {var_obs / var_bin:.2f} (≈ 1 = không tập trung); "
             f"20 % người nhiều miss nhất giữ {miss[top].sum() / miss.sum():.0%} miss (và {ns[top].sum() / ns.sum():.0%} số mối); người R = 0: {(ks == 0).sum()} / {len(ns)}.")
    L.append("")
    return L


def bang_chuyen(pat: str, ref: str, lg: str, key: str, cats: tuple) -> list:
    """Ma tran chuyen nhom TR3 -> ung vien tren CUNG thao tac (id, moc), cong 3 seed."""
    M = collections.Counter()
    for s in SEEDS:
        u, r = nap(pat.format(s=s)), nap(ref.format(s=s))
        k = (lambda o: (o["id"], round(o["joint"], 3))) if key == "xoa" else (lambda o: (o["id"], round(o["s"], 3), round(o["t"], 3)))
        ru = {k(o): o["cat"] for o in r[key] if o["lg"] == lg}
        for o in u[key]:
            if o["lg"] == lg and k(o) in ru:
                M[(ru[k(o)], o["cat"])] += 1
    cs = [c for c in cats if any(M[(c, x)] or M[(x, c)] for x in cats)]
    L = ["| TR3 \\ ứng viên | " + " | ".join(cs) + " | tổng |", "|---|" + "---|" * (len(cs) + 1)]
    for a in cs:
        L.append(f"| {a} | " + " | ".join(str(M[(a, b)]) for b in cs) + f" | {sum(M[(a, b)] for b in cs)} |")
    return L + [""]


def bang_10g(pat: str, ref: str) -> list:
    L = ["| nhóm (vi, % thao tác ghép) | " + " | ".join(f"TR3 {s}" for s in SEEDS) + " | " + " | ".join(f"FBGM3 {s}" for s in SEEDS) + " | 10g nếu sửa hết (ứng viên TB) |",
         "|---|" + "---|" * 7]
    D = {}
    for s in SEEDS:
        for tag, b in (("r", ref), ("u", pat)):
            G = [o for o in nap(b.format(s=s))["ghep"] if o["lg"] == "vi" and o["cat"] != "c04"]
            D[(tag, s)] = collections.Counter(o["cat"] for o in G), len(G)
    for c in NG[:-1]:
        v = [D[(t, s)][0][c] / D[(t, s)][1] for t in ("r", "u") for s in SEEDS]
        if max(v) == 0:
            continue
        base = np.mean([D[("u", s)][0]["ok"] / D[("u", s)][1] for s in SEEDS])
        L.append(f"| {c} | " + " | ".join(f"{x:.1%}" for x in v) + f" | {'—' if c == 'ok' else f'{base + np.mean(v[3:]):.3f}'} |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--ung", default="gt_p4_ge_fbgme3f3_{s}_ns005")
    ap.add_argument("--ref", default="gt_p4_tr3_{s}_ns005"); ap.add_argument("--bo", nargs="*", default=[]); a = ap.parse_args()
    if a.cmd == "tt":
        print("\n".join(bang_tt(a.bo))); return
    nang = pickle.load(open(os.path.join(CD, "nang_luong.pkl"), "rb")) if os.path.exists(os.path.join(CD, "nang_luong.pkl")) else {}
    L = bang_7b(a.ung, a.ref)
    for lg in ("vi", "en"):
        L += [f"#### Lát cắt mối xoá {lg} (3 seed gộp; n = TB mỗi seed)", ""] + bang_xoa_lat(a.ung, a.ref, lg, nang)
        L += [f"#### Chuyển nhóm mối xoá {lg}: TR3 → ứng viên (cộng 3 seed)", ""] + bang_chuyen(a.ung, a.ref, lg, "xoa", NX)
    L += ["#### 10g vi theo nhóm", ""] + bang_10g(a.ung, a.ref)
    L += ["#### Chuyển nhóm thao tác ghép vi: TR3 → ứng viên (cộng 3 seed)", ""] + bang_chuyen(a.ung, a.ref, "vi", "ghep", NG)
    print("\n".join(L))



def bang_tt(bos: list) -> list:
    """Bo thuc te (ban FBG_FTBE, tau bo VSS): nhom ton that theo (bo, dieu kien, ngon ngu, thao tac) + vu oan tep that theo kenh."""
    L = ["| bộ : điều kiện | lg | op | n | bắt | không ứng viên (< 0,02) | dưới τ | một mép ≥ τ (ghép) | vượt τ không dòng | z trung vị | |lệch đỉnh| trung vị (xoá, s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    V = ["| bộ : điều kiện | lg | tệp thật | báo | chỉ ghép | chỉ xoá | cả hai | max z cột 0 ≥ 1 | max z cột 1 ≥ 1 |", "|---|---|---|---|---|---|---|---|---|"]
    for bo in bos:
        f = os.path.join(CD, f"tt_{bo}.pkl")
        if not os.path.exists(f):
            continue
        d = pickle.load(open(f, "rb"))
        g = collections.defaultdict(list)
        for o in d["op"]:
            g[(o["cond"], o["lang"], o["op"])].append(o)
        for (c, lg, op), v in sorted(g.items()):
            n = len(v); k = collections.Counter(o["cat"] for o in v)
            z = np.median([o["z"] if op == "xoa" else max(o["zs"], o["zt"]) for o in v])
            le = np.median([abs(o["lech"]) for o in v if o["raw"] >= 0.02]) if op == "xoa" and any(o["raw"] >= 0.02 for o in v) else np.nan
            L.append(f"| {bo.replace('p4_', '')}{'' if c == 'x' else ' : ' + c} | {lg} | {op} | {n} | {p(k['ok'], n)} | {p(k['khong_ung_vien'], n)} | {p(k['duoi_tau'], n)} | "
                     f"{p(k['mot_mep'], n) if op != 'xoa' else '—'} | {p(k['vuot_tau_khong_dong'], n)} | {z:.2f} | {'—' if np.isnan(le) else f'{le:.2f}'} |")
        h = collections.defaultdict(list)
        for t in d["tep"]:
            if t["real"]:
                h[(t["cond"], t["lang"])].append(t)
        for (c, lg), v in sorted(h.items()):
            n = len(v); b = [t for t in v if t["bao"]]
            gg = sum(t["loai"] == ["ghep"] for t in b); xx = sum(t["loai"] == ["xoa"] for t in b)
            V.append(f"| {bo.replace('p4_', '')}{'' if c == 'x' else ' : ' + c} | {lg} | {n} | {len(b)} ({p(len(b), n)}) | {gg} | {xx} | {len(b) - gg - xx} | "
                     f"{sum(t['z0'] >= 1 for t in v)} | {sum(t['z1'] >= 1 for t in v)} |")
    return L + [""] + V + [""]


if __name__ == "__main__":
    main()
