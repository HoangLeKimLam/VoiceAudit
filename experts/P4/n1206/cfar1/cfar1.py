# -*- coding: utf-8 -*-
"""06/12 luong CFAR1 «chuan hoa cot xoa theo muc nen cua chinh tep» (lanes/P4/moi_0612/BAO_CFAR1.md). CHAY TRONG CAY VA_i8du (job chep file vao cay).
Chong H6 (h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft, FT_TAG _w6b2m3 -> h6w6b2m3_<s>), khung h6() chep tu d1s.py. Moi tep: l = logit H6 (float64) cua
cac dinh cot1 viet lai; b = trung vi l sau khi bo dinh cao nhat va moi dinh trong +-1 s; < 3 dinh -> khong tru. c = trung vi b tep THAT (khong VSS)
cung ngon ngu cac fold khac. add[k] -= max(0, b - c) cho moi dinh cua tep, roi cot1 nhu cu. Khong hoc.
  dinh_gia  -> kiem tai lap (d = 0 trung h6w6b2m3) + phan phoi b - c + dem tho moi xoa bat (nguong tep that hang 3) + cong dinh gia;
               QUA -> oof/h6w6b2m3cf_<s>.pkl + cache/n1206_cfar1/QUA
  a1r --s S -> A1R hoc lai tren gt_p4_w6b2m3cf_<S>_ns005 + gmh.do GOC / A1R -> cache/n1126_gmh/cfar1/
  bao       -> bang thuoc cuoi + cong G1-G4 (dat truoc)
  --nen day -> ban sua CFAR1D (BAO_CFAR1.md): b tu cuc dai dia phuong cua logit cham day FT (TB _w6b2, _w6b2_s1, _w6b2_s2, nhu dm.py cot), c tren tep that
               nhu dm.py; ten cfd / cfar1d / QUA_D. Mac dinh (ung) = ban khoa dau: b tu dinh ung vien H6 (suy bien: 1-2 dinh / tep)."""
from __future__ import annotations

import argparse
import ast
import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
os.environ.setdefault("FT_CD", os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8")); os.environ.setdefault("FT_TAG", "_w6b2m3")
sys.path[:0] = [KHO, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118")]
import h6ft8 as H  # noqa: E402

C, X0 = H.C, H.X0
S3, W1, W0 = H.SEEDS, 50, 25                                  # +-1 s, +-0,5 s (DT 0,02)
VIM, ENM = ("a2z", "x1x", "x1g", "ft"), "ft"
NEN, MQG = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005"
GM = os.path.join(KHO, "experts", "P4", "cache", "n1126_gmh"); CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_cfar1")
FT8, TAGS = os.path.join(CD, "day"), ("_w6b2", "_w6b2_s1", "_w6b2_s2")     # CD/day = lien ket toi kho goc cache/n1118_vong/ft8/day_ft* (job tao)
SUF, GMD, QUA = "cf", "cfar1", "QUA"                                         # --nen day -> cfd, cfar1d, QUA_D
RA = "gt_p4_w6b2m3{suf}_{s}_ns005"


def nap_day(tag: str) -> dict:
    """= experts/P4/n1122/day_tb/dm.nap_day."""
    p = os.path.join(FT8, f"day_ft{tag}_tatca.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    d = pickle.load(open(os.path.join(FT8, f"day_ft{tag}.pkl"), "rb")); d.update(pickle.load(open(os.path.join(FT8, f"day_ft{tag}_con.pkl"), "rb")))
    return d


def bm_day(ids) -> tuple[dict, dict]:
    """CFAR1D: b moi tep tu cuc dai dia phuong cua Lg (TB 3 lan hoc, float64); meta (vi?, fold, tep that tinh c) nhu dm.py cot."""
    D = [nap_day(t) for t in TAGS]; items = C.items_nat(); B, meta = {}, {}
    for i in ids:
        v = [np.asarray(d[i], np.float64) for d in D]; n = min(len(x) for x in v); Lg = np.mean([x[:n] for x in v], 0); P = X0.dinh(Lg, -np.inf)
        B[i] = nen_tep(Lg[P], P); it = items[i]; lg = it["meta"]["lang"] == "vi"
        meta[i] = (lg, int(it["fold"]), bool(it["real"] and not (lg and it["meta"].get("source") == "vss")))
    return B, meta


def khop(key, i, t):
    for d in (0, 1, -1, 2, -2):                                  # dung thu tu cua H.cot1
        k = key.get((i, int(t) + d))
        if k is not None:
            return k
    return None


def nen_tep(ls, ts) -> float:
    j = int(np.argmax(ls)); m = np.abs(ts - ts[j]) > W1
    return float(np.median(ls[m])) if m.sum() >= 3 else np.nan


def h6(s, tab, SRC, key, cf: bool, BM=None) -> tuple[dict, dict]:
    """= d1s.h6 (h6ft8 --vi a2z,x1x,x1g,ft --en --enm ft); cf -> tru max(0, b - c) vao add cua moi dinh tep. -> (out, info)."""
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_zw_{s}q.pkl"), "rb")); dep = pickle.load(open(os.path.join(C.OOF_DIR, f"q06i8d_{s}.pkl"), "rb"))
    gh = pickle.load(open(os.path.join(C.OOF_DIR, f"h32f3b_{s}.pkl"), "rb"))
    L = tab["vi"]; vids = set(tab["id"][L].tolist()); E = ~L; eids = set(tab["id"][E].tolist())
    pv = np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = X0.lg(pv); ref = tab["real"] & (pv >= X0.SAN) & L & ~tab["vss"]
    Z = np.nanmean([X0.z_theo_fold(SRC[k], lv, ref, tab["fold"]) for k in VIM], 0)
    pd_ = np.array([float(dep[i][t, 1]) if (i in dep and t < len(dep[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    ld = X0.lg(pd_); Ze = X0.z_theo_fold(SRC[ENM], ld, tab["real"] & (pd_ >= X0.SAN) & E, tab["fold"])
    add, ok, adde, oke = Z.copy(), ~np.isnan(Z), Ze.copy(), ~np.isnan(Ze)

    def vao(i):                                                  # (c0, add, ok) cua tep nhu h6ft8; None = cot 1 giu nguyen
        if i in vids and i in v:
            return np.asarray(v[i], np.float32)[:, 1].copy(), add, ok
        if i in eids:
            return np.asarray(dep[i], np.float32)[:, 1].copy(), adde, oke
        return None
    B = {}                                                       # luot 1: b moi tep (ban khoa: dinh ung vien H6)
    for i in ([] if BM else dep):
        x = vao(i)
        if x is None:
            continue
        c0, a_, o_ = x; ts, ls = [], []
        for t in X0.dinh(c0):
            k = khop(key, i, t)
            if k is not None and o_[k]:
                ts.append(int(t)); ls.append(X0.lg(np.array([c0[t]]))[0] + a_[k])
        B[i] = nen_tep(np.array(ls), np.array(ts)) if ls else np.nan
    f0 = {}
    for k, i in enumerate(tab["id"]):
        f0.setdefault(i, k)
    meta = {i: (bool(tab["vi"][k]), int(tab["fold"][k]), bool(tab["real"][k] and not tab["vss"][k])) for i, k in f0.items()}
    if BM:
        B, meta = BM
    Cc = {}
    for lg in (True, False):
        for f in range(5):
            r = [B[i] for i, (l_, f_, re) in meta.items() if re and l_ == lg and f_ != f and i in B and not np.isnan(B[i])]
            Cc[(lg, f)] = float(np.median(r))
    BC = {i: B[i] - Cc[meta[i][:2]] for i in B if i in meta and not np.isnan(B[i])}
    D = {i: max(0.0, x) for i, x in BC.items()} if cf else {}
    if D:
        sh = np.array([D.get(i, 0.0) for i in tab["id"]]); add -= sh; adde -= sh
    n = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0); ne = dict(n); out = {}
    for i, d in dep.items():
        P = np.asarray(d, np.float32)[:, :2].copy()
        if i in gh:
            G = np.asarray(gh[i], np.float32); m = min(len(P), len(G)); P[:m, 0] = G[:m, 0]
        if i in vids and i in v:
            c0 = np.asarray(v[i], np.float32)[:, 1].copy(); c = H.cot1(c0, X0.dinh(c0), i, key, add, ok, 0.0, n)
            m = min(len(P), len(c)); P[:m, 1] = c[:m]
        elif i in eids:
            c0 = P[:, 1].copy(); P[:, 1] = H.cot1(c0, X0.dinh(c0), i, key, adde, oke, 0.0, ne)
        out[i] = P
    return out, dict(n=n, ne=ne, B=B, C=Cc, BC=BC, D=D, meta=meta)


def nap():
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); SRC = H.nguon(tab)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    return tab, SRC, key


def moc_xoa(items, ids):
    """= d2e/diag.moc_xoa: {id: [khung joint cua thao tac xoa]} tep khong that."""
    out = {}
    for i in ids:
        if items[i]["real"]:
            continue
        e = items[i]["meta"].get("edits") or []
        for x in (ast.literal_eval(e) if isinstance(e, str) else e):
            if (str(x.get("op", "")).startswith("xoa") or x.get("sub") == "cat_bo") and x.get("joint") is not None:
                out.setdefault(i, []).append(int(round(x["joint"] / 0.02)))
    return out


def q(x) -> str:
    x = np.asarray(x, float)
    return "-" if not len(x) else f"{len(x)} | {np.percentile(x, 10):+.2f} / {np.median(x):+.2f} / {np.percentile(x, 90):+.2f} | {np.mean(x > 1):.1%} ({int((x > 1).sum())})"


def dinh_gia(a) -> None:
    from v6.boundary import fuse9 as F9, fusion as F
    F9.PHAN_VI, F.TACH_XOA = "higher", True
    tab, SRC, key = nap(); os.makedirs(CD, exist_ok=True); R, L, OUT = {}, [], {}
    BM = bm_day(sorted(set(tab["id"].tolist()) | set(pickle.load(open(os.path.join(C.OOF_DIR, "q06i8d_vft4v.pkl"), "rb"))))) if a.nen == "day" else None
    for s in S3:
        o0, i0 = h6(s, tab, SRC, key, False, BM); o1, i1 = h6(s, tab, SRC, key, True, BM)
        ref = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3_{s}.pkl"), "rb")); assert set(o0) == set(ref)
        dd = max(float(np.abs(np.asarray(o0[i], np.float16).astype(np.float32) - np.asarray(ref[i], np.float32)).max()) for i in ref)
        assert dd == 0.0, f"KHONG tai lap h6w6b2m3_{s}: {dd}"
        ctx = F9.Ctx9(NEN.format(s=s), NEN.format(s=s), "h2", F.NAT_SETS, drop_real_src=("vss",))
        col = {0: {i: np.asarray(o0[i][:, 1], np.float16).astype(np.float32) for i in ctx.ids if i in o0},
               1: {i: np.asarray(o1[i][:, 1], np.float16).astype(np.float32) for i in ctx.ids if i in o1}}
        mx = {v_: {i: (float(col[v_][i].max()) if i in col[v_] else float(ctx.mb[i][1])) for i in ctx.real} for v_ in (0, 1)}
        thb = ctx.th("b1", {i: ctx.mb[i][1] for i in ctx.real}, 0.005); th = {v_: ctx.th(f"cf{v_}", mx[v_], 0.005) for v_ in (0, 1)}
        src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
        sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"], "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
        cv, ce = (" ".join(f"{i0['C'][(lg, f)]:+.2f}" for f in range(5)) for lg in (True, False))
        L += [f"### {s}", "", f"Tái lập h6w6b2m3_{s} (d = 0): max |Δ| = {dd}. Số đỉnh: vi {i0['n']}, en {i0['ne']}. c theo fold: vi {cv} / en {ce}", ""]
        L += ["| lg | ngưỡng bound DU (5 fold) | ngưỡng trước (cột dựng lại) | ngưỡng sau | mốc | bắt trước | bắt sau | Δ | hoà ngưỡng trước / sau | tệp thật bị trừ (d > 0) | tệp có mốc xoá bị trừ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lg, ids in sets.items():
            M = moc_xoa(ctx.items, ids); n = 0; bat = {0: 0, 1: 0}; hoa = {0: 0, 1: 0}
            for i, fs in M.items():
                if i not in col[0]:
                    continue
                for f in fs:
                    for v_ in (0, 1):
                        x = col[v_][i]; lo, hi = max(0, f - W0), min(len(x), f + W0 + 1)
                        if lo >= hi:
                            continue
                        pk, tt = float(x[lo:hi].max()), ctx.t(th[v_], i); bat[v_] += pk >= tt; hoa[v_] += pk == tt; n += v_ == 0
            rl = [i for i in ctx.real if ctx.lang[i] == lg]; nd = sum(i1["D"].get(i, 0) > 0 for i in rl); md = sum(i1["D"].get(i, 0) > 0 for i in M)
            R[(s, lg)] = bat[1] - bat[0]
            L.append(f"| {lg} | {' / '.join(f'{thb[(lg, f)]:.4f}' for f in range(5))} | {' / '.join(f'{th[0][(lg, f)]:.4f}' for f in range(5))} | "
                     f"{' / '.join(f'{th[1][(lg, f)]:.4f}' for f in range(5))} | {n} | {bat[0]} | {bat[1]} | {bat[1] - bat[0]:+d} | {hoa[0] / max(n, 1):.1%} / {hoa[1] / max(n, 1):.1%} | "
                     f"{nd} / {len(rl)} | {md} / {len(M)} |")
        L += ["", "Phân phối b − c (logit; n | p10 / trung vị / p90 | tỉ lệ > 1):", "", "| lg | nhóm | n (b xác định) | p10 / p50 / p90 | > 1 logit |", "|---|---|---|---|---|"]
        for lg, ids in sets.items():
            rl = [i for i in ctx.real if ctx.lang[i] == lg]; top = sorted(rl, key=lambda i: -mx[0][i])[:10]; M = moc_xoa(ctx.items, ids)
            for nm, g in (("tệp thật (mọi)", rl), ("tệp thật top 10 cột xoá", top), ("tệp có mốc xoá", list(M))):
                L.append(f"| {lg} | {nm} | " + q([i1["BC"][i] for i in g if i in i1["BC"]]) + f" (không xác định {sum(i not in i1['BC'] for i in g)}) |")
            L += ["", f"Top 10 tệp thật {lg} (trước): max cột 1 trước → sau, b − c, hạng sau", ""]
            sau = sorted(rl, key=lambda i: -mx[1][i]); hs = {i: k + 1 for k, i in enumerate(sau)}
            for k, i in enumerate(top):
                bc = i1["BC"].get(i); L.append(f"- {k + 1}. `{i}` (fold {ctx.fold[i]}): {mx[0][i]:.4f} → {mx[1][i]:.4f}, b − c {'—' if bc is None else f'{bc:+.2f}'}, hạng sau {hs[i]}")
            L.append("")
        OUT[s] = o1; del ctx, col
    dv, de = np.mean([R[(s, "vi")] for s in S3]), np.mean([R[(s, "en")] for s in S3])
    ok = bool(dv >= 15 and de >= -5)
    L = [f"# Định giá {'CFAR1D (nền = điểm chấm dày FT)' if a.nen == 'day' else 'CFAR1 (nền = đỉnh ứng viên H6)'}", "",
         "## Cổng định giá (đặt sẵn): Δ mối xoá vi bắt TB 3 nền ≥ +15 VÀ Δ en TB 3 nền ≥ −5", "",
         *(f"- {lg}: " + " / ".join(f"{R[(s, lg)]:+d}" for s in S3) + f" → TB {np.mean([R[(s, lg)] for s in S3]):+.1f}" for lg in ("vi", "en")),
         f"- ⇒ **{'QUA' if ok else 'TRƯỢT'}**", ""] + L
    print("\n".join(L), flush=True)
    if ok:
        for s, o1 in OUT.items():
            print(f"h6w6b2m3{SUF}_{s} ->", C.save_oof(f"h6w6b2m3{SUF}_{s}", o1), flush=True)
        open(os.path.join(CD, QUA), "w").write("qua\n")


def a1r(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh"))
    import gmh
    from experts.P4 import giai_ma_hoc as GH
    gmh.bnd = lambda s: RA.format(suf=SUF, s=s); gmh.CD = os.path.join(GM, GMD)
    print("A1R ->", GH.hoc(RA.format(suf=SUF, s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["GOC", "A1R"]))


def bao(a) -> None:
    R = {"DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "CFAR1": [json.load(open(os.path.join(GM, GMD, f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda nm, lg, k: float(np.mean([r[lg][k] for r in R[nm]]))  # noqa: E731
    sm = lambda nm, lg, k: int(sum(r[lg][k] for r in R[nm]))  # noqa: E731
    L = ["## Thước cuối A2X + A1R (học lại trên bound của bản), TB 3 nền; vi = natvi (b) không VSS, en = naten", "",
         "| lg | chỉ số | DU | MULCQG_DU | CFAR1 | Δ vs DU | Δ vs MULCQG | CFAR1 theo nền |", "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g", "4"):
            L.append(f"| {lg} | {k} | {m('DU', lg, k):.4f} | {m('MULCQG_DU', lg, k):.4f} | {m('CFAR1', lg, k):.4f} | {m('CFAR1', lg, k) - m('DU', lg, k):+.4f} | "
                     f"{m('CFAR1', lg, k) - m('MULCQG_DU', lg, k):+.4f} | {' / '.join(f'{r[lg][k]:.3f}' for r in R['CFAR1'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {lg} | {k} (tổng 3 nền) | {sm('DU', lg, k)} | {sm('MULCQG_DU', lg, k)} | {sm('CFAR1', lg, k)} | {sm('CFAR1', lg, k) - sm('DU', lg, k):+d} | "
                     f"{sm('CFAR1', lg, k) - sm('MULCQG_DU', lg, k):+d} | {' / '.join(str(r[lg][k]) for r in R['CFAR1'])} |")
    vu = lambda nm, lg: sm(nm, lg, "vg") + sm(nm, lg, "v03")  # noqa: E731
    d = lambda lg, k: m("CFAR1", lg, k) - m("DU", lg, k)  # noqa: E731
    G = [("G1 tệp thật bị báo (vg + v03, tổng 3 nền) vi ≤ DU + 1 và en ≤ DU + 1", vu("CFAR1", "vi") <= vu("DU", "vi") + 1 and vu("CFAR1", "en") <= vu("DU", "en") + 1,
          f"vi {vu('DU', 'vi')} → {vu('CFAR1', 'vi')}; en {vu('DU', 'en')} → {vu('CFAR1', 'en')}"),
         ("G2 7b vi ≥ DU + 0,015", d("vi", "7b") >= 0.015, f"{m('DU', 'vi', '7b'):.4f} → {m('CFAR1', 'vi', '7b'):.4f} ({d('vi', '7b'):+.4f})"),
         ("G3 7b en và 10x en ≥ DU − 0,005", d("en", "7b") >= -0.005 and d("en", "10x") >= -0.005, f"7b en {d('en', '7b'):+.4f}; 10x en {d('en', '10x'):+.4f}"),
         ("G4 7a, 10g (vi và en) ≥ DU − 0,005", all(d(lg, k) >= -0.005 for lg in ("vi", "en") for k in ("7a", "10g")),
          "; ".join(f"{k} {lg} {d(lg, k):+.4f}" for lg in ("vi", "en") for k in ("7a", "10g")))]
    L += ["", "**Cổng nhận (đặt trước, BAO_CFAR1.md):**", ""] + [f"- {k}: {v} — {'QUA' if o else 'TRƯỢT'}" for k, o, v in G]
    L += ["", f"⇒ **CFAR1: {'QUA cả 4 cổng' if all(o for _, o, _ in G) else 'TRƯỢT'}**"]
    print("\n".join(L).replace("CFAR1", "CFAR1D" if SUF == "cfd" else "CFAR1"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dinh_gia", "a1r", "bao"]); ap.add_argument("--s", default="vft4v"); ap.add_argument("--nen", choices=["ung", "day"], default="ung")
    a = ap.parse_args()
    if a.nen == "day":
        SUF, GMD, QUA = "cfd", "cfar1d", "QUA_D"
    {"dinh_gia": dinh_gia, "a1r": a1r, "bao": bao}[a.cmd](a)
