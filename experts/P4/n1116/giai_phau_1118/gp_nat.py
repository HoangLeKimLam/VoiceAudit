# -*- coding: utf-8 -*-
"""giai_phau_1118: GIAI PHAU tung thao tac / tung dong tren natvi / naten, THUOC CUOI (higher + tach xoa), giai ma A2X @ 0,5 %
(y het tc.py / wx.do_bound; ghep logic tu mep_ghep/gp.py va ssl_ghep/giai_phau.py — chep, khong sua ban goc).

  thu  --bound B   -> cache/n1118_giai_phau/nat_<B>.pkl: {"xoa": [...], "ghep": [...], "dong": [...], "chi": {lg: 7a/7b/10g/10x}}
       moi thao tac xoa: nhom (ok / lech_xoa / nham_loai / tep_04 / vuot_tau_khong_dong / duoi_tau / khong_ung_vien), z = max cot 1
       +-0,5 s / tau xoa, raw max, kind, nguon, nguoi, fold, n_words, fade, dur tep, so dong cung khuc 14 s (tran 2 dong / khuc).
       moi dong xoa: tp / fp + nhom fp (tep that / mep ghep / gan moi xoa / tep 02 / giong may / khac).
       moi thao tac ghep: nhom k07_req10.loai (ok / lech_* / nham_loai / mat_dong / z*), zs / zt (max cot 0 quanh mep / tau ghep).
  nang             -> cache/n1118_giai_phau/nang_luong.pkl: {id: [(joint, dB tai moi - trung vi dB tep)]} cho moi tep natvi / naten co xoa
  selftest         -> kiem ham thuan (f1, tran)
Chi doc OOF / bound da co, khong hoc, khong cham lai mo hinh."""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1118_giai_phau")
DT, TOL, UNG = 0.02, 0.5, 0.02


def f1(tp: float, fp: float, nr: float, hr: float) -> float:
    """F1 nhu req_check: P = tp / (tp + fp) (dong), R = hr / nr (thao tac)."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = hr / nr if nr else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def tran(tp: float, fp: float, nr: float, hr: float, them_bat: float = 0, bot_fp: float = 0) -> float:
    """F1 neu bat them `them_bat` thao tac (moi cai 1 dong dung, khong them fp) va / hoac bo `bot_fp` dong fp."""
    return f1(tp + them_bat, max(0.0, fp - bot_fp), nr, hr + them_bat)


def _win(a: np.ndarray, t: float, w: float = TOL) -> float:
    return float(a[max(0, int((t - w) / DT)):int((t + w) / DT) + 1].max(initial=0.0))


def thu(bound: str) -> str:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    from experts.P4 import giai_ma_hoc as GH
    from experts.P4.do_dinh_vi import _edits03, _same
    from experts.P4.n1011.k07_req10.req10 import loai
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    F9.PHAN_VI, F.TACH_XOA = "higher", True                               # thuoc cuoi
    ctx = F9.Ctx9(bound, bound, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    nhom = {}
    for i in ctx.ids:
        st = ctx.items[i]["set"]
        nhom[i] = "en" if st == "v6naten" else ("vi_vss" if src[i] == "vss" else "vi") if st == "v6natvi" else None
    u = wx.giai_ma("A2X", KCD.Q2)
    try:
        R = {r["id"]: r for r in ctx.records(0.005, 0.005, 0.0025, 0.0)}
    finally:
        u()
    t5 = GH._thr(ctx, 0.005)
    X, G, DG, CHI = [], [], [], {}
    for lg in ("vi", "en", "vi_vss"):
        rs = [R[i] for i in ctx.ids if nhom[i] == lg]
        c = KCD._chi(rs); c.pop("per", None); CHI[lg] = c
    for i in ctx.ids:
        lg = nhom[i]
        if lg is None:
            continue
        r = R[i]
        if RC.constraint_reasons(r) is not None:
            continue
        it = ctx.items[i]; P = ctx.PB[i]; tg, tx = ctx.t(t5[0], i), ctx.t(t5[1], i); dur = len(P) * DT
        rows = RC.live_rows(r); Xr, Gr = _same(rows, "xoa"), _same(rows, "ghep")
        ed = _edits03(r); base = dict(id=i, lg=lg, kind=it["kind"], fold=ctx.fold[i], src=src[i], person=str(it["meta"].get("person")),
                                      dfile=dur, tg=tg, tx=tx, final=r["final"], expected=r["expected"])
        cats = loai(r, P, tg, tx)
        for (e, ty), (_, cl) in zip(ed, cats):
            if ty == "ghep":
                s, t = float(e["start"]), float(e["end"])
                hit = [x for x in Gr if RC.seg_match(e, x, ty)]
                es = et = np.nan; via = ""
                if hit:
                    x = min(hit, key=lambda x: max(abs(x["start"] - s), abs(x["end"] - t)))
                    es, et, via = x["start"] - s, x["end"] - t, str(x.get("via")) + ("_cap" if x.get("cap") else "")
                G.append(dict(base, cat=cl, s=s, t=t, dur=t - s, zs=_win(P[:, 0], s) / tg, zt=_win(P[:, 0], t) / tg,
                              rs=_win(P[:, 0], s), rt=_win(P[:, 0], t), es=es, et=et, via=via, nrow=len(Gr)))
                continue
            j = RC.joint_of(e); raw = _win(P[:, 1], j); z = raw / tx
            dx = min([RC.joint_dist(j, x) for x in Xr], default=np.inf); dg = min([RC.joint_dist(j, x) for x in Gr], default=np.inf)
            k14 = int(j // 14.0); nk = sum(int(((x["start"] + x["end"]) / 2) // 14.0) == k14 for x in rows if RC.is_segment(x))
            if dx <= TOL:
                g = "ok"
            elif r["final"] == "04":
                g = "tep_04"                                              # 04 do phan tich: dong bi bo
            elif dg <= TOL:
                g = "nham_loai"
            elif dx <= 1.5:
                g = "lech_xoa"
            elif z >= 1:
                g = "vuot_tau_khong_dong"
            elif raw >= UNG:
                g = "duoi_tau"
            else:
                g = "khong_ung_vien"
            X.append(dict(base, cat=g, cat07=cl, joint=j, z=z, raw=raw, z0=_win(P[:, 0], j) / tg, dx=dx, dg=dg, nk=nk,
                          n_words=int(e.get("n_words") or 0), fade=float(e.get("fade_ms") or 0), nchar=len(str(e.get("deleted") or ""))))
        # dong xoa: tp / fp
        xe = [e for e, ty in ed if ty == "xoa"]; ge = [e for e, ty in ed if ty == "ghep"]
        l2 = [str(v) for v in it["meta"].get("level2", [])]
        for x in Xr:
            if any(RC.seg_match(e, x, "xoa") for e in xe):
                g = "tp"
            elif r["expected"] == "01":
                g = "fp_tep_that"
            elif any(min(RC.joint_dist(float(e["start"]), x), RC.joint_dist(float(e["end"]), x)) <= TOL for e in ge):
                g = "fp_mep_ghep"
            elif any(RC.joint_dist(RC.joint_of(e), x) <= 1.5 for e in xe):
                g = "fp_gan_moi_xoa"
            elif any(v.startswith("02") for v in l2):
                g = "fp_tep_02"
            elif any("may" in v for v in l2):
                g = "fp_giong_may"
            else:
                g = "fp_khac"
            m = (x["start"] + x["end"]) / 2
            DG.append(dict(base, cat=g, t=m, margin=float(x.get("margin", np.nan)), z=_win(P[:, 1], m, 0.05) / tx, l2=l2))
    out = dict(xoa=X, ghep=G, dong=DG, chi=CHI, bound=bound)
    os.makedirs(CD, exist_ok=True)
    p = os.path.join(CD, f"nat_{bound}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    for lg in ("vi", "en"):
        xs = [o for o in X if o["lg"] == lg]; ds = [o for o in DG if o["lg"] == lg]
        tp = sum(o["cat"] == "tp" for o in ds); fp = len(ds) - tp; hr = sum(o["cat"] == "ok" for o in xs)
        print(f"{bound} {lg}: 7b tinh lai {f1(tp, fp, len(xs), hr):.4f} (chi {CHI[lg]['7b']:.4f}), 10x {hr / len(xs):.4f} (chi {CHI[lg]['10x']:.4f}), "
              f"10g chi {CHI[lg]['10g']:.4f}", flush=True)
    return p


def nang() -> str:
    """dB (RMS 20 ms) trung binh +-40 ms quanh moi xoa - trung vi dB khung co tieng (> trung vi - 30 dB) cua tep."""
    import soundfile as sf
    from experts.P4 import common as C
    items = C.items_nat(sets=C.NAT); out = {}
    for i, it in items.items():
        if it["cfg"] != "goc" or not it.get("wav"):
            continue
        js = [float(e["joint"]) for e in it["meta"].get("edits", []) if e.get("sub") == "cat_bo" and e.get("joint") is not None]
        if not js:
            continue
        y, sr = sf.read(it["wav"], dtype="float32", always_2d=True); y = y.mean(1); h = int(sr * DT)
        n = len(y) // h
        db = 10 * np.log10((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-10)
        med = float(np.median(db))
        out[i] = [(j, float(db[max(0, int(j / DT) - 2):int(j / DT) + 3].mean()) - med) for j in js]
    p = os.path.join(CD, "nang_luong.pkl"); os.makedirs(CD, exist_ok=True); pickle.dump(out, open(p, "wb"))
    print(f"nang: {len(out)} tep -> {p}")
    return p


def selftest() -> None:
    assert abs(f1(5, 5, 10, 5) - 0.5) < 1e-12
    assert f1(0, 3, 10, 0) == 0.0
    assert abs(tran(5, 5, 10, 5, them_bat=5) - 2 * (10 / 15) * 1 / (10 / 15 + 1)) < 1e-12
    assert abs(tran(5, 5, 10, 5, bot_fp=5) - 2 * 1 * 0.5 / 1.5) < 1e-12
    a = np.zeros(100); a[50] = 0.7
    assert _win(a, 1.0) == 0.7 and _win(a, 0.3) == 0.0
    print("selftest ok")


def main() -> None:
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("thu"); s.add_argument("--bound", nargs="+", required=True)
    sp.add_parser("nang"); sp.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "thu":
        import functools
        from v6.boundary import detect as D
        D.load_items = functools.lru_cache(maxsize=None)(D.load_items)    # ponytail: nap items mot lan cho nhieu bound (NAS stat 5 ms / tep)
        for b in a.bound:
            thu(b)
    elif a.cmd == "nang":
        nang()
    else:
        selftest()


if __name__ == "__main__":
    main()
