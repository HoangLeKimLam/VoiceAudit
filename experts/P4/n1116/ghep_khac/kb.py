# -*- coding: utf-8 -*-
"""ghep_khac: Zipformer ghep hoc them cua so ghep-khac-ban-ghi / cat-giua-lang (KB) — OOF natvi + bo thu thuc te.
  en   --nen vft4vh_kb --tu h32kb_vft4v --ra h32kbe_vft4v --zd <thu muc zc> [--tags ,_s1,_s2] [--g 0.1]
         KBE: cot 0 en (sau W) them thanh vien Zipformer: add = 0,5 z(zf) (hang so theo fold tren ung vien tep THAT en cua fold khac,
         nhu thanh_vien.he_so), cong p >= g, dinh khop bang ung vien H32 +-1 / +-2 khung (nhu thanh_vien.gop). vi giu nguyen.
  tt   --bo B1,B2 --shard j --nshard m [--zip TR=<zc>:,_s1,_s2 KB=<zc>:]   (CPU, 1 luong)
         bo thu thuc te (tep ngoai natvi, diem nen da cham boi thuc_te/tt.py): tai dinh nen (vi: P[:,2] = verify truoc gop; en: P[:,0] = sau W)
         cham whisper A1 3 seed (vi) + Zipformer moi tag -> cache/n1116_ghep_khac/tt/<bo>_f{k}_s{j}of{m}.pkl
  bao  --ban TR1=TR::h32tr_vft4v KB1=KB::h32kb_vft4v KBE1=KB::h32kbe_vft4v:en ... --md <md> --cong <tep cong> [--od tt]
  ctc  --md <md tc.py> --goc TR --ban KB KBE:en --cong <tep cong natvi>   (cong natvi, dat TRUOC; BAO_ghep_khac §3)
         ghep diem cot 0 moi ban, bang nhu thuc_te/bao.py (cung thuoc), kiem phat lai TR3 (vi) va cham CONG (phan bo thuc te)."""
from __future__ import annotations

import argparse
import functools
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "h6i8_v1"))
import score as S  # noqa: E402
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_ghep_khac")
TRZ = os.path.join(C.P4, "cache", "n1115_tr_zip", "zc")
DB = os.path.join(TRZ, "h32_bag3")                                       # bang ung vien H32 + du doan a1 bag3 (chung moi ban)
LAM = 0.5
oof = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
BO_TT = os.environ.get("KB_BO") or ("p4_catlang_B,p4_tepdai_dev_vi,p4_tepdai_dev_en,p4_vangtruoc,p4_that_ngoai_icsi,p4_that_ngoai_cven,p4_that_ngoai_vlsp,p4_that_ngoai_vlsp2,"
         "p4_that_ngoai_fosd,p4_that_ngoai_fosd2,p4_that_ngoai_yodas2,p4_that_ngoai_cvvi,p4_that_ngoai_datahive,p4_suatay_claude,p4_suatay_mophong,"
         "p4_xoakhop_mophong,p4_dieukien_kenh,p4_dieukien_kenh__goc,p4_tachkenh")


def zip_dirs(spec: list) -> dict:
    """['TR=<zc>:,_s1,_s2', ...] -> {ten: (zc, [tag...])}; tag '' = seed 0."""
    out = {}
    for s in spec:
        k, v = s.split("=", 1); d, t = v.rsplit(":", 1); out[k] = (d, t.split(","))
    return out


# ---------------------------------------------------------------- hang so (= thuc_te/tt.hs, thanh_vien.he_so) cho zip bat ky + en
@functools.lru_cache(maxsize=None)
def bang(nen: str = "vft4vh"):
    sys.path.insert(0, os.path.join(C.P4, "n1115", "dong_goi"))
    import hang_so as H
    t6 = H.tab_(DB); n = len(t6["id"]); vh = oof(nen); pv = H.lay(vh, t6, 0)
    return H, t6, n, H.nap_pred(DB, n), pv, S.P.lg_x(pv)


@functools.lru_cache(maxsize=None)
def zf_bang(zd: str, tags: tuple) -> np.ndarray:
    H, t6, n, *_ = bang()
    return np.mean([H.nap_pred(os.path.join(zd, "h32", "a2z"), n, ten=f"pred{t}_f{{f}}.npy") for t in tags], 0)


def hang_so(zd: str, tags: tuple, nen: str = "vft4vh") -> dict:
    """{fold: {sv, wh, zf, sv_en, zf_en}} — vi y het tt.hs (that vi khong VSS), en = that en."""
    H, t6, n, wh, pv, lv = bang(nen); zf = zf_bang(zd, tags)
    okv = (pv > 2e-4) & ~np.isnan(wh) & ~np.isnan(zf); oke = (pv > 2e-4) & ~np.isnan(zf)
    vi = t6["vi"] & t6["real"] & ~t6["vss"] & okv; en = ~t6["vi"] & t6["real"] & oke; T = {}
    for f in range(5):
        r, e = vi & (t6["fold"] != f), en & (t6["fold"] != f)
        T[f] = {"sv": float(np.percentile(lv[r], 99) - np.median(lv[r])), "wh": H.q(wh[r]), "zf": H.q(zf[r]),
                "sv_en": float(np.percentile(lv[e], 99) - np.median(lv[e])), "zf_en": H.q(zf[e])}
    return T


# ---------------------------------------------------------------- en: OOF natvi KBE
def en(a) -> None:
    H, t6, n, wh, pv, lv = bang(a.nen); tags = tuple(a.tags.split(",")); zf = zf_bang(a.zd, tags); T = hang_so(a.zd, tags, a.nen)
    ok = (pv > 2e-4) & ~np.isnan(zf); add = np.full(n, np.nan)
    for f in range(5):
        m = (t6["fold"] == f) & ok; c = T[f]; add[m] = LAM * S.zs(zf[m], [c["sv_en"], *c["zf_en"]])
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(t6["id"], t6["t"]))}
    v, items, out, dem = oof(a.tu), C.items_nat(), {}, dict(thay=0, cong_bo=0, thieu=0)
    for i, s in v.items():
        it = items.get(i); s = np.asarray(s, np.float32).copy()
        if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
            c0 = s[:, 0].copy(); D = S.P.dinh(c0); A = np.full(len(D), np.nan)
            for j, t in enumerate(D):
                k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
                if k is None or np.isnan(add[k]):
                    dem["thieu"] += 1; continue
                dem["cong_bo" if c0[t] < a.g else "thay"] += 1; A[j] = add[k]
            s[:, 0] = S.gop(c0, D, A, a.g)
        out[i] = s
    print(f"en {a.ra}: tu {a.tu}, zip {a.zd} {tags}, g {a.g}: {dem} -> {C.save_oof(a.ra, out)}")


# ---------------------------------------------------------------- tt: cham thanh vien tai dinh tren bo thuc te
@functools.lru_cache(maxsize=1)
def mo_hinh(fold: int, zspec: tuple) -> dict:
    import torch
    from transformers import WhisperFeatureExtractor
    d = S._duong(fold); M = {"fe": WhisperFeatureExtractor.from_pretrained(f"{S.WD}/whisper_small"), "a1": [], "z": {}}
    for p in d["a1"]:
        m = S.P.mo_hinh_a1("cpu", f"{S.WD}/whisper_small"); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); M["a1"].append(m.eval())
    for ten, (zd, tags) in zip_dirs(list(zspec)).items():
        M["z"][ten] = []
        for t in tags:
            s = {"": 0, "_s1": 1, "_s2": 2}[t]; z = S.P.mo_hinh_z("cpu")
            z.load_state_dict(torch.load(os.path.join(zd, f"m_s{s}_f{fold}.pt"), map_location="cpu", weights_only=True)); M["z"][ten].append(z.eval())
    return M


def tt_(a) -> None:
    import torch
    import tt
    torch.set_num_threads(1); od = os.path.join(CD, a.od); os.makedirs(od, exist_ok=True)
    for bo in a.bo.split(","):
        R = tt.gop_bo(bo); tb = tt.tep_bo(bo); ds = sorted(i for i in R if i in tb)[a.shard::a.nshard]
        p = os.path.join(od, f"{bo}_s{a.shard}of{a.nshard}.pkl"); out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
        t0, n0 = time.time(), len(out)
        for f in range(5):
            for n, i in enumerate(x for x in ds if tb[x][2] == f and x not in out):
                lang = str(tb[i][1].get("lang", ""))[:2]; P = np.asarray(R[i]["P"], np.float32)
                if lang not in ("vi", "en"):
                    continue
                M = mo_hinh(f, tuple(a.zip)); x = S.doc_wav(tb[i][0]); D = S.P.dinh(P[:, 2] if lang == "vi" else P[:, 0])
                r = {"D": D.astype(np.int32), "wh": S.tv_a1(M, x, D) if lang == "vi" else None, "zf": {}}
                for ten, zs in M["z"].items():
                    r["zf"][ten] = S.tv_zf({"zf": zs}, x, D, seeds=tuple(range(len(zs))))
                out[i] = r
                if len(out) % 20 == 0:
                    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"tt {bo} shard {a.shard}/{a.nshard}: {len(out) - n0} tep moi ({len(out)}), {time.time() - t0:.0f} s -> {p}", flush=True)


def gop_tt(bo: str, od: str = "tt") -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(CD, od, f"{bo}_s*of*.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


def cot0(P: np.ndarray, r: dict, lang: str, fold: int, ten: str, T: dict, en_kb: bool) -> np.ndarray:
    """cot 0 moi cua mot tep thuc te: vi = gop(nen, D, 0,5 z(wh) + 0,5 z(zf_ten)); en = P[:,0] (W) [+ 0,5 z(zf_ten) neu en_kb]."""
    c = T[fold]; zf = np.mean(r["zf"][ten], 0)
    if lang == "vi":
        add = LAM * S.zs(np.mean(r["wh"], 0), [c["sv"], *c["wh"]]) + LAM * S.zs(zf, [c["sv"], *c["zf"]])
        return S.gop(P[:, 2].copy(), r["D"], add, S.G_CONG)
    if not en_kb:
        return P[:, 0].copy()
    return S.gop(P[:, 0].copy(), r["D"], LAM * S.zs(zf, [c["sv_en"], *c["zf_en"]]), S.G_CONG)


# ---------------------------------------------------------------- bao + cong
def bao_(a) -> None:
    import bao as B
    import tt
    Z = zip_dirs(a.zip); ban = {}
    for s in a.ban:                                                       # TEN=ZIP:tags:oof_natvi[:en]
        k, v = s.split("="); p = v.split(":"); ban[k] = {"zip": p[0], "tags": tuple(p[1].split(",")), "nat": p[2], "en": len(p) > 3 and p[3] == "en"}
    for k, b in ban.items():
        b["T"] = hang_so(Z[b["zip"]][0], b["tags"])
        # tags cua ban phai la tien to cua cac tag da cham (cung thu tu) -> lay hang con
        b["idx"] = [Z[b["zip"]][1].index(t) for t in b["tags"]]
    L0 = []
    # kiem phat lai: TR 3 seed + hang so hs_tr3.json phai ra dung cot 0 vi cua harness TR3
    if "TR" in Z and Z["TR"][1] == ["", "_s1", "_s2"]:
        T3 = {int(f): v for f, v in json.load(open(os.path.join(tt.CD, "hs_tr3.json"))).items()}; d = []
        TB, RR = tt.tep_bo("p4_catlang_B"), tt.gop_bo("p4_catlang_B")
        for i, r in gop_tt("p4_catlang_B", a.od).items():
            tb = TB[i]
            if str(tb[1].get("lang"))[:2] != "vi":
                continue
            P = np.asarray(RR[i]["P"], np.float32); c = T3[tb[2]]
            add = LAM * S.zs(np.mean(r["wh"], 0), [c["sv"], *c["wh"]]) + LAM * S.zs(np.mean(r["zf"]["TR"], 0), [c["sv"], *c["zf"]])
            x = S.gop(P[:, 2].copy(), r["D"], add, S.G_CONG); d.append(float(np.abs(S.f16(x) - P[:, 0]).max()))
        L0.append(f"Kiem phat lai cot 0 vi TR3 (catlang_B): {len(d)} tep, max|Δ| {max(d):.2e}" if d else "Kiem phat lai: khong co tep")
    nat_old, bo_old = B.nat, B.bo_diem

    @functools.lru_cache(maxsize=None)
    def nat(b):
        if b not in ban:
            return nat_old(b)
        g, x = oof(ban[b]["nat"]), oof("h6i8f_vft4v"); out = {}
        for i in g:
            u, w = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(u), len(w)); out[i] = np.c_[u[:m], w[:m]]
        return out

    cur = {}

    def bo_diem(b, bo):
        if not bo.endswith("__goc"):
            cur["k"] = (bo, b)
        if b not in ban:
            return bo_old(b, bo)
        R, Q, tb, out = tt.gop_bo(bo), gop_tt(bo, a.od), tt.tep_bo(bo), {}
        for i, r in Q.items():
            if i not in R:
                continue
            P = np.asarray(R[i]["P"], np.float32); lang = str(tb[i][1].get("lang", ""))[:2]
            r2 = {**r, "zf": {ban[b]["zip"]: np.asarray(r["zf"][ban[b]["zip"]])[ban[b]["idx"]]}}
            o = P[:, :2].copy(); o[:, 0] = cot0(P, r2, lang, tb[i][2], ban[b]["zip"], ban[b]["T"], ban[b]["en"]); out[i] = o
        return out

    A = {}; dem_old = B.dem

    def dem(ket, bo_none=False):
        r = dem_old(ket, bo_none)
        if not bo_none and "k" in cur:
            A[cur["k"]] = {k: tuple(v) for k, v in r.items()}
        return r

    B.nat, B.bo_diem, B.dem = nat, bo_diem, dem
    bos = [b for b in BO_TT.split(",") if not b.endswith("__goc")]
    sys.argv = ["bao", "--bo", *bos, "--ban", *a.so, *ban, "--md", a.md]; B.main()
    open(a.md, "a", encoding="utf-8").write("\n" + "\n".join(L0) + "\n")
    pickle.dump(A, open(a.md + ".dem.pkl", "wb"))
    if a.cong:
        cong(A, a, list(ban))


def cong(A: dict, a, bans: list) -> None:
    """CONG phan bo thuc te (dat TRUOC, BAO_ghep_khac §3): moi ban MOI so ban goc a.goc."""
    g0 = a.goc; L = [f"# CONG thuc te ghep_khac — so {g0} ({time.strftime('%d/%m %H:%M')})", ""]; qua_all = {}
    for b in bans:
        if b == g0:
            continue
        ly, ok = [], True
        def rate(k, cell):  # noqa: E306
            v = A.get(k, {}).get(cell); return (v[0] / v[1], v[0], v[1]) if v and v[1] else None
        c0 = [rate(("p4_catlang_B", g0), ("x", "en", o)) for o in ("thay", "chen")]; c1 = [rate(("p4_catlang_B", b), ("x", "en", o)) for o in ("thay", "chen")]
        k0, n0 = sum(x[1] for x in c0 if x), sum(x[2] for x in c0 if x); k1, n1 = sum(x[1] for x in c1 if x), sum(x[2] for x in c1 if x)
        d = k1 / max(n1, 1) - k0 / max(n0, 1); ok &= d >= 0.10; ly.append(f"catlang_B en thay+chen {k0}/{n0} -> {k1}/{n1} (Δ {d:+.1%}, can >= +10 diem) {'DAT' if d >= 0.10 else 'BAI'}")
        tut = []
        for (bo, bb), cells in A.items():
            if bb != b:
                continue
            for cell, v in cells.items():
                r0 = rate((bo, g0), cell)
                if r0 is None or not v[1]:
                    continue
                d = v[0] / v[1] - r0[0]
                if (cell[2] == "that" and d > 0.02) or (cell[2] != "that" and d < -0.02):
                    tut.append(f"{bo}:{cell[0]} {cell[1]} {cell[2]} {r0[1]}/{r0[2]} -> {v[0]}/{v[1]} ({d:+.1%})")
        ok &= not tut; ly.append(f"o tut > 2 diem % (vu oan: tang > 2 diem %): {len(tut)}" + ("".join(f"\n  - {t}" for t in tut)))
        vo = [sum(v.get(("x", lg, "that"), (0, 0))[0] for (bo, x_), v in A.items() if bo.startswith("p4_that_ngoai_") and x_ == x for lg in ("vi", "en"))
              for x in (g0, b)]
        ok &= vo[1] <= vo[0]; ly.append(f"vu oan tep that ngoai (tong 9 bo): {vo[0]} -> {vo[1]} {'DAT' if vo[1] <= vo[0] else 'BAI'}")
        L += [f"## {b}: {'QUA' if ok else 'BAI'}"] + [f"- {x}" for x in ly] + [""]; qua_all[b] = ok
    open(a.cong, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


def ctc(a) -> None:
    """CONG natvi (thuoc cuoi tc.py, dat TRUOC): so ban goc a.goc — 7a vi Δ >= -0,005, 10g vi Δ >= 0, vg vi Δ <= +1;
    ban doi cot 0 en (':en') them 7a en Δ >= -0,005, 10g en Δ >= -0,01."""
    rows = {}
    for l in open(a.md, encoding="utf-8"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if c and c[0] == "thước":
            hd = c
        elif c and c[0] == "cuoi":
            rows[c[1]] = dict(zip(hd, c))
    f = lambda r, k: float(r[k])  # noqa: E731
    L = [f"# CONG natvi ghep_khac — so {a.goc} ({time.strftime('%d/%m %H:%M')}), {a.md}", ""]
    for b in a.ban:
        b, isen = b.split(":")[0], b.endswith(":en"); r, g = rows[b], rows[a.goc]
        d = {k: f(r, k) - f(g, k) for k in ("7a vi", "10g vi", "vg vi", "7a en", "10g en")}
        dk = [("7a vi", d["7a vi"] >= -0.005), ("10g vi", d["10g vi"] >= 0), ("vg vi", d["vg vi"] <= 1)] + ([("7a en", d["7a en"] >= -0.005), ("10g en", d["10g en"] >= -0.01)] if isen else [])
        ok = all(x for _, x in dk)
        L += [f"## {b}: {'QUA' if ok else 'BAI'}"] + [f"- {k} {f(g, k):.4f} -> {f(r, k):.4f} (Δ {d[k]:+.4f}) {'DAT' if x else 'BAI'}" for k, x in dk] + [""]
    open(a.cong, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["en", "tt", "bao", "ctc"])
    ap.add_argument("--tu"); ap.add_argument("--nen", default="vft4vh"); ap.add_argument("--ra"); ap.add_argument("--zd"); ap.add_argument("--tags", default=""); ap.add_argument("--g", type=float, default=0.1)
    ap.add_argument("--bo", default=BO_TT); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--zip", nargs="+", default=[f"TR={TRZ}:,_s1,_s2", f"KB={CD}/zc:"]); ap.add_argument("--ban", nargs="*", default=[])
    ap.add_argument("--so", nargs="*", default=["TR3"]); ap.add_argument("--md"); ap.add_argument("--cong"); ap.add_argument("--goc", default="TR1"); ap.add_argument("--od", default="tt")
    a = ap.parse_args(); {"en": en, "tt": tt_, "bao": bao_, "ctc": ctc}[a.buoc](a)
