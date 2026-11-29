# -*- coding: utf-8 -*-
"""k08_tepdai - T4.6 tep dai tren vft4v: do lai (viec 1) + luat giai ma tep > 30 s (viec 2), chon tren p4_hoc_tepdai_vi, do dev mot lan.
Thuoc = do_tep_dai.dem_tep: ngan sach Q = 0,5 %, nguong tu tep that NGAN natvi / naten fold khac, khong lencal; (b) = bo VSS khoi tep that.
Luat (chi tep > 30 s; tep ngan giu nguyen => 3 dong / 7a / 7b khong doi):
  q2  : «don HOAC cap» (h08 I1): kenh ghep don o Q - q2 + cap dinh (diem A = min h, kenh_cap.diem_cap) o q2; xoa giu Q
  dg/dx: dich nguong ghep / xoa tep dai theo logit (+ = chat hon, - = long hon) — «nguong theo do dai», kiem vu oan tren tep that dai cua tap hoc
  python -m experts.P4.n1011.k08_tepdai.k08 viec1            -> md/viec1.md   (vft4v / vft4vs1 / fcombo, (a) / (b), amilong theo fold, de cu)
  python -m experts.P4.n1011.k08_tepdai.k08 hoc [--smoke]    -> oof/k08_tepdai_vft4vk16_<hoc + 3 dev>.pkl (de cu 16 / 16 s tep > 30 s)
                                                                + oof/k08_tepdai_vft4v_p4_hoc_tepdai_vi.pkl (ve_k8 = de cu v1)  (can chambo_k08 truoc)
  python -m experts.P4.n1011.k08_tepdai.k08 hoc --seed1      -> oof/k08_tepdai_vft4vs1k16_<3 dev>.pkl (chi khi cong chon k16)
  python -m experts.P4.n1011.k08_tepdai.k08 chon             -> md/chon.md + chon.json (luoi tren tap hoc, rang buoc vu oan <= v1)
  python -m experts.P4.n1011.k08_tepdai.k08 ap               -> md/ap.md (dev vi / en / amilong, 2 seed, cong) + ghi CONTEXT
  python -m experts.P4.n1011.k08_tepdai.k08 selftest
Moi bang ghep vao experts/P4/dem/N1011_K08_TEPDAI.md."""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
from collections import defaultdict

import numpy as np

from experts.P4 import common as C
from experts.P4 import do_dieu_kien as DK
from experts.P4.do_theo_nguon import wilson
from experts.P4.kenh_cap import diem_cap, them_cap

KHOA = "k08_tepdai"
CACHE = os.path.join(C.P4, "cache", f"n1011_{KHOA}")
MIR = os.path.join(CACHE, "oof")                      # thu muc OOF guong cho cham_bo_moi (symlink doc, file moi ghi)
MD = os.path.join(CACHE, "md")
OUT = os.path.join(C.DEM, "N1011_K08_TEPDAI.md")
DEV = ("p4_tepdai_dev_vi", "p4_tepdai_dev_en", "amilong")
HOC = "p4_hoc_tepdai_vi"
LONG_S, Q = 30.0, C.OP["f03"]
NAT = {"fcombo": "fcombo_v_vbal"}                    # arm -> OOF natvi / naten dat nguong
HOC_ARM = f"{KHOA}_vft4v"                            # vft4v cham tren tap hoc (nguong = vft4v.pkl)
GRID = [(q2, dg, dx) for q2 in (0.0, 0.001, 0.0015, 0.0025, 0.0035) for dg in (-1.0, -0.5, 0.0, 0.5, 1.0) for dx in (-1.0, -0.5, 0.0)]
V1 = (0.0, 0.0, 0.0)


# ---------------- ham thuan ----------------
def dich(th: float, d: float) -> float:
    """dich nguong xac suat th di d logit."""
    if d == 0:
        return th
    th = min(max(th, 1e-4), 1 - 1e-4)
    return float(1 / (1 + np.exp(-(np.log(th / (1 - th)) + d))))


def giai_ma(P: np.ndarray, thg: float, thx: float, tp: float | None, cfg: tuple) -> list:
    """dong 03 cua mot tep theo luat cfg = (q2, dg, dx); thg = nguong ghep o Q - q2, thx = nguong xoa o Q, tp = nguong cap o q2.
    Tep <= 30 s: giai ma v1 nguyen ban voi (thg, thx) — goi voi thg o Q khi muon giu nguyen tep ngan."""
    q2, dg, dx = cfg
    dur = len(P) * C.DT
    if dur > LONG_S:
        thg, thx = dich(thg, dg), dich(thx, dx)
        tp = dich(tp, dg) if tp is not None else None
    rows = C.D.decode_file(P, (thg, thx), dur)
    if q2 > 0 and dur > LONG_S:
        rows = them_cap(rows, diem_cap(P, "A"), tp, thg, dur)
    return [{**x, "kind": "segment"} for x in rows]


def dem(recs: list, sc: dict, rows_of) -> dict:
    """{nhom: [(id, fold, bat)]}: ghep / xoa = moi thao tac 03; vu_oan = tep that co dong 03. rows_of(r, P) -> rows."""
    from v6.natural import req_check as RC
    out = defaultdict(list)
    for r in recs:
        if r["id"] not in sc:
            continue
        P = np.asarray(sc[r["id"]], np.float32)[:, :2]
        rows = rows_of(r, P)
        fo = C.D.person_fold(r["meta"])
        e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        if not e03:
            out["vu_oan"].append((r["id"], fo, bool(rows)))
        for k, e in enumerate(e03):
            out[RC.edit_type(e)].append((f"{r['id']}#{k}", fo, bool(RC.edit_detected(e, rows))))
    return dict(out)


def kn(v: list, fo=None) -> tuple:
    v = [b for _, f, b in v if fo is None or (f == 4) == fo]
    return sum(v), len(v)


def pct(v: list, fo=None) -> str:
    k, n = kn(v, fo)
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {k / max(n, 1):.0%} [{lo:.0%}, {hi:.0%}]" if n else "-"


def mcnemar(a: list, b: list) -> tuple:
    """(+ them, - mat) cua b so voi a theo cung id."""
    da = {i: x for i, _, x in a}
    return sum(x and not da[i] for i, _, x in b), sum(da[i] and not x for i, _, x in b)


# ---------------- nap ----------------
_IT: dict = {}


def thuc(vss: bool) -> dict:
    """{id: (lang, fold)} tep that goc natvi / naten; vss False = dong (b)."""
    if "it" not in _IT:
        _IT["it"] = C.items_nat()
    return {i: (it["meta"]["lang"], it["fold"]) for i, it in _IT["it"].items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and (vss or str(it["meta"].get("source")) != "vss")}


class Nguong:
    """nguong don (theo q) + nguong cap (theo q2) cua mot arm natvi / naten, dat tren tep that `real`, fold khac."""

    def __init__(self, arm: str, real: dict):
        self.nat = pickle.load(open(os.path.join(C.OOF_DIR, f"{NAT.get(arm, arm)}.pkl"), "rb"))
        self.real, self._q, self._c = real, {}, {}

    def don(self, q: float) -> dict:
        if q not in self._q:
            self._q[q] = DK.nguong(self.nat, self.real, q)
        return self._q[q]

    def cap(self, q2: float) -> dict:
        if q2 <= 0:
            return defaultdict(lambda: None)
        if q2 not in self._c:
            if "s" not in self._c:
                self._c["s"] = {i: diem_cap(np.asarray(self.nat[i], np.float32), "A")[0] for i in self.real if i in self.nat}
            s = self._c["s"]
            self._c[q2] = {(lg, f): float(np.quantile([s[i] for i, (l, fo) in self.real.items() if i in s and l == lg and fo != f], 1 - q2))
                           for lg in {v[0] for v in self.real.values()} for f in range(5)}
        return self._c[q2]

    def rows_of(self, cfg: tuple):
        q2 = cfg[0]
        tg, tq, tc = self.don(Q - q2), self.don(Q), self.cap(q2)

        def f(r, P):
            key = (r["meta"]["lang"], C.D.person_fold(r["meta"]))
            if len(P) * C.DT <= LONG_S:
                return giai_ma(P, tq[key][0], tq[key][1], None, V1)
            return giai_ma(P, tg[key][0], tq[key][1], tc[key], cfg)
        return f


def recs_of(bo: str) -> list:
    return [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]


def scores(arm: str, bo: str) -> dict | None:
    p = os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def ghi(ten: str, L: list) -> None:
    """ghi md/<ten>.md roi dung lai N1011_K08_TEPDAI.md tu cac phan co san (viec1, hoc, chon, ap)."""
    os.makedirs(MD, exist_ok=True)
    open(os.path.join(MD, f"{ten}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    parts = [open(os.path.join(MD, f"{t}.md"), encoding="utf-8").read() for t in ("viec1", "hoc", "hoc_s1", "chon", "ap") if os.path.exists(os.path.join(MD, f"{t}.md"))]
    open(OUT, "w", encoding="utf-8").write(f"# N1011 k08_tepdai — T4.6 tep dai (tu ghi {time.strftime('%d/%m %H:%M')})\n\n" + "\n\n".join(parts))
    print("\n".join(L)); print("->", OUT, flush=True)


# ---------------- viec 1 ----------------
def de_cu(recs: list, sc: dict) -> str:
    """% moc co ung vien verify trong +-0,1 s (diem > 1e-3) va % moc la dinh top-1 cua chinh tep o cot do."""
    a = defaultdict(lambda: [0, 0, 0])
    for r in recs:
        if r["id"] not in sc:
            continue
        P = np.asarray(sc[r["id"]], np.float32)
        for c, js in enumerate(C.joints2(r["meta"])):
            for t in js:
                k = int(t / C.DT); w = P[max(0, k - 5):k + 6, c]
                a[c][0] += 1; a[c][1] += bool((w > 1e-3).any()); a[c][2] += bool(w.max() >= P[:, c].max() - 1e-6)
    return " · ".join(f"{n} phu {v[1] / max(v[0], 1):.0%} top-1 {v[2] / max(v[0], 1):.0%} (n {v[0]})" for n, v in (("ghep", a[0]), ("xoa", a[1])))


def viec1(quick: bool = False) -> None:
    arms = ["vft4v"] if quick else ["fcombo", "vft4v", "vft4vs1"]
    L = ["## Viec 1 — T4.6 do lai tren vft4v (giai ma v1, Q 0,5 %, khong lencal)", "",
         "(a) = nguong tu moi tep that ngan; (b) = bo VSS (thuoc chinh vi). amilong: fold 4 (46/80 tep) co nguong en thap bat thuong (h08 §1.4) — bao rieng.", "",
         "| arm | bo | nguong | ghep | xoa | vu oan tep that dai |", "|---|---|---|---|---|---|"]
    ng = {(arm, v): Nguong(arm, thuc(v)) for arm in arms for v in (True, False)}
    res = {}
    for bo in DEV:
        recs = recs_of(bo)
        for arm in arms:
            sc = scores(arm, bo)
            if sc is None:
                continue
            for v, lab in ((True, "(a)"), (False, "(b)")):
                o = dem(recs, sc, ng[(arm, v)].rows_of(V1))
                res[(arm, bo, lab)] = o
                L.append(f"| {arm} | {bo} | {lab} | {pct(o.get('ghep', []))} | {pct(o.get('xoa', []))} | {pct(o.get('vu_oan', []))} |")
    L += ["", "### amilong theo fold (b)", "", "| arm | fold | ghep | xoa | vu oan |", "|---|---|---|---|---|"]
    for arm in arms:
        o = res.get((arm, "amilong", "(b)"))
        if o:
            for fo, lab in ((True, "4"), (False, "0-3")):
                L.append(f"| {arm} | {lab} | {pct(o.get('ghep', []), fo)} | {pct(o.get('xoa', []), fo)} | {pct(o.get('vu_oan', []), fo)} |")
    L += ["", "### amilong (b) voi nguong en = TRUNG VI 5 fold (sua cach bao do fold 4, h08 §1.4; khong doi chi tieu)", "",
          "| arm | ghep | xoa | vu oan |", "|---|---|---|---|"]
    for arm in arms:
        sc = scores(arm, "amilong")
        if sc is None:
            continue
        tq = ng[(arm, False)].don(Q)
        med = {k: tuple(float(np.median([tq[(k[0], f)][c] for f in range(5)])) for c in (0, 1)) for k in tq}
        o = dem(recs_of("amilong"), sc, lambda r, P: giai_ma(P, *med[(r["meta"]["lang"], C.D.person_fold(r["meta"]))], None, V1))
        L.append(f"| {arm} | {pct(o.get('ghep', []))} | {pct(o.get('xoa', []))} | {pct(o.get('vu_oan', []))} |")
    th = ng[(arms[-1], False)].don(Q)
    L += ["", f"Nguong ghep en (b) {arms[-1]} theo fold: " + " · ".join(f"f{f} {th[('en', f)][0]:.3f}" for f in range(5)),
          f"Nguong ghep / xoa vi (b) {arms[-1]} theo fold: " + " · ".join(f"f{f} {th[('vi', f)][0]:.3f}/{th[('vi', f)][1]:.3f}" for f in range(5)), "",
          "### De cu verify (8 dinh / 16 s) phu moc", ""]
    for bo in DEV:
        sc = scores(arms[-1], bo)
        if sc is not None:
            L.append(f"- {arms[-1]} {bo}: {de_cu(recs_of(bo), sc)}")
    nat = ng[(arms[-1], False)].nat
    L += ["", f"Tep natvi / naten > {LONG_S:.0f} s (luat tep dai cham toi): {sum(len(v) * C.DT > LONG_S for v in nat.values())} / {len(nat)}"]
    ghi("viec1", L)


# ---------------- tap hoc + de cu 16 / 16 s ----------------
def k_de_cu(T: int, k16: bool) -> int:
    """so ung vien moi cot: v1 = 8 / 16 s (tep <= 16 s: 8); k16 = 16 / 16 s CHI tep > 30 s (natvi / naten khong co tep > 30 s -> hoc HGB khong doi)."""
    d = T * C.DT
    if k16 and d > LONG_S:
        return 16 * int(np.ceil(d / 16))
    return 8 * int(np.ceil(d / 16)) if d > 16 else 8


def file_feats16(i: str, it: dict, p6: np.ndarray, surp, aug_seed=None) -> dict:
    """ban chep arm_verify.file_feats (khong aug) voi k = k_de_cu(T, True)."""
    import soundfile as sf
    from experts.P4 import arm_verify as V
    x, sr = sf.read(it["wav"], dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == V.SR and aug_seed is None, (i, sr)
    z = C.frames(i)
    T = min(len(z), len(p6))
    rows, lab, idx, ch = [], [], [], []
    for chan in (0, 1):
        for t in C.peaks(p6[:T, chan], k=k_de_cu(T, True)):
            rows.append(V.peak_feats(x, z, p6[:T], surp, int(t), chan)); lab.append(V.labels_at(it["meta"], int(t), chan)); idx.append(int(t)); ch.append(chan)
    return {"X": np.array(rows, np.float32).reshape(-1, V.NF), "y": np.array(lab, np.int8), "t": np.array(idx, np.int32), "c": np.array(ch, np.int8), "T": T}


def ve_k8(S: dict, p6: dict) -> dict:
    """diem k16 -> diem v1 (8 / 16 s): giu khung +-1 quanh ung vien v1, con lai ve gia tri «khong ung vien» cua cham_bo_moi.cham
    (ghep 1e-4 = sigmoid(logit(EPS)), xoa 0). Dung vi HGB cham tung ung vien doc lap (ham thuan)."""
    out = {}
    for i, v in S.items():
        P = np.asarray(v, np.float32).copy(); T = len(P)
        for c, base in ((0, 1e-4), (1, 0.0)):
            keep = np.zeros(T, bool)
            for t in C.peaks(np.asarray(p6[i], np.float32)[:T, c], k=k_de_cu(T, False)):
                keep[max(0, t - 1):t + 2] = True
            P[~keep, c] = base
        out[i] = P.astype(np.float16)
    return out


def hoc(smoke: bool = False, seed1: bool = False) -> None:
    """seed1 = False: vft4v (p6 fu_ft4v) de cu k16 tren tap hoc + 3 bo dev -> k08_tepdai_vft4vk16_<bo>; tap hoc v1 = ve_k8 -> k08_tepdai_vft4v_<hoc>.
    seed1 = True : vft4vs1 (p6 fu_ft4vs1) de cu k16 tren 3 bo dev (chi can khi cong chon k16)."""
    from experts.P4 import arm_verify as V
    from experts.P4 import cham_bo_moi as CB
    tag = "ft4vs1" if seed1 else "ft4v"
    bos = list(DEV) if seed1 else [HOC] + list(DEV)
    os.makedirs(MIR, exist_ok=True)
    for f in [f"fu_{tag}.pkl"] + [f"fuse1_{b}.pkl" for b in bos] + [f"fu_{tag}_{b}.pkl" for b in DEV]:   # doc qua symlink; KHONG ghi ten nay trong MIR
        d = os.path.join(MIR, f)
        if not os.path.lexists(d):
            os.symlink(os.path.join(C.OOF_DIR, f), d)
    if not seed1:
        from experts.P4.ft3_ghep import ghep
        nap = lambda t: {k: v for f in range(5) if os.path.exists(p := os.path.join(MIR, f"ft_{t}_f{f}_{HOC}.pkl")) for k, v in pickle.load(open(p, "rb")).items()}  # noqa: E731
        fb, a2, a3 = pickle.load(open(os.path.join(MIR, f"fuse1_{HOC}.pkl"), "rb")), nap("ft2"), nap("ft4v")
        o = {i: ghep(fb[i], a2[i], a3[i]) for i in a3 if i in a2 and i in fb}
        print(f"fu_ft4v_{HOC}: {len(o)}/{len(fb)} tep (ft2 {len(a2)}, ft4v {len(a3)})", flush=True)
        assert o, "chua co diem chambo ft2 / ft4v trong " + MIR
        pf = os.path.join(MIR, f"fu_ft4v_{HOC}.pkl")
        assert not os.path.islink(pf)
        pickle.dump(o, open(pf, "wb"))
        if smoke:                                                       # smoke: dac trung verify (k16) cua 1 tep tap hoc voi p6 da thay, khong hoc HGB
            CB.P6_OV[HOC] = o
            i = next(iter(o)); r = next(x for x in recs_of(HOC) if x["id"] == i)
            p6 = CB.p6_thay({i: fb[i]}, HOC)[i].astype(np.float32)
            it = {"wav": os.path.normpath(os.path.join(C.D.V4, r["wav"])), "meta": r["meta"]}
            f8, f16 = V.file_feats(i, it, p6, None), file_feats16(i, it, p6, None)
            print(f"smoke hoc: {i} T {f8['T']} ung vien v1 {len(f8['t'])} / k16 {len(f16['t'])} X {f16['X'].shape}", flush=True)
            assert set(map(tuple, np.c_[f8['t'], f8['c']])) <= set(map(tuple, np.c_[f16['t'], f16['c']]))
            assert np.allclose(f8["X"], f16["X"][np.isin(f16["t"] * 2 + f16["c"], f8["t"] * 2 + f8["c"])], equal_nan=True)
            return
    ban = f"{KHOA}_v{tag}k16"
    CB.bang_mophong = lambda *a, **k: None                              # khong ghi MOPHONG_*.md vao dem/
    V.file_feats = file_feats16
    goc, C.OOF_DIR = C.OOF_DIR, MIR                                     # cham_bo_moi doc fu_<tag>*.pkl / fuse1_<bo>.pkl va ghi <ban>_<bo>.pkl o day
    sys.argv = ["cham_bo_moi", "--ban", ban, "--p6-tron", tag, "--bo", *bos, "--jobs", "1"]
    try:
        CB.main()
    finally:
        C.OOF_DIR = goc
    L = [f"## Tap chon luat + de cu 16 / 16 s ({tag})", ""]
    for b in bos:
        S = pickle.load(open(os.path.join(MIR, f"{ban}_{b}.pkl"), "rb"))
        shutil.copy(os.path.join(MIR, f"{ban}_{b}.pkl"), os.path.join(goc, f"{ban}_{b}.pkl"))
        p6 = CB.p6_thay(pickle.load(open(os.path.join(MIR, f"fuse1_{b}.pkl"), "rb")), b)
        k8 = ve_k8(S, p6)
        if b == HOC:
            C.save_oof(f"{HOC_ARM}_{HOC}", k8)
            L.append(f"- {b}: {len(S)} tep (60 that + 529 sua, 8 kenh YouTube vi KHAC dev) -> experts/P4/oof/{ban}_{b}.pkl + {HOC_ARM}_{b}.pkl (ve_k8)")
        else:                                                           # kiem: ve_k8(k16) phai tai lap vft4v / vft4vs1 da co
            ref = scores(f"v{tag}", b)
            d = [float(np.abs(np.asarray(k8[i], np.float32) - np.asarray(ref[i], np.float32)[:len(k8[i])]).max()) for i in k8 if i in ref]
            L.append(f"- {b}: {len(S)} tep -> {ban}_{b}.pkl; ve_k8 vs v{tag}_{b}: max |d| trung vi {np.median(d):.4f}, p95 {np.quantile(d, 0.95):.4f}, "
                     f"tep |d| < 0,02: {np.mean(np.array(d) < 0.02):.0%} (n {len(d)})")
    ghi("hoc" if not seed1 else "hoc_s1", L)


# ---------------- chon tren tap hoc ----------------
VAR = {"k8": {"vft4v": "vft4v", "vft4vs1": "vft4vs1"}, "k16": {"vft4v": f"{KHOA}_vft4vk16", "vft4vs1": f"{KHOA}_vft4vs1k16"}}
HOC_VAR = {"k8": HOC_ARM, "k16": f"{KHOA}_vft4vk16"}


def tong(r: dict) -> int:
    return kn(r["ghep"])[0] + kn(r.get("xoa", []))[0]


def chon() -> None:
    recs, ng = recs_of(HOC), Nguong("vft4v", thuc(False))
    R = {}
    for var, arm in HOC_VAR.items():
        sc = scores(arm, HOC)
        assert sc is not None, f"thieu {arm}_{HOC}.pkl — chay buoc hoc"
        R.update({(var, c): dem(recs, sc, ng.rows_of(c)) for c in GRID})
    keys = list(R)
    b = R[("k8", V1)]
    vu0 = kn(b["vu_oan"])[0]
    ok = [k for k in keys if kn(R[k]["vu_oan"])[0] <= vu0]
    best = max(ok, key=lambda k: (tong(R[k]), k[0] == "k8", -k[1][0], -abs(k[1][1]) - abs(k[1][2])))
    json.dump({"var": best[0], "cfg": best[1], "vu_oan_hoc": vu0}, open(os.path.join(CACHE, "chon.json"), "w"))
    L = ["## Viec 2a — chon luat tren p4_hoc_tepdai_vi (vft4v, (b))", "",
         f"Luoi {len(keys)} cau hinh (de cu k8 / k16) x (q2, dg, dx); rang buoc: vu oan tep that dai cua tap hoc <= v1 k8 ({vu0}/{kn(b['vu_oan'])[1]}); "
         "muc tieu: so ca ghep + xoa bat (hoa: k8, q2 nho, |dich| nho).",
         f"**Chon: de cu {best[0]}, q2 {best[1][0]:.2%}, dg {best[1][1]:+.1f}, dx {best[1][2]:+.1f}**", "",
         "| de cu | q2 | dg | dx | ghep | xoa | vu oan | trong ngan sach |", "|---|---|---|---|---|---|---|---|"]
    top = sorted(keys, key=lambda k: -tong(R[k]))
    for k in [("k8", V1), ("k16", V1), best] + [k for k in top if k not in (("k8", V1), ("k16", V1), best)][:12]:
        r, c = R[k], k[1]
        L.append(f"| {k[0]} | {c[0]:.2%} | {c[1]:+.1f} | {c[2]:+.1f} | {pct(r['ghep'])} | {pct(r.get('xoa', []))} | {pct(r['vu_oan'])} | {'co' if k in ok else 'KHONG'} |")
    L += ["", "Duong cong mot chieu k8 (q2 = 0, dx = 0): dg -> ghep / vu oan: " +
          " · ".join(f"{dg:+.1f}: {kn(R[('k8', (0.0, dg, 0.0))]['ghep'])[0]} / {kn(R[('k8', (0.0, dg, 0.0))]['vu_oan'])[0]}" for dg in (-1.0, -0.5, 0.0, 0.5, 1.0)),
          "Duong cong k8 (q2 = 0, dg = 0): dx -> xoa / vu oan: " +
          " · ".join(f"{dx:+.1f}: {kn(R[('k8', (0.0, 0.0, dx))].get('xoa', []))[0]} / {kn(R[('k8', (0.0, 0.0, dx))]['vu_oan'])[0]}" for dx in (-1.0, -0.5, 0.0))]
    ghi("chon", L)


# ---------------- ap len dev + cong ----------------
JOB_S1 = os.path.join(C.DEM, "hang", "cho", "30_k08_tepdai_s1k16.job")


def ap() -> None:
    ch = json.load(open(os.path.join(CACHE, "chon.json")))
    var, cfg = ch["var"], tuple(ch["cfg"])
    if any(scores(VAR[var][a], DEV[0]) is None for a in VAR[var]):     # k16 seed 1 chua cham -> tu xep job roi dung
        open(JOB_S1, "w").write("# ETA: 70\n# GPU: 0\n# k08_tepdai: cong chon de cu k16 -> cham vft4vs1 k16 tren dev (seed 1) roi ap lai\nset -euo pipefail\n"
                                ".venv/bin/python -X utf8 -m experts.P4.n1011.k08_tepdai.k08 hoc --seed1\n.venv/bin/python -X utf8 -m experts.P4.n1011.k08_tepdai.k08 ap\n")
        ghi("ap", [f"## Viec 2b — cho seed 1: cong chon de cu {var}; da xep {os.path.basename(JOB_S1)}"])
        return
    L = [f"## Viec 2b — luat chon san (de cu {var}, q2 {cfg[0]:.2%}, dg {cfg[1]:+.1f}, dx {cfg[2]:+.1f}) ap MOT lan len dev, (b)", "",
         "Cong (khoa truoc): ca vft4v va vft4vs1: dev vi ghep +>= 5 diem, vu oan tang <= 1 tep moi bo, dev en ghep khong giam. "
         "Goc so sanh = v1 de cu k8 cua chinh seed.", "",
         "| arm | bo | nhom | v1 | luat | +them / -mat |", "|---|---|---|---|---|---|"]
    ok, nho = (var, cfg) != ("k8", V1), []
    arms = [(a, VAR[var][a]) for a in ("vft4v", "vft4vs1")] + [("fcombo", "fcombo")]
    for base, arm in arms:
        ng = Nguong(base, thuc(False))
        for bo in DEV:
            s0, s1 = scores(base, bo), scores(arm, bo)
            if s0 is None or s1 is None:
                continue
            recs = recs_of(bo)
            a, b = dem(recs, s0, ng.rows_of(V1)), dem(recs, s1, ng.rows_of(cfg))
            for g in ("ghep", "xoa", "vu_oan"):
                p, m = mcnemar(a.get(g, []), b.get(g, []))
                L.append(f"| {base} | {bo} | {g} | {pct(a.get(g, []))} | {pct(b.get(g, []))} | +{p} / -{m} |")
            if bo == "amilong":
                L.append(f"| {base} | amilong fold 0-3 | ghep / xoa / vu oan | {pct(a['ghep'], False)} · {pct(a['xoa'], False)} · {pct(a['vu_oan'], False)} | "
                         f"{pct(b['ghep'], False)} · {pct(b['xoa'], False)} · {pct(b['vu_oan'], False)} | |")
            if base == "fcombo":
                continue
            dvu = kn(b["vu_oan"])[0] - kn(a["vu_oan"])[0]
            kg, ng_ = kn(a["ghep"]), kn(b["ghep"])
            if dvu > 1:
                ok = False; nho.append(f"{base} {bo} vu oan +{dvu}")
            if bo == "p4_tepdai_dev_vi" and (ng_[0] - kg[0]) / kg[1] < 0.05:
                ok = False; nho.append(f"{base} dev vi ghep {(ng_[0] - kg[0]) / kg[1]:+.0%}")
            if bo == "p4_tepdai_dev_en" and ng_[0] < kg[0]:
                ok = False; nho.append(f"{base} dev en ghep giam")
    if (var, cfg) == ("k8", V1):
        nho.append("khong cau hinh nao hon v1 trong ngan sach vu oan cua tap hoc")
    L += ["", f"**Cong: {'QUA' if ok else 'TRUOT'}**" + ("" if ok else " — " + "; ".join(nho)),
          "fcombo: chi doi chung (luat chon cho vft4v; fcombo khong co ban k16 nen dung diem k8)."]
    ghi("ap", L)
    tom = f"T4.6 luật tệp dài (đề cử {var}, q2 {cfg[0]:.2%}, dg {cfg[1]:+.1f}, dx {cfg[2]:+.1f}): cổng {'QUA' if ok else 'TRƯỢT'}"
    body = f"k08_tepdai xong (do script tự ghi, Claude chưa đọc lại) — experts/P4/dem/N1011_K08_TEPDAI.md: {tom}. " + " | ".join(
        l for l in L if l.startswith("| vft4v | p4_tepdai_dev_") and ("ghep" in l or "vu_oan" in l))
    import subprocess
    subprocess.run([sys.executable, os.path.join(C.DEM, "ghi_context.py"), f"§32 {KHOA} T4.6 tệp dài (tự ghi)", tom], input=body, text=True, cwd=C.BASE, check=False)


# ---------------- selftest ----------------
def selftest() -> None:
    assert abs(dich(0.5, 1.0) - 1 / (1 + np.exp(-1))) < 1e-9 and dich(0.3, 0) == 0.3
    T = int(60 / C.DT)
    P = np.zeros((T, 2), np.float32); P[1000, 0] = 0.6; P[1100, 0] = 0.6           # cap 2 s, moi dinh 0,6
    assert giai_ma(P, 0.7, 0.9, None, V1) == []                                    # v1: duoi nguong don
    rc = giai_ma(P, 0.7, 0.9, 0.5, (0.0025, 0.0, 0.0))                             # cap 0,6 >= 0,5 -> mot dong [20 s, 22,02 s]
    assert len(rc) == 1 and abs(rc[0]["start"] - 20.0) < 1e-6, rc
    assert len(giai_ma(P, 0.7, 0.9, None, (0.0, -1.0, 0.0))) == 1                   # dg -1: 0,7 -> 0,46 < 0,6 -> cap dinh thanh mot dong ghep
    Ps = P[:int(20 / C.DT)].copy(); Ps[500, 0] = 0.6
    assert giai_ma(Ps, 0.7, 0.9, 0.5, (0.0025, -1.0, 0.0)) == []                   # tep 20 s: luat tep dai khong cham
    recs = [{"id": "a", "meta": {"lang": "vi", "person": "x", "edits": [{"level2": "03_ghep_giong_that", "sub": "thay_that", "start": 20.1, "end": 21.9}]}},
            {"id": "b", "meta": {"lang": "vi", "person": "x", "edits": []}}]
    o = dem(recs, {"a": P, "b": np.zeros_like(P)}, lambda r, X: giai_ma(X, 0.7, 0.9, 0.5, (0.0025, 0.0, 0.0)))
    assert kn(o["ghep"]) == (1, 1) and kn(o["vu_oan"]) == (0, 1), o
    assert mcnemar([("a", 0, False), ("b", 0, True)], [("a", 0, True), ("b", 0, True)]) == (1, 0)
    assert k_de_cu(int(20 / C.DT), True) == 16 and k_de_cu(int(40 / C.DT), True) == 48 and k_de_cu(int(40 / C.DT), False) == 24
    p6 = np.zeros((T, 2), np.float32); p6[1000, 0] = 0.9; p6[1100, 0] = 0.8; p6[2000, 1] = 0.5
    S = np.full((T, 2), 1e-4, np.float32); S[:, 1] = 0; S[999:1002, 0] = 0.7; S[1500, 0] = 0.6; S[2000, 1] = 0.4
    m = np.asarray(ve_k8({"a": S}, {"a": p6})["a"], np.float32)
    assert abs(m[1000, 0] - 0.7) < 1e-3 and m[1500, 0] < 1e-3 and abs(m[2000, 1] - 0.4) < 1e-3        # 1500 khong phai ung vien v1 -> bo
    print("k08 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    {"viec1": lambda: viec1("--quick" in sys.argv), "hoc": lambda: hoc("--smoke" in sys.argv, "--seed1" in sys.argv), "chon": chon, "ap": ap, "selftest": selftest}[cmd]()
