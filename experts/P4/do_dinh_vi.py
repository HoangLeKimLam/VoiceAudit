# -*- coding: utf-8 -*-
"""P4 - DO DINH VI rieng cho lane tren OOF (fuse9.Ctx9 nhu danh_gia_wav: tap tep goc CO WAV, nguong tu tep that co wav, ngan sach common.OP):
 (a) Req 10 (edge_ok cua req_check: hai mep lech <= 500 ms; xoa: moi noi cach vung <= 500 ms) va Req 11 (IoU trung binh, khong tinh xoa)
     TACH ghep / xoa, vi / en; --boot N = bootstrap theo nguoi noi (CI 95 % cua gia tri va cua Delta so fuse1, ghep cap);
 (b) T4.4 vi tri: % bat dung (edit_detected) va % moc <= 500 ms theo vi tri moc that trong tep (hai_cho = kind da_hai_cho; mep<=0.55 s;
     mep<=1 s; giua 40-50 % tep; khac) va theo do dai doan sua (ngan = <= 3 tieng, dai = hon);
 (c) T4.9 doi chung: % tep benign (bo v6benign, diem fuse1 / arm neu arm co) va tep CHI 02 (nen_*, giong_*, doi_giong_ai) bi gan dong 03.
  python -m experts.P4.do_dinh_vi --arms fuse1 combo_v_vbal [--boot 1000] [--limit N (smoke: N tep / (bo, kind))] [--tag _smoke]   -> experts/P4/dem/DINH_VI_<arm><tag>.md
  python -m experts.P4.do_dinh_vi selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
import warnings
from collections import defaultdict

import numpy as np

from experts.P4 import common as C
from v6.natural import req_check as RC

MEP, MEP2, GIUA, NGAN_TIENG = 0.55, 1.0, (0.40, 0.50), 3
SETS = C.NAT + ("v6benign",)
LANG = {"v6natvi": "vi", "v6naten": "en"}
K1011 = ("10_ghep", "10_xoa", "11_ghep")          # ti so cua (k, n) tung cap trong contrib1011
NHOM = ("hai_cho", f"mep<={MEP}", f"mep<={MEP2}", "giua40-50", "khac", "ngan", "dai")


# ---------------- ham thuan tren record (r: id, set, kind, final, rows, _m{edits, lang}) ----------------
def _edits03(r: dict) -> list:
    """(thao tac, loai) cua cac thao tac 03 loi that dang doan."""
    return [(e, RC.edit_type(e)) for e in (r.get("_m") or {}).get("edits", []) if RC.is_segment(e) and RC.edit_type(e) in ("ghep", "xoa")]


def _same(rows: list, typ: str) -> list:
    return [x for x in rows if RC.is_segment(x) and RC.row_type(x) == typ]


def contrib1011(r: dict) -> np.ndarray:
    """[k10 ghep, n10 ghep, k10 xoa, n10 xoa, s11 ghep, n11 ghep] cua MOT tep (Req 11 chi tren thao tac co dong giao, nhu req_check)."""
    c = np.zeros(6)
    rows = RC.live_rows(r)
    for e, typ in _edits03(r):
        same = _same(rows, typ)
        j = 0 if typ == "ghep" else 2
        c[j + 1] += 1
        c[j] += any(RC.edge_ok(e, x, typ) for x in same)
        if typ == "ghep":
            ov = [RC.iou((x["start"], x["end"]), (e["start"], e["end"])) for x in same]
            if ov and max(ov) > 0:
                c[4] += max(ov); c[5] += 1
    return c


def ratios(S: np.ndarray) -> np.ndarray:
    """tong contrib (…, 6) -> (…, 3) = k/n cho 10_ghep, 10_xoa, 11_ghep (NaN khi n = 0)."""
    S = np.asarray(S, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([S[..., 0] / S[..., 1], S[..., 2] / S[..., 3], S[..., 4] / S[..., 5]], -1)


def vi_tri(e: dict, dur: float, kind: str) -> str:
    """Nhom vi tri cua thao tac that: hai_cho (tep 2 cho sua) > mep<=0.55 > mep<=1 > giua 40-50 % > khac."""
    if kind == "da_hai_cho":
        return NHOM[0]
    s, t = float(e["start"]), float(e["end"])
    a, b = (RC.joint_of(e),) * 2 if RC.edit_type(e) == "xoa" else (s, t)
    edge = min(a, dur - b)
    if edge <= MEP:
        return NHOM[1]
    if edge <= MEP2:
        return NHOM[2]
    mid = (s + t) / 2 / dur if dur > 0 else -1
    return NHOM[3] if GIUA[0] <= mid <= GIUA[1] else NHOM[4]


def do_dai(e: dict) -> str:
    """ngan = <= 3 tieng (n_words; khong co thi doan <= 0,6 s), dai = hon."""
    n = e.get("n_words")
    return "ngan" if (n is not None and n <= NGAN_TIENG) or (n is None and float(e["end"]) - float(e["start"]) <= 0.6) else "dai"


def t44(recs: list, dur: dict) -> dict:
    """{(bo, kenh, nhom): [bat dung, moc<=500, n]} - moi thao tac vao mot nhom vi tri va mot nhom do dai."""
    out = defaultdict(lambda: [0, 0, 0])
    for r in recs:
        rows = RC.live_rows(r)
        for e, typ in _edits03(r):
            hit, ok = RC.edit_detected(e, rows), any(RC.edge_ok(e, x, typ) for x in _same(rows, typ))
            for g in (vi_tri(e, dur.get(r["id"], 0.0), r.get("kind", "")), do_dai(e)):
                c = out[(r["set"], typ, g)]
                c[0] += hit; c[1] += ok; c[2] += 1
    return dict(out)


def t49(recs: list) -> dict:
    """{(nhom, lang): [so tep co dong 03, n]}; nhom = benign (tep that bo v6benign) | chi02 (moi thao tac la 02_*); bo tep final 04."""
    out = defaultdict(lambda: [0, 0])
    for r in recs:
        if r.get("final") == "04":
            continue
        ed = (r.get("_m") or {}).get("edits") or []
        g = "benign" if r["set"] == "v6benign" else "chi02" if ed and all(str(e.get("level2", "")).startswith("02") for e in ed) else None
        if g:
            c = out[(g, str((r.get("_m") or {}).get("lang") or LANG.get(r["set"], "?"))[:2])]
            c[0] += any(str(x.get("level2", "")).startswith("03") for x in RC.live_rows(r)); c[1] += 1
    return dict(out)


def boot1011(R0: dict, R1: dict, person: dict, n: int, rng) -> tuple:
    """Bootstrap theo nguoi noi, ghep cap: (gia tri arm (3,), CI arm (3, 2), CI Delta arm - fuse1 (3, 2)). R*: {id: record} cung tap id."""
    grp = defaultdict(list)
    for i in R1:
        grp[person[i]].append(i)
    keys = list(grp)
    G0 = np.array([sum(contrib1011(R0[i]) for i in grp[k]) for k in keys])
    G1 = np.array([sum(contrib1011(R1[i]) for i in grp[k]) for k in keys])
    full = ratios(G1.sum(0))
    if n <= 0 or len(keys) < 2:
        return full, np.full((3, 2), np.nan), np.full((3, 2), np.nan)
    idx = rng.integers(0, len(keys), size=(n, len(keys)))
    W = np.stack([np.bincount(ix, minlength=len(keys)) for ix in idx]).astype(float)
    A, B = ratios(W @ G1), ratios(W @ G0)
    def pct(M):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanpercentile(M, [2.5, 97.5], axis=0).T
    return full, pct(A), pct(A - B)


# ---------------- OOF ----------------
def recs_of(arm: str, items: dict, base: dict, wav: set, limit: int = 0) -> dict:
    """{id: record} cua arm tren tap co wav (natvi / naten / benign), nguong tu tep that natvi / naten co wav (nhu bootstrap_wav.recs_of, them benign)."""
    from v6.boundary import fuse9 as F9
    from v6.product import ghep_thu as GT
    tag = "fuse1"
    if arm != "fuse1":
        p = os.path.join(C.OOF_DIR, f"{arm}.pkl")
        m, miss = GT.merge_frames(base, [("ghep", 0, p, 0), ("xoa", 1, p, 1)], "replace")
        tag = "gt_p4d_" + arm
        pickle.dump(m, open(C.D.tagged(C.D.OOFP, tag), "wb"))
    try:
        ctx = F9.Ctx9(tag, tag, "h2", SETS)
        ctx.real = [i for i in ctx.real if i in wav]
        ids = [i for i in ctx.ids if i in wav]
        if limit:                                                    # smoke: N tep moi (bo, kind)
            seen = defaultdict(int); keep = []
            for i in ids:
                k = (items[i]["set"], items[i]["kind"])
                if seen[k] < limit:
                    seen[k] += 1; keep.append(i)
            ids = keep
        return {r["id"]: r for r in ctx.records(C.OP["f03"], C.OP["freg"], C.OP["fh"], C.OP["ftts"], ids=ids)}
    finally:
        if arm != "fuse1":
            os.remove(C.D.tagged(C.D.OOFP, tag))


def _f(v, d=3) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def _ci(ci) -> str:
    return "-" if not np.isfinite(ci).all() else f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def report(arm: str, R0: dict, R1: dict, items: dict, dur: dict, n_boot: int, note: str) -> str:
    rng = np.random.default_rng(0)
    person = {i: str(items[i]["meta"].get("person") or items[i]["meta"].get("speaker")) for i in R1}
    L = [f"# DINH VI P4 - {arm} vs fuse1 ({note}; ngan sach f03 {C.OP['f03']}, {time.strftime('%d/%m %H:%M')})", "",
         "## (a) Req 10 (moc <= 500 ms, chi tieu >= 0,78) / Req 11 (IoU, chi tieu >= 0,80) tach kenh", "",
         "| bo | chi so | n fuse1 | fuse1 | arm | Delta | CI95 arm | CI95 Delta |", "|---|---|---|---|---|---|---|---|"]
    for s in C.NAT:
        ids = [i for i in R1 if R1[i]["set"] == s]
        if not ids:
            continue
        v0 = ratios(sum(contrib1011(R0[i]) for i in ids))
        n0 = sum(contrib1011(R0[i]) for i in ids)[[1, 3, 5]]
        v1, ci1, cid = boot1011({i: R0[i] for i in ids}, {i: R1[i] for i in ids}, person, n_boot, rng)
        same = arm == "fuse1"
        for k, key in enumerate(K1011):
            L.append(f"| {s} | {key} | {int(n0[k])} | {_f(v0[k])} | {'=' if same else _f(v1[k])} | {'-' if same else _f(v1[k] - v0[k])} | "
                     f"{_ci(ci1[k])} | {'-' if same else _ci(cid[k])} |")
    L += ["", "n = so thao tac that (Req 11: so thao tac ghep CO dong giao, nhu req_check). CI 95 % bootstrap theo nguoi noi"
          f" ({n_boot} lan; '-' = khong boot), ghep cap cung mau cho fuse1 va arm.", "",
          "## (b) T4.4 vi tri moc that x do dai doan sua: % bat dung (edit_detected) / % moc <= 500 ms", "",
          "| bo | kenh | nhom | n | fuse1 bat | fuse1 moc | arm bat | arm moc |", "|---|---|---|---|---|---|---|---|"]
    A0, A1 = t44(list(R0.values()), dur), t44(list(R1.values()), dur)
    for s in C.NAT:
        for typ in ("ghep", "xoa"):
            for g in NHOM:
                c0, c1 = A0.get((s, typ, g)), A1.get((s, typ, g))
                if not c0:
                    continue
                pc = lambda c, k: f"{100 * c[k] / c[2]:.0f} %" if c and c[2] else "-"          # noqa: E731
                L.append(f"| {s} | {typ} | {g} | {c0[2]} | {pc(c0, 0)} | {pc(c0, 1)} | {'=' if arm == 'fuse1' else pc(c1, 0)} | {'=' if arm == 'fuse1' else pc(c1, 1)} |")
    L += ["", f"Nhom vi tri: hai_cho = tep kind da_hai_cho (ca hai thao tac); mep = khoang cach moc toi dau / cuoi tep (xoa: moi noi); giua40-50 = trung diem"
          f" trong {GIUA[0]:.0%}-{GIUA[1]:.0%} do dai tep; khac = con lai. Do dai: ngan = <= {NGAN_TIENG} tieng (n_words), dai = hon. Moi thao tac dem o MOT nhom vi tri va MOT nhom do dai.", "",
          "## (c) T4.9 doi chung: tep KHONG co thao tac 03 bi gan dong 03 (tep final 04 khong tinh)", "",
          "| nhom | lang | n | fuse1 | arm |", "|---|---|---|---|---|"]
    B0, B1 = t49(list(R0.values())), t49(list(R1.values()))
    for key in sorted(B0):
        c0, c1 = B0[key], B1.get(key, [0, 0])
        L.append(f"| {key[0]} | {key[1]} | {c0[1]} | {c0[0]} ({100 * c0[0] / max(c0[1], 1):.1f} %) | "
                 f"{'=' if arm == 'fuse1' else f'{c1[0]} ({100 * c1[0] / max(c1[1], 1):.1f} %)'} |")
    L += ["", "benign = bo v6benign (tep that qua xu ly vo hai, expected 01). chi02 = tep natvi / naten chi co thao tac 02_* (nen_*, giong_*, doi_giong_ai):"
          " dong 03 lam nhan tep thanh 03 (sai). Arm khong co diem cho tep benign (arm_verify chi cham natvi / naten goc) -> cot arm cua benign = fuse1 (merge_frames giu nen)."]
    return "\n".join(L) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["fuse1"])
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="smoke: chi cham N tep moi (bo, kind) (nguong van tu moi tep that co wav)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    items, base = C.items_nat(sets=SETS), C.fuse1()
    wav = {i for i in base if i in items and items[i]["cfg"] == "goc" and items[i]["wav"]}
    dur = {i: len(base[i]) * C.DT for i in wav}
    note = f"tap goc co wav {len(wav)} tep" + (f", SMOKE limit {a.limit}/(bo, kind)" if a.limit else "")
    R0 = recs_of("fuse1", items, base, wav, a.limit)
    for arm in a.arms:
        R1 = R0 if arm == "fuse1" else recs_of(arm, items, base, wav, a.limit)
        R1 = {i: R1[i] for i in R0 if i in R1}
        os.makedirs(C.DEM, exist_ok=True)
        p = os.path.join(C.DEM, f"DINH_VI_{arm}{a.tag}.md")
        open(p, "w", encoding="utf-8").write(report(arm, {i: R0[i] for i in R1}, R1, items, dur, a.boot, note))
        print("->", p, flush=True)


def selftest() -> None:
    E = {"level2": "03_ghep_giong_that", "kind": "segment", "sub": "thay_that", "start": 2.0, "end": 3.0, "n_words": 5}
    X = {"level2": "03_ghep_giong_that", "kind": "segment", "sub": "cat_bo", "start": 0.3, "end": 0.8, "joint": 0.55, "n_words": 2}
    row_g = {"level2": "03_ghep_giong_that", "kind": "segment", "start": 2.2, "end": 3.1, "via": "ranh_gioi_ghep"}
    row_x = {"level2": "03_ghep_giong_that", "kind": "segment", "start": 1.2, "end": 1.7, "via": "ranh_gioi_xoa"}      # cach moi noi 0,65 s > 0,5
    r = {"id": "a", "set": "v6natvi", "kind": "da_hai_cho", "final": "03", "rows": [row_g, row_x], "_m": {"edits": [E, X], "lang": "vi"}}
    c = contrib1011(r)
    assert np.allclose(c, [1, 1, 0, 1, 0.8 / 1.1, 1]), c                      # ghep: mep lech 0,2 / 0,1 -> dat; IoU 0,8/1,1; xoa truot
    assert np.allclose(ratios(c), [1, 0, 0.8 / 1.1])
    assert np.isnan(ratios(np.zeros(6))).all()                               # NaN khi n = 0
    assert vi_tri(E, 10.0, "da_hai_cho") == "hai_cho" and vi_tri(X, 10.0, "xoa_loi") == f"mep<={MEP}"
    assert vi_tri(E, 3.9, "ghep_thay") == f"mep<={MEP2}" and vi_tri(E, 5.5, "ghep_thay") == "giua40-50" and vi_tri(E, 10.0, "ghep_thay") == "khac"
    assert do_dai(E) == "dai" and do_dai(X) == "ngan" and do_dai({"start": 0, "end": 0.5}) == "ngan"
    A = t44([r], {"a": 10.0})
    assert A[("v6natvi", "ghep", "hai_cho")] == [1, 1, 1] and A[("v6natvi", "xoa", "ngan")] == [0, 0, 1]
    b = {"id": "b", "set": "v6benign", "final": "03", "rows": [row_g], "_m": {"edits": [], "lang": "en"}}
    o = {"id": "o", "set": "v6naten", "kind": "nen_cuc_bo", "final": "02", "rows": [{"level2": "02_nen_cuc_bo", "kind": "segment", "start": 1, "end": 2}],
         "_m": {"edits": [{"level2": "02_nen_cuc_bo", "kind": "segment", "start": 1, "end": 2}]}}
    k4 = {"id": "k", "set": "v6benign", "final": "04", "rows": [row_g], "_m": {"edits": []}}
    assert t49([b, o, k4, r]) == {("benign", "en"): [1, 1], ("chi02", "en"): [0, 1]}
    R0 = {"a": r, "b2": {**r, "id": "b2", "rows": []}}
    R1 = {"a": r, "b2": r}
    full, ci, cid = boot1011(R0, R1, {"a": "p1", "b2": "p2"}, 200, np.random.default_rng(0))
    assert np.allclose(full, [1, 0, 0.8 / 1.1]) and cid[0, 0] >= 0 and cid[0, 1] <= 1 and ci.shape == (3, 2)
    print("do_dinh_vi selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
