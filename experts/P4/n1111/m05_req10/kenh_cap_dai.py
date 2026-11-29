# -*- coding: utf-8 -*-
"""m05_req10 (11/11, pha chay n1111): BAN CHEP cua experts/P4/kenh_cap.py (A2 kenh cap dinh) + CO DO DAI + nen giai ma A1.
Ly do: cong m05 §8 BAI o muc tep dai (CONTEXT #162) -> luat BAI dat truoc: chan A2 chi cho tep <= 20 s, do lai MOT lan, lan nay tren nen A1.
Cau hinh KHOA (khong doi so voi 09/11): ngan sach kenh ghep f03 = don dinh f03 - q2 + cap dinh q2 = 0,1 % (diem B); kenh xoa giu f03.
  Moi: tep dai > DMAX = 20 s -> KHONG kenh cap VA kenh don dinh giu nguyen nguong f03 (dong = giai ma nen, y het khong co A2).
  Nen: giai ma hoc A1 khong_ft (experts/P4/cache/giai_ma_hoc_vft4v_ns004.pkl, mo hinh fold k cho tep fold k; dung chung 3 seed nhu tham do m05).
  So sanh: A1 vs A1 + A2(<= 20 s), cung bound, @ 0,5 %; dai duoi 0,2 / 1 / 2 % (q2 = f03 / 4); 3 dong (bao_3_dong / _en);
  tep dai (thuoc do_tep_dai, giai ma v1); T4.5 (p4_dieukien, p4_dieukien_kenh: % bat dung, giai ma v1 nhu do_dieu_kien).
  Cong = lanes/P4/nghien_cuu_1111/m05_req10.md §8 (khoa truoc). Ket qua -> experts/P4/dem/N1111_M05_REQ10.md.
  python -m experts.P4.n1111.m05_req10.kenh_cap_dai bao [--seeds vft4v vft4vs1 vft4vs2] [--limit N] [--khong-3dong] [--out <md>]
  python -m experts.P4.n1111.m05_req10.kenh_cap_dai selftest"""
from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import re
import sys
import time
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from experts.P4 import common as C

DT = C.DT
Q2, DIEM, DMAX = 0.001, "B", 20.0
TOP, DMIN, DMAX_F, OVL = 8, 15, 250, 0.3          # 8 dinh; cap cach 15-250 khung (0,3-5 s); chong > 30 % -> khong them
ZA1_PKL = os.path.join(C.P4, "cache", "giai_ma_hoc_vft4v_ns004.pkl")
OUT_MD = os.path.join(C.DEM, "N1111_M05_REQ10.md")
BAND = (0.002, 0.01, 0.02)
DAI = ("p4_tepdai_dev_vi", "p4_tepdai_dev_en", "amilong")
DK_SETS = ("p4_dieukien", "p4_dieukien_kenh")


# ---------------- ham thuan (chep nguyen tu kenh_cap.py) ----------------
def diem_cap(P: np.ndarray, diem: str = DIEM) -> tuple:
    """(diem cap tot nhat, (i, j) khung | None) cua mot tep. P: (T, >= 1) - cot 0 ghep, cot 4 doan ghep (can cho 'B')."""
    pk, pr = find_peaks(np.asarray(P[:, 0], float), height=0.02, distance=15)
    o = np.argsort(-pr["peak_heights"])[:TOP]
    pk, h = pk[o], pr["peak_heights"][o]
    best = (0.0, None)
    for a in range(len(pk)):
        for b in range(a + 1, len(pk)):
            i, j = sorted((int(pk[a]), int(pk[b])))
            if not DMIN <= j - i <= DMAX_F:
                continue
            s = float(min(h[a], h[b]))
            if diem == "B":
                s = float(np.sqrt(s * float(np.mean(P[i:j + 1, 4], dtype=np.float64))))
            if s > best[0]:
                best = (s, (i, j))
    return best


def them_cap(rows: list, cap: tuple, tv: float, tg: float, dur: float) -> list:
    """Them dong cap vao rows (dong 03) neu diem >= nguong cap tv va khong chong > 30 % dong ghep san co. tg = nguong don (cho nm)."""
    from v6.boundary import detect as D
    s, ij = cap
    if ij is None or s < tv:
        return rows
    a, b = ij[0] * DT, min(dur, (ij[1] + 1) * DT)
    if any(x.get("via") == "ranh_gioi_ghep" and D._ov((a, b), (x["start"], x["end"])) > OVL for x in rows):
        return rows
    return rows + [{"level2": "03_ghep_giong_that", "kind": "segment", "start": a, "end": b, "p": 1.0, "margin": s - tv,
                    "nm": tg + (s - tv), "via": "ranh_gioi_ghep", "cap": True}]


def cap_dai(rows_thap: list, rows_goc: list, cap: tuple, tv: float, tg: float, dur: float, dmax: float = DMAX) -> list:
    """MOI: tep > dmax -> dong nen o nguong f03 (khong A2); tep <= dmax -> dong o f03 - q2 + dong cap."""
    if dur > dmax:
        return [dict(x) for x in rows_goc]
    return them_cap([dict(x) for x in rows_thap], cap, tv, tg, dur)


# ---------------- va Ctx9 ----------------
def patch(q2: float = Q2, diem: str = DIEM, dmax: float = DMAX):
    """Va F9.Ctx9.rows03 (goi SAU patch nen, vd A1): tep <= dmax = rows03 dang co voi nguong GHEP q - q2 + dong cap o q2;
    tep > dmax = rows03 dang co o nguong q (y nguyen). Tra undo."""
    from v6.boundary import fuse9 as F9
    orig = F9.Ctx9.rows03

    def rows03(self, q: float) -> dict:
        key = ("capdai", q, q2, diem, dmax)
        if key not in self._r3:
            th0, r30 = self.th, self._r3
            self.th = lambda k, v, qq: F9.Ctx9.th(self, k, v, qq - q2 if k == "b0" else qq)   # chi kenh ghep ha ve q - q2
            self._r3 = {}
            try:
                thap = orig(self, q)
            finally:
                self.th, self._r3 = th0, r30
            goc = orig(self, q)
            cache = self.__dict__.setdefault("_cap", {})
            if diem not in cache:
                cache[diem] = {i: diem_cap(self.PB[i], diem) for i in set(self.ids) | set(self.real)}
            tp = self.th(f"cap{diem}", {i: cache[diem][i][0] for i in self.real}, q2)
            tg = self.th("b0", {i: self.mb[i][0] for i in self.real}, q - q2)
            self._r3[key] = {i: cap_dai(thap[i], goc[i], cache[diem][i], self.t(tp, i), self.t(tg, i), len(self.PB[i]) * DT, dmax)
                             for i in self.ids}
        return self._r3[key]
    F9.Ctx9.rows03 = rows03
    return lambda: setattr(F9.Ctx9, "rows03", orig)


def patch_a1():
    from experts.P4.n1011.k07_req10 import req10 as R10
    return R10.patch(None, pickle.load(open(ZA1_PKL, "rb")))


# ---------------- do nat ----------------
def _chi(rs: list) -> dict:
    from experts.P4.do_dinh_vi import contrib1011
    from v6.natural import req_check as RC
    m = RC.metrics(rs)
    sc = [r for r in rs if RC.constraint_reasons(r) is None]             # mau so req_check: bo tep Constraint 04
    S = sum((contrib1011(r) for r in sc), np.zeros(6))
    that = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
    t = [{RC.row_type(x) for x in r["rows"]} for r in that]
    per = {}
    for r in sc:
        c = contrib1011(r)
        per[r["id"]] = (c[0], c[1])
    return {"7a": m["7a"], "7b": m["7b"], "4": m["4"], "10g": S[0] / max(S[1], 1), "10x": S[2] / max(S[3], 1), "11g": S[4] / max(S[5], 1),
            "vg": sum("ghep" in s for s in t), "v03": sum(bool(s & {"ghep", "xoa"}) for s in t), "nt": len(that), "per": per}


def dsel(new: dict, ref: dict, fold: dict, B: int = 2000) -> tuple:
    """Delta Req 10 ghep (mau so req_check), SE bootstrap 2 000 lan theo TEP (ghep cap), so fold +/-."""
    ids = sorted(i for i in ref if ref[i][1] > 0)
    a = np.array([new[i][0] - ref[i][0] for i in ids], float)
    n = np.array([ref[i][1] for i in ids], float)
    W = np.random.default_rng(0).multinomial(len(ids), np.ones(len(ids)) / len(ids), size=B).astype(np.float32)
    d = (W @ a) / np.maximum(W @ n, 1)
    fo = np.array([fold[i] for i in ids])
    return a.sum() / n.sum(), float(d.std()), sum(a[fo == k].sum() > 0 for k in range(5)), sum(a[fo == k].sum() < 0 for k in range(5))


def do_ctx(tag: str, f03: float, band: tuple, limit: int = 0) -> tuple:
    """{(nhan, cap, lg): chi so} cho A1 / A1 + A2(<= 20 s) o f03 va dai duoi (q2 = f / 4). vi = (b) khong VSS, en = toan bo naten."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    sets = {"vi": [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"],
            "en": [i for i in ctx.ids if ctx.items[i]["set"] == "v6naten"]}
    if limit:
        sets = {lg: v[::max(1, len(v) // limit)][:limit] for lg, v in sets.items()}
        ctx.ids = sets["vi"] + sets["en"]
    nd = {lg: sum(len(ctx.PB[i]) * DT > DMAX for i in v) for lg, v in sets.items()}
    res = {}
    for lab, f, q2 in [("A1", f03, Q2)] + [(f"dai {q:g}", q, q / 4) for q in band]:
        for cap in (False, True):
            ctx._r3.clear()
            u1 = patch_a1()
            uc = patch(q2) if cap else (lambda: None)
            try:
                R = {r["id"]: r for r in ctx.records(f, 0.005, 0.0025, 0.0)}
            finally:
                uc(); u1()
            for lg, ids in sets.items():
                rs = [R[i] for i in ids]
                k = (lab, cap, lg)
                res[k] = {"all": _chi(rs)}
                if lab == "A1":
                    res[k].update({fo: _chi([r for r in rs if ctx.fold[r["id"]] == fo]) for fo in range(5)})
            print(f"  {tag} {lab} cap={cap}: vi R10g {res[(lab, cap, 'vi')]['all']['10g']:.4f} en {res[(lab, cap, 'en')]['all']['10g']:.4f}", flush=True)
    fold = dict(ctx.fold)
    del ctx; gc.collect()
    return res, fold, nd


# ---------------- tep dai (thuoc do_tep_dai) ----------------
def _nguong_cap(nat: dict, f1n: dict, real: dict, q2: float, diem: str) -> dict:
    capn = {i: diem_cap(np.c_[np.asarray(nat[i], np.float32)[:, :1], np.asarray(f1n[i], np.float32)[:, 1:5]], diem)[0]
            for i in real if i in nat and i in f1n and len(nat[i]) == len(f1n[i])}
    tp = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            v = [capn[i] for i, (l, fo) in real.items() if i in capn and l == lg and fo != f]
            tp[(lg, f)] = float(np.quantile(v, 1 - q2))
    return tp


def _real_nat(items: dict) -> dict:
    return {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and str(it["meta"].get("source")) != "vss"}


def tep_dai(bo: str, arm: str, q: float, q2: float = Q2, diem: str = DIEM, dmax: float = DMAX) -> dict:
    """Nhu kenh_cap.tep_dai (giai ma v1, nguong ngan sach q tu tep that ngan (b) fold khac) + CO DO DAI: tep > dmax giu dong v1.
    Tra {(che_do, nhom): [k, n]}."""
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.do_tep_dai import NAT
    from v6.natural import req_check as RC
    items = C.items_nat()
    real = _real_nat(items)
    f1n = C.fuse1()
    nat = {i: v[:, :2] for i, v in f1n.items()} if arm == "fuse1" else pickle.load(open(os.path.join(C.OOF_DIR, f"{NAT.get(arm, arm)}.pkl"), "rb"))
    sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl"), "rb"))
    f1b = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
    th_q, th_1 = DK.nguong(nat, real, q), DK.nguong(nat, real, q - q2)
    tp = _nguong_cap(nat, f1n, real, q2, diem)
    recs = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
    out = defaultdict(lambda: [0, 0])
    for r in recs:
        i = r["id"]
        if i not in sc:
            continue
        P = np.asarray(sc[i], np.float32)
        key = (r["meta"]["lang"], C.D.person_fold(r["meta"]))
        dur = len(P) * DT
        base = C.D.decode_file(P, th_q[key], dur)
        rows1 = base
        if dur <= dmax:
            out[("ngan", "tep")][0] += 1
            rows1 = C.D.decode_file(P, (th_1[key][0], th_q[key][1]), dur)
            if i in f1b and len(f1b[i]) == len(P):
                rows1 = them_cap(rows1, diem_cap(np.c_[P[:, :1], np.asarray(f1b[i], np.float32)[:, 1:5]], diem), tp[key], th_1[key][0], dur)
        out[("ngan", "tep")][1] += 1
        e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        for mode, rows in (("v1", base), ("v1+cap", rows1)):
            rows = [{**x, "kind": "segment"} for x in rows]
            if not e03:
                out[(mode, "vu_oan")][1] += 1
                out[(mode, "vu_oan")][0] += bool(rows)
            for e in e03:
                t = RC.edit_type(e)
                out[(mode, t)][1] += 1
                out[(mode, t)][0] += RC.edit_detected(e, rows)
    return dict(out)


# ---------------- T4.5 (thuoc do_dieu_kien, giai ma v1) ----------------
def do_dk(bo: str, arm: str, q: float, q2: float = Q2, diem: str = DIEM, dmax: float = DMAX) -> tuple:
    """(ket v1, ket v1+cap, so tep dieu kien thieu cot 4) - ket nhu do_dieu_kien: [{cond, lang, op, bat, bao, id}].
    Diem (T, 2): <arm>.pkl (tep nat: goc + tep that dat nguong) + <arm>_<bo>.pkl; cot 4: fuse1 nat / fuse1_<bo>.pkl.
    Nguong tu tep that nat KHONG VSS (nhu tep_dai / dong (b))."""
    from experts.P4 import do_dieu_kien as DK
    from v6.natural import req_check as RC
    items = C.items_nat()
    real = _real_nat(items)
    nat = pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}.pkl"), "rb"))
    f1n = C.fuse1()
    sc = pickle.load(open(os.path.join(C.OOF_DIR, f"{arm}_{bo}.pkl"), "rb"))
    f1b = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
    th_q, th_1 = DK.nguong(nat, real, q), DK.nguong(nat, real, q - q2)
    tp = _nguong_cap(nat, f1n, real, q2, diem)
    dk = [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]
    ket, seen, thieu = {"v1": [], "v1+cap": []}, set(), 0
    for r in dk:
        if r["src"] not in nat:
            continue
        key = (r["meta"]["lang"], C.D.person_fold(r["meta"]))
        eds = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        for cond, i, P, F in (("goc", r["src"], nat.get(r["src"]), f1n.get(r["src"])),
                              (r["id"][:-len(r["src"]) - 1].split("_", 1)[1], r["id"], sc.get(r["id"]), f1b.get(r["id"]))):
            if P is None or (cond, i) in seen:
                continue
            seen.add((cond, i))
            P = np.asarray(P, np.float32)[:, :2]
            dur = len(P) * DT
            base = C.D.decode_file(P, th_q[key], dur)
            rows1 = base
            if dur <= dmax:
                rows1 = C.D.decode_file(P, (th_1[key][0], th_q[key][1]), dur)
                if F is not None and len(F) == len(P):
                    rows1 = them_cap(rows1, diem_cap(np.c_[P[:, :1], np.asarray(F, np.float32)[:, 1:5]], diem), tp[key], th_1[key][0], dur)
                else:
                    thieu += 1
            for mode, rows in (("v1", base), ("v1+cap", rows1)):
                rows = [{**x, "kind": "segment"} for x in rows]
                ket[mode].append({"cond": cond, "lang": key[0], "op": DK.op_of(r["kind"]), "id": i, "bao": bool(rows),
                                  "bat": all(RC.edit_detected(e, rows) for e in eds) if eds else None})
    return ket["v1"], ket["v1+cap"], thieu


def _agg(ket: list) -> dict:
    a = defaultdict(lambda: [0, 0])
    for k in ket:
        x = a[(k["cond"], k["lang"], k["op"])]
        x[1] += 1
        x[0] += bool(k["bao"] if k["op"] == "that" else k["bat"])
    return a


# ---------------- 3 dong ----------------
def ba_dong(tag: str, f03: float, cap: bool) -> tuple:
    """(dong md vi, dong md en, {nhan dong: [(k, n), ...]}) cua bao_3_dong / bao_3_dong_en duoi A1 (+ A2 <= 20 s)."""
    from experts.P4 import bao_3_dong as B3
    from experts.P4 import bao_3_dong_en as B3E
    out, so = [], {}
    u1 = patch_a1()
    uc = patch() if cap else (lambda: None)
    try:
        for mod, nm in ((B3, "vi"), (B3E, "en")):
            p = os.path.join(C.DEM, f".m05_3dong_{tag}_{int(cap)}_{nm}.md")
            sys.argv = [nm, "--bound", tag, "--f03", str(f03), "--out", p]
            mod.main()
            rows = [l for l in open(p, encoding="utf-8").read().splitlines() if l.startswith("|")]
            os.remove(p)
            out.append(rows)
            for l in rows:
                m = re.match(r"^\| \((a|b|c|b1|b2)\)", l)
                if m:
                    so[f"{nm} ({m.group(1)})"] = [tuple(map(int, x)) for x in re.findall(r"(\d+)/(\d+)", l.split("|")[2])]
    finally:
        uc(); u1()
    return out[0], out[1], so


# ---------------- bao + cong ----------------
def _f(v) -> str:
    return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"


def bao(seeds: list, f03: float, out_md: str, limit: int = 0, ba: bool = True, dai: bool = True, dk: bool = True) -> bool:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    L = [f"# N1111 M05 — A2 kênh cặp CHỈ tệp ≤ {DMAX:g} s, trên nền A1 ({time.strftime('%d/%m %H:%M')}{'; SMOKE limit %d' % limit if limit else ''})", "",
         f"Luật BẠI của m05 §8 (CONTEXT #162): chặn A2 cho tệp ≤ {DMAX:g} s, đo lại MỘT lần trên nền A1. Cấu hình khoá: đơn đỉnh {f03 - Q2:.2%} + cặp {Q2:.2%} (điểm {DIEM}) "
         f"cho tệp ≤ {DMAX:g} s; tệp dài hơn giữ nguyên dòng nền @ {f03:.2%}; kênh xoá {f03:.2%}.",
         f"Nền = giải mã học A1 khong_ft (`{os.path.relpath(ZA1_PKL, C.BASE)}`, mô hình fold k cho tệp fold k, dùng chung 3 seed). "
         "Req 10 / 11 theo mẫu số req_check (bỏ tệp Constraint 04). vi = (b) không VSS; en = toàn bộ naten. Mã: `experts/P4/n1111/m05_req10/kenh_cap_dai.py`.", ""]
    G = {"d": {}, "duoi": defaultdict(list), "b7": [], "r11": defaultdict(list), "vo": {}, "dai": [], "dk": defaultdict(list), "r10en": []}
    for s in seeds:
        tag = f"gt_p4_{s}_ns005"
        R, fold, nd = do_ctx(tag, f03, BAND, limit)
        L += [f"## {s} (`{tag}`) — tệp > {DMAX:g} s trong bộ chấm (giữ nguyên dòng nền): vi {nd['vi']}, en {nd['en']}", "",
              "| lang | chế độ | 7a | 7b | Req 4 | Req 10 ghép | Req 10 xoá | Req 11 ghép | vu oan ghép / 03 trên tệp thật |", "|---|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for cap in (False, True):
                x = R[("A1", cap, lg)]["all"]
                L.append(f"| {lg} | {'A1+A2≤20s' if cap else 'A1'} | {_f(x['7a'])} | {_f(x['7b'])} | {_f(x['4'])} | {_f(x['10g'])} | {_f(x['10x'])} | {_f(x['11g'])} | {x['vg']} / {x['v03']} trên {x['nt']} |")
        L += ["", "Δ Req 10 ghép (SE bootstrap 2 000 lần theo tệp) · fold dương / âm · Δ theo fold (7a / 10g / 11g):", ""]
        for lg in ("vi", "en"):
            a, c = R[("A1", False, lg)], R[("A1", True, lg)]
            d = dsel(c["all"]["per"], a["all"]["per"], fold)
            G["d"][(s, lg)] = d
            G["b7"].append(c["all"]["7b"] - a["all"]["7b"])
            G["r11"][lg].append(c["all"]["11g"] - a["all"]["11g"])
            fo = " · ".join(f"f{k} {c[k]['7a'] - a[k]['7a']:+.3f}/{c[k]['10g'] - a[k]['10g']:+.3f}/{c[k]['11g'] - a[k]['11g']:+.3f}" for k in range(5))
            L.append(f"- {lg}: Δ {d[0]:+.4f} (SE {d[1]:.4f}) {d[2]}+/{d[3]}− · {fo}")
            if lg == "en":
                G["r10en"].append(c["all"]["10g"])
        L += ["", "| f03 (q2 = f03/4) | lang | 7a A1 → +A2 | Req 10 ghép A1 → +A2 | vu oan ghép / 03 |", "|---|---|---|---|---|"]
        for q in BAND:
            for lg in ("vi", "en"):
                a, c = R[(f"dai {q:g}", False, lg)]["all"], R[(f"dai {q:g}", True, lg)]["all"]
                G["duoi"][(q, lg)].append(c["10g"] - a["10g"])
                L.append(f"| {q:.2%} | {lg} | {_f(a['7a'])} → {_f(c['7a'])} | {_f(a['10g'])} → {_f(c['10g'])} | {a['vg']}/{a['v03']} → {c['vg']}/{c['v03']} |")
        L.append("")
        if ba:
            for cap in (False, True):
                vi_, en_, so = ba_dong(tag, f03, cap)
                G["vo"][(s, cap)] = so
                L += [f"**3 dòng — {'A1+A2≤20s' if cap else 'A1'} — vi**", ""] + vi_ + ["", f"**3 dòng — {'A1+A2≤20s' if cap else 'A1'} — en**", ""] + en_ + [""]
        if dai:
            L += [f"**Tệp dài (thước do_tep_dai, giải mã v1, ngân sách {f03:.1%}) — arm {s}**", "", "| bộ | nhóm | v1 | v1+A2≤20s |", "|---|---|---|---|"]
            for bo in DAI:
                if not os.path.exists(os.path.join(C.OOF_DIR, f"{s}_{bo}.pkl")):
                    L.append(f"| {bo} | (thiếu {s}_{bo}.pkl) | | |"); continue
                T = tep_dai(bo, s, f03)
                for g in ("ghep", "xoa", "vu_oan"):
                    a_, c_ = T.get(("v1", g), [0, 0]), T.get(("v1+cap", g), [0, 0])
                    if a_[1]:
                        L.append(f"| {bo} | {g} | {a_[0]} / {a_[1]} = {a_[0] / a_[1]:.0%} | {c_[0]} / {c_[1]} = {c_[0] / c_[1]:.0%} |")
                        if g == "vu_oan":
                            G["dai"].append((bo, s, c_[0] - a_[0]))
                ng = T.get(("ngan", "tep"), [0, 0])
                L.append(f"| {bo} | tệp ≤ {DMAX:g} s (có A2) | {ng[0]} / {ng[1]} | |")
            L.append("")
        if dk:
            for bo in DK_SETS:
                if not os.path.exists(os.path.join(C.OOF_DIR, f"{s}_{bo}.pkl")):
                    L += [f"(T4.5 {bo}: thiếu {s}_{bo}.pkl)", ""]; continue
                from experts.P4 import do_dieu_kien as DK
                k0, k1, thieu = do_dk(bo, s, f03)
                a0, a1 = _agg(k0), _agg(k1)
                for key in a0:
                    if key[2] != "that" and a0[key][1]:
                        G["dk"][(bo,) + key].append(a1[key][0] / a1[key][1] - a0[key][0] / a0[key][1])
                L += [f"**T4.5 {bo} — {s}** (giải mã v1, ngưỡng tệp thật nat không VSS; tệp điều kiện ≤ {DMAX:g} s thiếu cột 4 → không A2: {thieu})", ""]
                for nm, k in (("v1", k0), ("v1+A2≤20s", k1)):
                    L += [f"_{nm}_", ""] + [l for l in DK.bang(k, f"{s} {bo} {nm}").splitlines() if l.startswith("|")] + [""]
        print(f"{s} xong {time.time() - t0:.0f}s", flush=True)
    # ---- cong khoa truoc (m05 §8) ----
    ok_seed = sum(all(G["d"][(s, lg)][0] - 2 * G["d"][(s, lg)][1] > 0 for lg in ("vi", "en")) for s in seeds)
    c1 = ok_seed >= 2
    duoi = {k: float(np.mean(v)) for k, v in G["duoi"].items()}
    c2 = all(duoi[(q, lg)] >= 0 for q in (0.002, 0.01) for lg in ("vi", "en"))
    c3 = all(abs(x) <= 0.002 for x in G["b7"]) and all(np.mean(v) >= 0 for v in G["r11"].values())
    c4, ghi4 = None, "không đo (--khong-3dong)"
    if ba:
        g = lambda s, cap, k, j=0: G["vo"][(s, cap)].get(k, [(0, 0)])[j][0]                      # noqa: E731
        db = sum(g(s, True, "vi (b)") - g(s, False, "vi (b)") for s in seeds)
        tho = [g(s, True, "en (b1)", 0) for s in seeds]
        dxl = [g(s, True, "en (b1)", 1) - g(s, False, "en (b1)", 1) for s in seeds]
        dc = [g(s, True, "vi (c)") - g(s, False, "vi (c)") for s in seeds]
        c4 = db <= 2 and all(t == 0 for t in tho) and all(x <= 1 for x in dxl) and all(x <= 2 for x in dc)
        ghi4 = f"(b) Σ3 seed Δ {db:+d}; en thô {tho}/53; en đã xử lý Δ {dxl}; (c) VSS Δ {dc}"
    c5a = all(x <= 0 for _, _, x in G["dai"]) if dai else None
    dkm = {k: float(np.mean(v)) for k, v in G["dk"].items()}
    xau = min(dkm.items(), key=lambda kv: kv[1]) if dkm else (None, 0.0)
    c5b = (xau[1] >= -0.02) if dk else None
    tb_en = float(np.mean(G["r10en"]))
    dat_en = tb_en >= 0.78 and sum(x >= 0.78 for x in G["r10en"]) >= 2
    ok = all(x is not False for x in (c1, c2, c3, c4, c5a, c5b)) and None not in (c4, c5a, c5b)
    f = lambda b: "—" if b is None else "✅" if b else "❌"  # noqa: E731
    L += ["## Cổng khoá trước (m05 §8; A1 + A2≤20s so A1, cùng seed nền)", "",
          f"1. Req 10 ghép Δ − 2SE > 0 cả vi lẫn en ở ≥ 2/3 seed: {ok_seed}/{len(seeds)} {f(c1)}",
          "2. Đuôi TB 3 seed Δ Req 10 ghép ≥ 0 ở 0,2 % / 1 %: " + " · ".join(f"{q:.1%} {lg} {duoi[(q, lg)]:+.4f}" for q in BAND for lg in ("vi", "en")) + f" {f(c2)}",
          f"3. 7b |Δ| ≤ 0,002 (Δ {[round(x, 4) for x in G['b7']]}); Req 11 ghép TB Δ ≥ 0 (vi {np.mean(G['r11']['vi']):+.4f}, en {np.mean(G['r11']['en']):+.4f}) {f(c3)}",
          f"4. Vu oan: {ghi4} {f(c4)}",
          f"5a. Tệp dài vu oan không tăng: {[(b, s, x) for b, s, x in G['dai']]} {f(c5a)}",
          f"5b. T4.5 không ô (bộ, điều kiện, ngôn ngữ, thao tác) nào giảm > 0,02 (TB 3 seed); xấu nhất {xau[0]} {xau[1]:+.3f} {f(c5b)}", "",
          f"**CỔNG: {'ĐẠT' if ok else 'BẠI'}** · Req 10 ghép en A1+A2≤20s @ {f03:.1%}: {' / '.join(f'{x:.3f}' for x in G['r10en'])} (TB {tb_en:.3f}) → "
          f"{'ĐẠT ≥ 0,78 (TB và ≥ 2/3 seed)' if dat_en else 'CHƯA ĐẠT 0,78 (luật báo: TB ≥ 0,78 và ≥ 2/3 seed)'}", ""]
    open(out_md, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", out_md)
    return ok


def selftest() -> None:
    P = np.zeros((500, 6), np.float32)
    P[100, 0] = 0.5; P[180, 0] = 0.4; P[100:181, 4] = 0.9; P[400, 0] = 0.6          # cap 100-180 (1,6 s) co doan ghep; dinh le 400
    s, ij = diem_cap(P, "B")
    assert ij == (100, 180) and abs(s - np.sqrt(0.4 * 0.9)) < 1e-3, (s, ij)
    rows = them_cap([], (s, ij), 0.5, 0.9, 10.0)
    assert len(rows) == 1 and abs(rows[0]["start"] - 2.0) < 1e-9 and rows[0]["via"] == "ranh_gioi_ghep"
    g = {"via": "ranh_gioi_ghep", "start": 1.9, "end": 3.7}
    assert them_cap([g], (s, ij), 0.5, 0.9, 10.0) == [g]
    # MOI: co do dai
    thap, goc = [{"via": "ranh_gioi_xoa", "start": 5.0, "end": 5.5}], [{"via": "ranh_gioi_ghep", "start": 7.0, "end": 7.5}]
    assert cap_dai(thap, goc, (s, ij), 0.5, 0.9, 25.0) == goc                       # tep 25 s > 20 s -> dong nen, khong cap
    r = cap_dai(thap, goc, (s, ij), 0.5, 0.9, 10.0)
    assert len(r) == 2 and r[0] == thap[0] and r[1].get("cap")                       # tep 10 s -> dong nguong thap + cap
    print("kenh_cap_dai selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["bao", "selftest"])
    ap.add_argument("--seeds", nargs="+", default=["vft4v", "vft4vs1", "vft4vs2"])
    ap.add_argument("--f03", type=float, default=0.005)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT_MD)
    ap.add_argument("--khong-3dong", dest="ba", action="store_false")
    ap.add_argument("--khong-dai", dest="dai", action="store_false")
    ap.add_argument("--khong-dk", dest="dk", action="store_false")
    ap.add_argument("--dat", default="", help="tep danh dau: ghi DAT / BAI")
    a = ap.parse_args()
    if a.buoc == "selftest":
        selftest()
    else:
        ok = bao(a.seeds, a.f03, a.out, a.limit, a.ba, a.dai, a.dk)
        if a.dat:
            open(a.dat, "w").write("DAT\n" if ok else "BAI\n")
