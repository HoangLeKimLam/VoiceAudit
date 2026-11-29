# -*- coding: utf-8 -*-
"""P4 - h09 pha C1: bo do «lo chu V tuyen tinh» CHI trong lang (dau cong cu fade-ra / fade-vao) -> cot xoa; gop voi t5.
Cau hinh KHOA truoc (dev = p4_catlang_A, thăm dò h09 p3): lang = khung 10 ms < nguong_lang (e2_sua_thuoc), >= 80 ms, tam cach dau / cuoi tep > 0,6 s;
bao |x| 1 ms; day cuc bo o L = 64 / 160 / 320 mau; nhan khi corr(bao, |t - t0|) tren +-L >= 0,8, khong co chuoi so 0 >= 16 mau;
diem = do sau (dB) so trung vi bao cua cho ngung; giu day sau nhat moi cho ngung; ghi vao khung chua day +-1 khung.
Gop (khoa): xoa = max(t5_xoa, thr_t5 * V / thr_V), thr = p99,8 diem max-ca-tep tren tep that cung ngon ngu (vi khong VSS) -> moi nguon 0,2 %.
  python -m experts.P4.lo_chu_v tinh | gop | do | selftest
  -> experts/P4/oof/lo_chu_v.pkl, lo_chu_v_<bo>.pkl ({id: (T,) float16}); t5v.pkl, t5v_<bo>.pkl ({id: (T, 2)}); experts/P4/dem/LO_CHU_V.md"""
from __future__ import annotations

import json
import os
import pickle
import sys
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.ndimage import minimum_filter1d

from experts.P4 import common as C
from experts.P4.e2_sua_thuoc import db10, nguong_lang
from experts.P4.ft3_ghep import BO
from experts.P4.ft3_tron import tep, tron
from v6.boundary import detect as D

SR = 16000
B7 = ("fcombo", "vft3b", "vft3d", "ve3", "vebd", "ve5", "ve4")
BO_V = ("p4_catlang_A",) + BO
Q = 0.998
fk = lambda c: int(round((c / SR - 0.0125) / 0.02))          # noqa: E731 mau -> khung XLS-R


def pauses(x: np.ndarray) -> list:
    e = db10(x); thr = nguong_lang(e); dur = len(x) / SR; out = []; k = 0
    while k < len(e):
        if e[k] < thr:
            a = k
            while k + 1 < len(e) and e[k + 1] < thr:
                k += 1
            if k - a + 1 >= 8 and 0.6 < (a + k + 1) / 200 < dur - 0.6:
                out.append((a * 160, (k + 1) * 160))
        k += 1
    return out


def vscore(x: np.ndarray, a: int, b: int) -> tuple[float, int]:
    """(do sau dB, mau) cua lo chu V sau nhat trong cho ngung [a, b); (0, -1) neu khong co."""
    seg = np.abs(x[a:b].astype(np.float64))
    if len(seg) < 800:
        return 0.0, -1
    env = np.convolve(seg, np.ones(16) / 16, "same") + 1e-9
    med = np.median(env); z = (x[a:b] == 0).astype(np.int8)
    best, bpos = 0.0, -1
    for L in (64, 160, 320):
        if len(seg) < 4 * L:
            continue
        sm = np.convolve(env, np.ones(L // 4) / (L // 4), "same")
        for c in np.nonzero(sm == minimum_filter1d(sm, L))[0]:
            if c - L < 0 or c + L >= len(seg):
                continue
            d = 20 * np.log10(med / env[c - L // 8:c + L // 8 + 1].mean())
            if d <= max(best, 6.0):
                continue
            if np.convolve(z[c - L:c + L], np.ones(16), "valid").max(initial=0) >= 16:
                continue
            if np.corrcoef(env[c - L:c + L + 1], np.abs(np.arange(-L, L + 1)))[0, 1] < 0.8:
                continue
            best, bpos = d, a + c
    return best, bpos


def frame_scores(x: np.ndarray, T: int) -> np.ndarray:
    s = np.zeros(T, np.float32)
    for a, b in pauses(x):
        d, p = vscore(x, a, b)
        if p >= 0:
            k = fk(p)
            lo, hi = max(0, k - 1), min(T, k + 2)
            if lo < hi:
                s[lo:hi] = np.maximum(s[lo:hi], d)
    return s


def _mot(job):
    i, w = job
    try:
        x = sf.read(w, dtype="float32")[0]
        if x.ndim > 1:
            x = x.mean(1)
        fp = os.path.join(D.FR, i + ".npy")
        T = np.load(fp, mmap_mode="r").shape[0] if os.path.exists(fp) else int(len(x) / SR / 0.02)
        return i, frame_scores(x, T).astype(np.float16)
    except Exception as ex:                                              # tep hong -> bo, bao
        print("loi", i, ex, file=sys.stderr)
        return i, None


def jobs_bo(bo: str) -> list:
    out = []
    for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
        if r["meta"].get("lockbox"):
            continue
        w = os.path.normpath(os.path.join(D.V4, r["wav"]))
        if os.path.exists(w):
            out.append((r["id"], w))
    return out


def tinh() -> None:
    it = C.items_nat()
    t5 = pickle.load(open(os.path.join(C.OOF_DIR, "t5.pkl"), "rb"))
    groups = {"": [(i, it[i]["wav"]) for i in t5 if i in it and it[i].get("wav")]}
    groups.update({bo: jobs_bo(bo) for bo in BO_V})
    with Pool(4) as pool:
        for bo, js in groups.items():
            p = os.path.join(C.OOF_DIR, f"lo_chu_v{'_' + bo if bo else ''}.pkl")
            if os.path.exists(p):
                print("co roi", p); continue
            o = {i: s for i, s in pool.imap_unordered(_mot, js, chunksize=8) if s is not None}
            pickle.dump(o, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
            print(bo or "nat", len(o), "/", len(js), flush=True)


def nguong(d: dict, ids: list, col: int | None = None, q: float = Q) -> float:
    m = [float(np.max(np.asarray(d[i], np.float32)[:, col] if col is not None else np.asarray(d[i], np.float32))) for i in ids if i in d]
    return float(np.quantile(m, q))


@lru_cache(None)
def _items() -> dict:
    return C.items_nat()


def that_ids(lang: str) -> list:
    it = _items()
    return [i for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"] and v["meta"].get("lang") == lang
            and not (lang == "vi" and str(v["meta"].get("source")) == "vss")]


def gop1(t5: dict, V: dict, thr: dict, lang_of) -> dict:
    out = {}
    for i, P in t5.items():
        Q_ = np.asarray(P, np.float32).copy()
        v = V.get(i)
        if v is not None:
            tT, tV = thr[lang_of(i)]
            v = np.asarray(v, np.float32)[:len(Q_)]
            Q_[:len(v), 1] = np.maximum(Q_[:len(v), 1], np.minimum(tT * v / tV, 0.999))
        out[i] = Q_.astype(np.float16)
    return out


def gop() -> None:
    it = _items()
    t5 = pickle.load(open(os.path.join(C.OOF_DIR, "t5.pkl"), "rb"))
    V = pickle.load(open(os.path.join(C.OOF_DIR, "lo_chu_v.pkl"), "rb"))
    thr = {lg: (nguong(t5, that_ids(lg), 1), nguong(V, that_ids(lg))) for lg in ("vi", "en")}
    json.dump(thr, open(os.path.join(C.OOF_DIR, "t5v_nguong.json"), "w"))
    print("nguong (t5 xoa, V dB) p99,8:", thr)
    pickle.dump(gop1(t5, V, thr, lambda i: it[i]["meta"]["lang"]), open(os.path.join(C.OOF_DIR, "t5v.pkl"), "wb"))
    for bo in BO:
        pv = os.path.join(C.OOF_DIR, f"lo_chu_v_{bo}.pkl")
        if not (os.path.exists(pv) and all(os.path.exists(tep(a, bo)) for a in B7)):
            print("bo qua", bo); continue
        nap = lambda a: pickle.load(open(tep(a, bo), "rb"))            # noqa: E731
        base = tron([nap("fcombo")], [nap(a) for a in B7])           # cot 0 = ghep fcombo (khong co vfdt5_<bo>), cot 1 = xoa tb 7 ban = xoa t5
        pickle.dump(base, open(os.path.join(C.OOF_DIR, f"t5x_{bo}.pkl"), "wb"))
        lang = {r["id"]: r["meta"].get("lang", "en") for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
        pickle.dump(gop1(base, pickle.load(open(pv, "rb")), thr, lambda i: lang.get(i, "en") if lang.get(i) in ("vi", "en") else "en"),
                    open(os.path.join(C.OOF_DIR, f"t5v_{bo}.pkl"), "wb"))
        print("t5v", bo, len(base))


def do() -> None:
    """THAM DO proxy (khong thay ghep_thu): nguong 0,4 % max-ca-tep tren tep that cung ngon ngu; bat = dinh >= nguong trong +-100 ms quanh moc xoa."""
    it = _items()
    arms = {"t5": pickle.load(open(os.path.join(C.OOF_DIR, "t5.pkl"), "rb")), "t5v": pickle.load(open(os.path.join(C.OOF_DIR, "t5v.pkl"), "rb"))}
    thr = {a: {lg: nguong(d, that_ids(lg), 1, 0.996) for lg in ("vi", "en")} for a, d in arms.items()}
    hit = lambda P, ts, t: any(float(np.asarray(P[max(0, fk(x * SR) - 5):fk(x * SR) + 6, 1], np.float32).max(initial=0)) >= t for x in ts)  # noqa: E731
    fmax = lambda P: float(np.asarray(P, np.float32)[:, 1].max())   # noqa: E731
    L = ["# LO_CHU_V — bộ dò lỗ chữ V trong lặng gộp t5 (h09 pha C1) — **THĂM DÒ proxy**, không thay `ghep_thu`", "",
         "Ngưỡng proxy = p99,6 (0,4 %) điểm max-cả-tệp cột xoá trên tệp thật goc cùng ngôn ngữ (vi không VSS; en mọi nguồn), gộp fold. "
         "Bắt = đỉnh ≥ ngưỡng trong ±100 ms quanh mốc xoá (mỗi mốc). Vu oan = % tệp thật vượt ngưỡng. Tệp dài: dùng ngưỡng clip (không lencal) → vu oan bị đánh giá thấp.",
         "", f"Ngưỡng 0,4 %: {json.dumps({a: {k: round(v, 4) for k, v in d.items()} for a, d in thr.items()})}", "",
         "## natvi / naten goc", "", "| nhóm | n | t5 | t5v |", "|---|---|---|---|"]
    rows = {}
    for i, v in it.items():
        if i not in arms["t5"] or v["set"] not in C.NAT or v["cfg"] != "goc":
            continue
        lg, src = v["meta"]["lang"], str(v["meta"].get("source"))
        if v["real"]:
            key = f"vu oan {lg} {'VSS (dòng c)' if src == 'vss' else src}"
            for a in arms:
                rows.setdefault(key, {}).setdefault(a, []).append(fmax(arms[a][i]) >= thr[a][lg])
            continue
        xs = C.joints2(v["meta"])[1]
        if not xs:
            continue
        sub = [f"xoá {lg} mọi nguồn", f"xoá {lg} {'VSS' if src == 'vss' else 'không VSS'}"]
        for x in xs:
            for key in sub:
                for a in arms:
                    rows.setdefault(key, {}).setdefault(a, []).append(hit(arms[a][i], [x], thr[a][lg]))
    for k in sorted(rows):
        r = rows[k]
        L.append(f"| {k} | {len(r['t5'])} | {np.mean(r['t5'])*100:.1f} % | {np.mean(r['t5v'])*100:.1f} % |")
    L += ["", "## Bộ báo (t5 ở bộ = ghép fcombo + xoá tb 7 bản verify; t5v = + chữ V)", "",
          "| bộ | nhóm | n | t5 | t5v |", "|---|---|---|---|---|"]
    later = []
    for bo in BO:
        p0, p1 = os.path.join(C.OOF_DIR, f"t5x_{bo}.pkl"), os.path.join(C.OOF_DIR, f"t5v_{bo}.pkl")
        if not (os.path.exists(p0) and os.path.exists(p1)):
            continue
        A = {"t5": pickle.load(open(p0, "rb")), "t5v": pickle.load(open(p1, "rb"))}
        rr = {}
        for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")):
            i = r["id"]
            if i not in A["t5"] or r["meta"].get("lockbox"):
                continue
            lg = r["meta"].get("lang") if r["meta"].get("lang") in ("vi", "en") else "en"
            if not r["meta"].get("level2"):
                for a in A:
                    rr.setdefault(f"vu oan {lg}", {}).setdefault(a, []).append(fmax(A[a][i]) >= thr[a][lg])
                continue
            xs = C.joints2(r["meta"])[1]
            bt = r["meta"].get("bien_the") or ""
            for x in xs:
                for key in (f"xoá {lg}", f"xoá {lg} {bt}" if bt else None):
                    if key:
                        for a in A:
                            rr.setdefault(key, {}).setdefault(a, []).append(hit(A[a][i], [x], thr[a][lg]))
        out = later if bo == "p4_suatay_claude" else L
        for k in sorted(rr):
            out.append(f"| {bo} | {k} | {len(rr[k]['t5'])} | {np.mean(rr[k]['t5'])*100:.1f} % | {np.mean(rr[k]['t5v'])*100:.1f} % |")
    L += ["", "## T4.7 `p4_suatay_claude` — CHỈ BÁO (cấu hình đã khoá trước khi xem)", "", "| bộ | nhóm | n | t5 | t5v |", "|---|---|---|---|---|"] + later
    p = os.path.join(C.DEM, "LO_CHU_V.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", p)


def selftest() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, .3, 16000), rng.normal(0, .003, 8000), rng.normal(0, .3, 16000)]).astype(np.float32)
    y = x.copy(); c = 16000 + 4000
    y[c - 64:c] *= np.linspace(1, 0, 64); y[c:c + 64] *= np.linspace(0, 1, 64)       # fade-ra / fade-vao 4 ms trong lang
    a, b = 16000 + 400, 24000 - 400
    d0, _ = vscore(x, a, b); d1, p1 = vscore(y, a, b)
    assert d1 > 15 and abs(p1 - c) < 40 and d0 < d1 - 10, (d0, d1, p1)
    print("lo_chu_v selftest dat", round(d0, 1), round(d1, 1))


if __name__ == "__main__":
    {"tinh": tinh, "gop": gop, "do": do, "selftest": selftest}[sys.argv[1]]()
