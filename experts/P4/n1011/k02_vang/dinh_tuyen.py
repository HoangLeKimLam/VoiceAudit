# -*- coding: utf-8 -*-
"""k02_vang K3 — BO DINH TUYEN THEO VANG (de xuat k03 §2 y 1): uoc luong vang MU tu am thanh (logistic tren 9 dac trung bao song, hoc tren tep THAT
natvi / naten kho vs CHINH chung nhan chap rir_bank_day — KHONG hoc / hieu chuan tren p4_dieukien). Tep bi danh dau vang: bo TCN + verify, dung FT-4v
rieng qua anh xa phan vi (max tep FT-4v tren tep that + rir_bank_day -> max tep vft4v tren tep that kho, moi ngon ngu, fold khac) de nguong chung
(tu tep that kho) giu nguyen ti le vu oan. Tep khong vang: giu vft4v. Moi buoc OOF theo person_fold.
  cham  (GPU): CUDA_VISIBLE_DEVICES=k .venv/bin/python experts/P4/n1011/k02_vang/dinh_tuyen.py cham [--limit N --ten smoke]
        -> experts/P4/cache/n1011_k02_vang/vang_that_<ten>.pkl {id: (FT-4v (T,6) f16, dac trung ban vang)}
  dung  (CPU): .venv/bin/python experts/P4/n1011/k02_vang/dinh_tuyen.py dung [--limit N --ten smoke]
        -> experts/P4/oof/k02_vang_rt.pkl + k02_vang_rt_<bo>.pkl (ten smoke: chi cache/) + cong -> cache/.../rt.ok|rt.bai + bang_k02_vang_rt_cong.md
  .venv/bin/python experts/P4/n1011/k02_vang/dinh_tuyen.py selftest"""
import argparse
import collections
import json
import os
import pickle
import sys
import zlib

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
import numpy as np  # noqa: E402

SR = 16000
OD = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang")
BO = ("p4_dieukien", "p4_dieukien_kenh", "p4_that_ngoai_icsi", "amilong")
CONDS = ("goc", "vang03", "vang06", "vang10", "chong", "on10", "on25", "opus24", "mp3_32")


def dac_trung(x: np.ndarray) -> np.ndarray:
    """9 dac trung bao song 10 ms (ham thuan): vang lap khoang lang (dai dong nho), lam bao song tron (tu tuong quan cao), han che toc do tat."""
    from scipy.signal import stft
    x = np.asarray(x, np.float64)
    _, _, Z = stft(x, SR, nperseg=400, noverlap=240, boundary=None)
    P = np.abs(Z) ** 2
    fr = np.fft.rfftfreq(400, 1 / SR)
    ed = np.geomspace(100, 7000, 9)
    E = np.stack([10 * np.log10(P[(fr >= a) & (fr < b)].sum(0) + 1e-10) for a, b in zip(ed[:-1], ed[1:])])
    e = 10 * np.log10(P.sum(0) + 1e-10)
    loud = e > np.quantile(e, 0.5)

    def ac(k):
        return float(np.mean([np.corrcoef(b[:-k], b[k:])[0, 1] for b in E])) if E.shape[1] > k + 2 else 0.0
    d = np.diff(e)
    return np.array([np.quantile(e, .95) - np.quantile(e, .10), np.mean(np.quantile(E, .95, 1) - np.quantile(E, .10, 1)),
                     np.quantile(e, .5) - np.quantile(e, .10), ac(5), ac(20), ac(50), np.quantile(d, .02), np.quantile(d, .98),
                     float(np.mean(E[6:, loud].mean(0) - E[:2, loud].mean(0))) if loud.any() else 0.0], np.float32)


def doc(w: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(w, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    assert sr == SR, (w, sr)
    return x


def bank():
    B = np.load(os.path.join(KHO, "experts", "P4", "cache", "rir_bank_day.npz"), allow_pickle=True)
    return B["h"]


def tep_that():
    """{id: (wav, lang, fold)} tep that natvi / naten cfg goc."""
    from experts.P4 import common as C
    it = C.items_nat()
    return {i: (v["wav"], v["meta"]["lang"], v["fold"]) for i, v in it.items()
            if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"] and v.get("wav") and os.path.exists(v["wav"])}


def cham(limit: int, ten: str) -> None:
    from experts.P4 import sinh_dieu_kien as SD
    real = tep_that()
    ids = sorted(real)[:limit] if limit else sorted(real)
    H = bank()
    sys.path.insert(1, os.path.join(KHO, "experts", "P4"))
    import ft3 as F3  # noqa: E402  (sau khi da lay tep)
    import torch
    FTM = F3.FTM
    FTM.cap_gpu_memory(); FTM.T.set_regions(2)
    out = {}
    for k in range(5):
        mine = [i for i in ids if real[i][2] == k]
        if not mine:
            continue
        sd = torch.load(os.path.join(FTM.CDIR, f"ft_ft4v_f{k}.pt"), map_location="cpu", weights_only=True)
        model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
        assert not model.load_state_dict(sd, strict=False).unexpected_keys
        for i in mine:
            rng = np.random.default_rng(zlib.crc32(i.encode()))
            y = SD.vang(doc(real[i][0]), np.asarray(H[rng.integers(len(H))], np.float32)).astype(np.float32)
            with torch.no_grad():
                p = FTM.infer_file(model, y)
            if p is not None and np.isfinite(p).all():
                out[i] = (np.stack([F3.D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16), dac_trung(y))
        print(f"fold {k}: {len(mine)} tep", flush=True)
    os.makedirs(OD, exist_ok=True)
    pickle.dump(out, open(os.path.join(OD, f"vang_that_{ten}.pkl"), "wb"))
    print(f"{len(out)} tep that + rir_bank_day -> vang_that_{ten}.pkl")


def anh_xa(src: np.ndarray, dst: np.ndarray):
    """ham don dieu: phan vi cua src -> phan vi cua dst (ham thuan)."""
    q = np.linspace(0, 1, 201)
    a, b = np.maximum.accumulate(np.quantile(src, q)), np.quantile(dst, q)
    a = a + np.arange(len(a)) * 1e-7                                 # tang chat cho interp
    return lambda s: np.interp(s, a, b).astype(np.float32)


def dung(limit: int, ten: str) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from experts.P4 import common as C
    from experts.P4 import do_dieu_kien as DK
    from experts.P4 import ft3_ghep as G
    VT = pickle.load(open(os.path.join(OD, f"vang_that_{ten}.pkl"), "rb"))
    real = tep_that()
    it = C.items_nat()
    L = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, n + ".pkl"), "rb"))
    V = {"nat": L("vft4v"), **{b: L(f"vft4v_{b}") for b in BO}}
    FT = {"nat": G.nap_fold("ft4v", None), **{b: G.nap_fold("ft4v", b) for b in BO}}
    info = {}                                                         # id -> (wav, lang, fold)
    for i in V["nat"]:
        if i in it and it[i].get("wav"):
            info[i] = (it[i]["wav"], it[i]["meta"]["lang"], it[i]["fold"])
    man = {}
    for b in BO[:3]:
        man[b] = json.load(open(os.path.join(C.BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8"))
        for r in man[b]:
            info[r["id"]] = (os.path.normpath(os.path.join(C.D.V4, r["wav"])), r["meta"].get("lang", "en"), C.D.person_fold(r["meta"]))
    for i in V["amilong"]:
        if i in it and it[i].get("wav"):
            info[i] = (it[i]["wav"], "en", it[i]["fold"])
    if limit:                                                         # smoke: it tep moi nhom
        keep = set(list(VT)[:limit]) | {i for g in V.values() for i in list(g)[:limit]}
        info = {i: v for i, v in info.items() if i in keep}
    fp = os.path.join(OD, f"dactrung_{ten}.pkl")
    F = pickle.load(open(fp, "rb")) if os.path.exists(fp) else {}
    for n, (i, (w, _, _)) in enumerate(info.items()):
        if i not in F and os.path.exists(w):
            try:
                F[i] = dac_trung(doc(w))
            except Exception as ex:  # noqa: BLE001
                print("bo", i, ex)
        if n % 2000 == 1999:
            print(f"  dac trung {n + 1}/{len(info)}", flush=True); pickle.dump(F, open(fp, "wb"))
    pickle.dump(F, open(fp, "wb"))
    # bo dinh tuyen + anh xa theo fold
    pv, MAP = {}, {}
    rr = [i for i in real if i in F and i in VT]
    for k in range(5):
        tr = [i for i in rr if real[i][2] != k]
        if len(tr) < 10:
            continue
        X = np.stack([F[i] for i in tr] + [VT[i][1] for i in tr]); y = np.r_[np.zeros(len(tr)), np.ones(len(tr))]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X, y)
        te = [i for i, v in info.items() if v[2] == k and i in F]
        if te:
            pv.update(zip(te, m.predict_proba(np.stack([F[i] for i in te]))[:, 1]))
        for lg in ("vi", "en"):
            t2 = [i for i in tr if real[i][1] == lg and i in V["nat"]]
            if len(t2) >= 5:
                MAP[(k, lg)] = [anh_xa(np.array([VT[i][0][:, c].astype(np.float32).max() for i in t2]),
                                       np.array([np.asarray(V["nat"][i], np.float32)[:, c].max() for i in t2])) for c in (0, 1)]
    out = {}
    for g in V:
        o = {}
        for i, v in V[g].items():
            v = np.asarray(v, np.float32)
            if i in info and pv.get(i, 0) >= 0.5 and i in FT[g] and (info[i][2], info[i][1]) in MAP:
                f = np.asarray(FT[g][i], np.float32)[:, :2]; T = len(v)
                f = np.pad(f, ((0, max(0, T - len(f))), (0, 0)))[:T]
                mp = MAP[(info[i][2], info[i][1])]
                v = np.stack([mp[c](f[:, c]) for c in (0, 1)], 1)
            o[i] = v.astype(np.float16)
        out[g] = o
    # cong: do lap lai do_dieu_kien (nguong tep that kho fold khac) tren p4_dieukien + vu oan ICSI / amilong, so vft4v
    realn = {i: (it[i]["meta"]["lang"], it[i]["fold"]) for i in real}
    R = {}
    for nm, S in (("vft4v", V), ("rt", out)):
        sc = {**S["nat"], **S["p4_dieukien"], **S["p4_that_ngoai_icsi"], **S["amilong"]}
        th = DK.nguong(sc, realn)
        agg, seen = collections.defaultdict(lambda: [0, 0]), set()
        for r in man["p4_dieukien"]:
            cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
            lg, f, op = r["meta"]["lang"], C.D.person_fold(r["meta"]), DK.op_of(r["kind"])
            o = "ghep" if op in ("thay", "chen") else op
            for cc, i in (("goc", r["src"]), (cond, r["id"])):
                if i in sc and (cc, i) not in seen:
                    seen.add((cc, i)); bat, bao = DK.cham_tep(sc[i], th[(lg, f)], r["meta"])
                    a = agg[(cc, lg, o)]; a[1] += 1; a[0] += bool(bao if o == "that" else bat)
        for b, lg in (("p4_that_ngoai_icsi", "en"), ("amilong", "en")):
            for i in S[b]:
                if i in info:
                    a = agg[(b, lg, "that")]; a[1] += 1; a[0] += bool(DK.cham_tep(sc[i], th[(lg, info[i][2])], {"edits": []})[1])
        R[nm] = agg
    tuyen = collections.defaultdict(list)
    for r in man["p4_dieukien"]:
        cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
        if r["id"] in pv:
            tuyen[cond].append(pv[r["id"]] >= 0.5)
    tuyen["tep that kho nat"] = [pv[i] >= 0.5 for i in real if i in pv]
    tuyen["tep sua kho nat"] = [pv[i] >= 0.5 for i in V["nat"] if i in pv and i not in real]
    for b in BO[1:]:
        tuyen[b] = [pv[i] >= 0.5 for i in V[b] if i in pv]
    rt = lambda nm, k: (lambda v: v[0] / v[1] if v[1] else float("nan"))(R[nm].get(k, [0, 0]))
    Lm = [f"# k02 K3 bộ định tuyến theo vang — cổng (ten {ten}; ngưỡng tệp thật khô fold khác, Q {DK.Q})", "",
          "Tỉ lệ bị định tuyến (p vang ≥ 0,5): " + " · ".join(f"{k} {np.mean(v):.2f} (n {len(v)})" for k, v in tuyen.items() if v), "",
          "| dk | " + " | ".join(f"{lg} {o}" for lg in ("vi", "en") for o in ("ghep", "xoa", "that")) + " |", "|---" * 7 + "|"]
    for c in CONDS + ("p4_that_ngoai_icsi", "amilong"):
        cells = []
        for lg in ("vi", "en"):
            for o in ("ghep", "xoa", "that"):
                v = [R[nm].get((c, lg, o), [0, 0]) for nm in ("vft4v", "rt")]
                cells.append(" → ".join(f"{k}/{n}" for k, n in v) if v[0][1] else "-")
        Lm.append(f"| {c} | " + " | ".join(cells) + " |")
    k0 = sum(R["vft4v"].get((c, lg, "ghep"), [0, 0])[0] for c in ("vang03", "chong") for lg in ("vi", "en"))
    k1 = sum(R["rt"].get((c, lg, "ghep"), [0, 0])[0] for c in ("vang03", "chong") for lg in ("vi", "en"))
    g1 = k1 >= 1.3 * k0 and k1 >= k0 + 10
    xo = lambda nm: (lambda a, b: a / max(b, 1))(*[sum(R[nm].get(("goc", lg, "xoa"), [0, 0])[q] for lg in ("vi", "en")) for q in (0, 1)])
    g2 = all(rt("rt", ("goc", lg, "ghep")) >= rt("vft4v", ("goc", lg, "ghep")) - 0.02 for lg in ("vi", "en")) and xo("rt") >= xo("vft4v") - 0.02 \
        and np.mean(tuyen["tep that kho nat"] or [0]) <= 0.03
    kt = lambda q: not (rt("rt", q) > rt("vft4v", q) + 0.03)
    g3 = all(kt((c, lg, "that")) for c in CONDS[1:] for lg in ("vi", "en")) and kt(("p4_that_ngoai_icsi", "en", "that")) and kt(("amilong", "en", "that"))
    ok = g1 and g2 and g3
    Lm += ["", f"G1 vang03 + chong ghép (gộp vi + en): {k0} → {k1} tệp (cần ≥ 1,3× và ≥ +10): {'đạt' if g1 else 'BẠI'}",
           f"G2 gốc ghép / xoá không tụt > 2 điểm, định tuyến nhầm tệp thật khô ≤ 3 %: {'đạt' if g2 else 'BẠI'}",
           f"G3 vu oan tệp thật dk / ICSI / amilong không tăng > 3 điểm: {'đạt' if g3 else 'BẠI'}", f"**Cổng K3: {'ĐẠT' if ok else 'BẠI'}**"]
    md = "\n".join(Lm) + "\n"
    print(md)
    if ten == "chinh":
        for g, o in out.items():
            pickle.dump(o, open(os.path.join(C.OOF_DIR, "k02_vang_rt.pkl" if g == "nat" else f"k02_vang_rt_{g}.pkl"), "wb"))
        open(os.path.join(OD, "bang_k02_vang_rt_cong.md"), "w", encoding="utf-8").write(md)
        open(os.path.join(OD, "rt.ok" if ok else "rt.bai"), "w").write(md)


def selftest() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(4 * SR) / SR
    x = (np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 3 * t) > 0.3) + 0.003 * rng.standard_normal(len(t))).astype(np.float32)
    h = (rng.standard_normal(int(0.6 * SR)) * np.exp(-6.9 * np.arange(int(0.6 * SR)) / (0.6 * SR))).astype(np.float32); h[0] = 1
    y = np.convolve(x, h)[:len(x)].astype(np.float32)
    a, b = dac_trung(x), dac_trung(y)
    assert a.shape == (9,) and np.isfinite(a).all() and np.isfinite(b).all()
    assert b[0] < a[0] and b[6] > a[6], (a, b)                        # vang: dai dong nho hon, tat cham hon
    f = anh_xa(np.array([0.1, 0.5, 0.9]), np.array([0.2, 0.6, 1.0]))
    assert abs(float(f(np.array([0.5]))[0]) - 0.6) < 1e-3 and np.all(np.diff(f(np.linspace(0, 1, 50))) >= 0)
    print("dinh_tuyen selftest dat", a.round(2), b.round(2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["cham", "dung", "selftest"])
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ten", default="chinh")
    a = ap.parse_args()
    {"cham": lambda: cham(a.limit, a.ten), "dung": lambda: dung(a.limit, a.ten), "selftest": selftest}[a.buoc]()
