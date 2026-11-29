# -*- coding: utf-8 -*-
"""m07_vang V1 / K3b (lanes/P4/nghien_cuu_1111/m07_vang.md §2, §6, §8): dinh tuyen vang + anh xa muc, sua 2 loi cua K3 (k02 dinh_tuyen.py):
  (a) bo dinh tuyen = HGB tren 9 dac trung bao song + 24 phan vi logit FT-4v ca tep (6 cot x q 0,1/0,5/0,9/0,99), nguong = p99 p_vang tep THAT kho
      OOF fold khac (K3: LR 9 bao song, p >= 0,5 -> nham kho 12 %);
  (b) duong / anh xa hoc tren tep that natvi / naten kho NHAN CHAP rir_k02 (ho bo cham theo cong 0 k02: 0,721 vs 0,722; K3: rir_bank_day).
Tep bi dinh tuyen: cot 0 / 1 = FT-4v (cung seed) qua anh xa phan vi (max tep FT-4v tren tep that ⊛ rir_k02 -> max tep vft4v tren tep that kho,
moi (fold, ngon ngu), fold khac). Tep khac giu vft4v. KHONG hoc / hieu chuan tren p4_dieukien. Mot FT, nguong chung (tep that kho). RTF +~0,002.
  cham --tag ft4v|ft4vs1|ft4vs2 [--limit N --ten T]  (GPU) -> experts/P4/cache/n1111_m07_vang/vt_<tag>_<T>.pkl {id: (FT-4v (T,6) f16, dac trung 9)}
  dung --tag ...                    [--ten T]        (CPU) -> (T = chinh) experts/P4/oof/m07_vang_k3b_<tag>[_<bo>].pkl + cache/.../kq_<tag>_<T>.json
  cong                                               (CPU) -> cong A / B 3 seed -> experts/P4/dem/N1111_M07_VANG.md; DAT: tu xep 30_m07_vang_c_ghepthu.job
  selftest"""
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

OD = os.path.join(KHO, "experts", "P4", "cache", "n1111_m07_vang")
RIR = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang", "rir_k02.npz")
F_DRY = os.path.join(KHO, "experts", "P4", "cache", "n1011_k02_vang", "dactrung_chinh.pkl")   # 9 dac trung bao song, tep goc (K3 da tinh)
BO = ("p4_dieukien", "p4_dieukien_kenh", "p4_that_ngoai_icsi", "amilong")
VANG = ("vang03", "vang06", "vang10", "chong")
TRUC = ("goc",) + VANG + ("on10", "on25", "opus24", "mp3_32")
SEED = {"ft4v": "vft4v", "ft4vs1": "vft4vs1", "ft4vs2": "vft4vs2"}
Q = (0.1, 0.5, 0.9, 0.99)
QR = 0.99                                                             # nguong dinh tuyen: p99 tep that kho (nham ~1 %)


def lg(p):
    p = np.clip(np.asarray(p, np.float32), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def muc(A) -> np.ndarray:
    """24 phan vi logit FT-4v ca tep (ham thuan)."""
    Z = lg(A)
    return np.concatenate([np.quantile(Z, q, 0) for q in Q]).astype(np.float32)


def cham(tag: str, limit: int, ten: str) -> None:
    from experts.P4 import sinh_dieu_kien as SD
    from experts.P4.n1011.k02_vang.dinh_tuyen import dac_trung, doc, tep_that
    real = tep_that()
    ids = sorted(real)[:limit] if limit else sorted(real)
    H = np.load(RIR, allow_pickle=True)["h"]
    sys.path.insert(1, os.path.join(KHO, "experts", "P4"))
    import ft3 as F3  # noqa: E402
    import torch
    FTM = F3.FTM
    FTM.cap_gpu_memory(); FTM.T.set_regions(2)
    out = {}
    for k in range(5):
        mine = [i for i in ids if real[i][2] == k]
        if not mine:
            continue
        sd = torch.load(os.path.join(FTM.CDIR, f"ft_{tag}_f{k}.pt"), map_location="cpu", weights_only=True)
        model = FTM.FT(FTM.n_train_of(sd), FTM.T.N_CLS, FTM.rank_of(sd)).to(FTM.DEV).eval()
        assert not model.load_state_dict(sd, strict=False).unexpected_keys
        for i in mine:
            rng = np.random.default_rng(zlib.crc32(("m07" + i).encode()))      # cung RIR cho moi seed
            y = SD.vang(doc(real[i][0]), np.asarray(H[rng.integers(len(H))], np.float32)).astype(np.float32)
            with torch.no_grad():
                p = FTM.infer_file(model, y)
            if p is not None and np.isfinite(p).all():
                out[i] = (np.stack([F3.D.smooth(p[:, c]) for c in range(1, FTM.T.N_CLS)], 1).astype(np.float16), dac_trung(y))
        print(f"{tag} fold {k}: {len(mine)} tep", flush=True)
    os.makedirs(OD, exist_ok=True)
    pickle.dump(out, open(os.path.join(OD, f"vt_{tag}_{ten}.pkl"), "wb"))
    print(f"{len(out)} tep that ⊛ rir_k02 -> vt_{tag}_{ten}.pkl")


def anh_xa(src, dst):
    """ham don dieu: phan vi cua src -> phan vi cua dst (nhu k02 dinh_tuyen.anh_xa)."""
    q = np.linspace(0, 1, 201)
    a, b = np.maximum.accumulate(np.quantile(src, q)), np.quantile(dst, q)
    a = a + np.arange(len(a)) * 1e-7
    return lambda s: np.interp(s, a, b).astype(np.float32)


def nap(tag: str):
    from experts.P4 import common as C
    from experts.P4 import ft3_ghep as G
    from experts.P4.n1011.k02_vang.dinh_tuyen import tep_that
    L = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, n + ".pkl"), "rb"))
    v = SEED[tag]
    V = {"nat": L(v), **{b: L(f"{v}_{b}") for b in BO}}
    FT = {"nat": G.nap_fold(tag, None), **{b: G.nap_fold(tag, b) for b in BO}}
    real = {i: (lgx, f) for i, (_, lgx, f) in tep_that().items()}
    it = C.items_nat()
    info, cond_of, man = {}, {}, {}
    for i in V["nat"]:
        if i in it:
            info[i] = (it[i]["meta"]["lang"], it[i]["fold"])
    for i in V["amilong"]:
        if i in it:
            info[i] = ("en", it[i]["fold"])
    for b in BO[:3]:
        man[b] = json.load(open(os.path.join(C.BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8"))
        for r in man[b]:
            info[r["id"]] = (r["meta"].get("lang", "en"), C.D.person_fold(r["meta"]))
            if b != "p4_that_ngoai_icsi" and "src" in r:
                cond_of[r["id"]] = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
    return V, FT, real, info, cond_of, man


def dung(tag: str, ten: str) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from experts.P4 import common as C
    from experts.P4 import do_dieu_kien as DK
    V, FT, real, info, cond_of, man = nap(tag)
    VT = pickle.load(open(os.path.join(OD, f"vt_{tag}_{ten}.pkl"), "rb"))
    F = pickle.load(open(F_DRY, "rb"))
    FTall = {i: v for g in FT.values() for i, v in g.items()}
    X = {i: np.r_[F[i], muc(FTall[i])] for i in info if i in F and i in FTall}
    rr = [i for i in real if i in X and i in VT]
    Xv = {i: np.r_[VT[i][1], muc(VT[i][0])] for i in rr}
    print(f"[{tag}] tep that kho co ban vang: {len(rr)}; tep co dac trung: {len(X)}", flush=True)
    pv, thr, MAP = {}, {}, {}
    for k in range(5):
        tr = [i for i in rr if real[i][1] != k]
        te = [i for i in X if info[i][1] == k]
        if len(tr) < 10 or not te:
            continue
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(
            np.stack([X[i] for i in tr] + [Xv[i] for i in tr]), np.r_[np.zeros(len(tr)), np.ones(len(tr))])
        pv.update(zip(te, m.predict_proba(np.stack([X[i] for i in te]))[:, 1]))
    for k in range(5):
        d = [pv[i] for i in real if i in pv and real[i][1] != k]
        thr[k] = float(np.quantile(d, QR)) if d else 1.1
        for lgx in ("vi", "en"):
            src = [i for i in rr if real[i] == (lgx, real[i][1]) and real[i][1] != k]
            dst = [i for i in real if real[i] == (lgx, real[i][1]) and real[i][1] != k and i in V["nat"]]
            if len(src) >= 5 and len(dst) >= 5:
                MAP[(k, lgx)] = [anh_xa(np.array([VT[i][0][:, c].astype(np.float32).max() for i in src]),
                                        np.array([np.asarray(V["nat"][i], np.float32)[:, c].max() for i in dst])) for c in (0, 1)]
    out, routed = {}, {}
    for g in V:
        o = {}
        for i, v in V[g].items():
            v = np.asarray(v, np.float32).copy()
            if i in pv and i in FT[g] and (info[i][1], info[i][0]) in MAP:
                routed[i] = bool(pv[i] >= thr[info[i][1]])
                if routed[i]:
                    f = np.asarray(FT[g][i], np.float32)[:, :2]; T = len(v)
                    f = np.pad(f, ((0, max(0, T - len(f))), (0, 0)))[:T]
                    mp = MAP[(info[i][1], info[i][0])]
                    v[:, :2] = np.stack([mp[c](f[:, c]) for c in (0, 1)], 1)
            o[i] = v.astype(np.float16)
        out[g] = o
    # T4.5 + vu oan, nguong tep that kho fold khac @ 0,5 % (do_dieu_kien.nguong / cham_tep), so voi CHINH seed nen
    R = {}
    for nm, S in (("nen", V), ("k3b", out)):
        sc = {i: np.asarray(v, np.float32) for g in S.values() for i, v in g.items()}
        th = DK.nguong(sc, real)
        agg, seen = collections.defaultdict(lambda: [0, 0]), set()
        for b in ("p4_dieukien", "p4_dieukien_kenh"):
            for r in man[b]:
                cond = cond_of[r["id"]]
                lgx, f, op = info[r["id"]][0], info[r["id"]][1], DK.op_of(r["kind"]); o = "ghep" if op in ("thay", "chen") else op
                for cc, i in (("goc", r["src"]), (cond, r["id"])):
                    if i in sc and (cc, i) not in seen:
                        seen.add((cc, i)); bat, bao = DK.cham_tep(sc[i], th[(lgx, f)], r["meta"])
                        a = agg[f"{cc}|{lgx}|{o}"]; a[1] += 1; a[0] += bool(bao if o == "that" else bat)
        for b in ("p4_that_ngoai_icsi", "amilong"):
            for i in S[b]:
                if i in info and i in sc:
                    a = agg[f"{b}|en|that"]; a[1] += 1; a[0] += bool(DK.cham_tep(sc[i], th[("en", info[i][1])], {"edits": []})[1])
        for i, (lgx, f) in real.items():                                # vu oan tep that kho (OOF, nguong fold khac)
            if i in sc:
                a = agg[f"that_kho|{lgx}|that"]; a[1] += 1; a[0] += bool(DK.cham_tep(sc[i], th[(lgx, f)], {"edits": []})[1])
        R[nm] = dict(agg)
    rt = collections.defaultdict(list)
    for i, v in routed.items():
        c = "that_kho" if i in real else cond_of.get(i, "icsi" if i in V["p4_that_ngoai_icsi"] else "amilong" if i in V["amilong"] else "nat_sua")
        rt[c].append(v)
    kq = {"tag": tag, "R": R, "dinh_tuyen": {c: [float(np.mean(v)), len(v)] for c, v in rt.items()}}
    os.makedirs(OD, exist_ok=True)
    json.dump(kq, open(os.path.join(OD, f"kq_{tag}_{ten}.json"), "w"), ensure_ascii=False, indent=1)
    if ten == "chinh":
        for g, o in out.items():
            pickle.dump(o, open(os.path.join(C.OOF_DIR, f"m07_vang_k3b_{tag}.pkl" if g == "nat" else f"m07_vang_k3b_{tag}_{g}.pkl"), "wb"))
    print(bang(kq))
    return kq


def tl(R, c, lgx, o):
    k, n = R.get(f"{c}|{lgx}|{o}", (0, 0))
    return k / n if n else float("nan")


def bang(kq) -> str:
    R = kq["R"]
    L = [f"### {kq['tag']} → K3b (nền {SEED[kq['tag']]}) — ngưỡng tệp thật khô fold khác @ 0,5 %", "",
         "Định tuyến: " + " · ".join(f"{c} {v[0]:.3f} (n {v[1]})" for c, v in sorted(kq["dinh_tuyen"].items())), "",
         "| dk | vi ghép | vi xoá | vi thật | en ghép | en xoá | en thật |", "|---|---|---|---|---|---|---|"]
    conds = [c for c in TRUC] + sorted({k.split("|")[0] for k in R["nen"]} - set(TRUC) - {"that_kho", "p4_that_ngoai_icsi", "amilong"}) \
        + ["that_kho", "p4_that_ngoai_icsi", "amilong"]
    for c in conds:
        cells = []
        for lgx in ("vi", "en"):
            for o in ("ghep", "xoa", "that"):
                s = []
                for nm in ("nen", "k3b"):
                    k, n = R[nm].get(f"{c}|{lgx}|{o}", (0, 0))
                    if not n:
                        s = []; break
                    g = tl(R[nm], "goc", lgx, o)
                    s.append(f"{k}/{n}" + (f" ×{(k / n) / g:.2f}" if o != "that" and c != "goc" and g == g and g > 0 else ""))
                cells.append(" → ".join(s) if s else "-")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def cong() -> None:
    """Cong A (dinh tuyen) + B (T4.5 / goc / vu oan) tren 3 seed, dat truoc trong m07_vang.md §8 (sua theo yeu cau 11/11: @ 0,5 %)."""
    from experts.P4 import common as C
    KQ = {t: json.load(open(os.path.join(OD, f"kq_{t}_chinh.json"))) for t in SEED if os.path.exists(os.path.join(OD, f"kq_{t}_chinh.json"))}
    L = ["# N1111 m07_vang — V1 / K3b: định tuyến vang (bao sóng + mức FT-4v) + ánh xạ họ rir_k02 (tự ghi)", "",
         "Kế hoạch / cổng đặt trước: lanes/P4/nghien_cuu_1111/m07_vang.md §8. Mã: experts/P4/n1111/m07_vang/k3b.py. «A → B» = nền đúng seed → K3b.", ""]
    ok_seed, ly = {}, {}
    for t, kq in KQ.items():
        R, D = kq["R"], kq["dinh_tuyen"]
        r = lambda c: D.get(c, [float("nan")])[0]
        a = r("that_kho") <= 0.015 and r("icsi") <= 0.03 and r("amilong") <= 0.05 and r("vang03") >= 0.25
        x = lambda nm, c, lgx: tl(R[nm], c, lgx, "ghep") / tl(R[nm], "goc", lgx, "ghep")
        b1 = x("k3b", "vang03", "vi") >= 0.28 and x("k3b", "vang03", "en") >= 0.44
        b2 = all(tl(R["k3b"], "goc", lgx, o) >= tl(R["nen"], "goc", lgx, o) - 0.02 for lgx in ("vi", "en") for o in ("ghep", "xoa"))
        up = lambda c, lgx: R["k3b"].get(f"{c}|{lgx}|that", (0, 1))[0] - R["nen"].get(f"{c}|{lgx}|that", (0, 1))[0]
        nn = lambda c, lgx: R["nen"].get(f"{c}|{lgx}|that", (0, 1))[1]
        b3 = all(up("that_kho", lgx) <= 0.01 * nn("that_kho", lgx) + 1e-9 for lgx in ("vi", "en")) \
            and up("p4_that_ngoai_icsi", "en") <= 1 and up("amilong", "en") <= 1
        goc_th = {lgx: R["k3b"].get(f"goc|{lgx}|that", (0, 1))[0] for lgx in ("vi", "en")}
        b4 = all(R["k3b"].get(f"{c}|{lgx}|that", (0, 1))[0] <= goc_th[lgx] + 2 for c in VANG for lgx in ("vi", "en"))
        ok_seed[t] = (a, b1, b2, b3, b4)
        ly[t] = (f"A định tuyến (khô {r('that_kho'):.3f} ≤ 0,015 · ICSI {r('icsi'):.2f} ≤ 0,03 · amilong {r('amilong'):.2f} ≤ 0,05 · vang03 {r('vang03'):.2f} ≥ 0,25): {'đạt' if a else 'BẠI'}; "
                 f"B1 vang03 ghép vi ×{x('k3b', 'vang03', 'vi'):.2f} ≥ 0,28 và en ×{x('k3b', 'vang03', 'en'):.2f} ≥ 0,44: {'đạt' if b1 else 'BẠI'}; "
                 f"B2 gốc ghép / xoá không tụt > 2 điểm: {'đạt' if b2 else 'BẠI'}; B3 vu oan thật khô ≤ +1 %, ICSI / amilong ≤ +1 tệp: {'đạt' if b3 else 'BẠI'}; "
                 f"B4 vu oan thật trong dk vang ≤ mức gốc + 2: {'đạt' if b4 else 'BẠI'}")
        L += [bang(kq), f"**Cổng {t}:** {ly[t]}", ""]
    n_ok = sum(all(v) for v in ok_seed.values())
    dat = len(KQ) == 3 and n_ok >= 2
    L += [f"## CỔNG 10_ (cần đủ A + B1–B4 ở ≥ 2/3 seed): {n_ok}/{len(KQ)} seed ⇒ **{'ĐẠT' if dat else 'BẠI'}**", ""]
    if dat:
        L += ["→ đã tự xếp `30_m07_vang_c_ghepthu.job`: ghep_thu @ 0,5 % + dải 0,2 / 2 % (7a / 7b (b) / (b1), vu oan) so đúng seed nền."]
        job = os.path.join(KHO, "experts", "P4", "dem", "hang", "cho", "30_m07_vang_c_ghepthu.job")
        open(job, "w").write("# ETA: 120\n# GPU: 0\n# m07_vang K3b: do chinh thuc ghep_thu 3 seed @ 0,5 % + dai 0,2 / 2 % (tu tao boi cong 10_)\n"
                             "set -uo pipefail\nbash experts/P4/n1111/m07_vang/ghepthu.sh\n")
    md = "\n".join(L) + "\n"
    open(os.path.join(KHO, "experts", "P4", "dem", "N1111_M07_VANG.md"), "w", encoding="utf-8").write(md)
    open(os.path.join(OD, "cong.ok" if dat else "cong.bai"), "w").write(md)
    tom = " | ".join(f"{t}: " + ly[t] for t in KQ)
    import subprocess
    subprocess.run([sys.executable, os.path.join(KHO, "experts", "P4", "dem", "ghi_context.py"),
                    f"§34 m07_vang K3b cổng 10_ {'ĐẠT' if dat else 'BẠI'} (tự ghi)",
                    f"định tuyến vang (bao sóng + mức FT-4v) + ánh xạ rir_k02: {n_ok}/{len(KQ)} seed qua — experts/P4/dem/N1111_M07_VANG.md"],
                   input=("K3b cổng 10_ " + ("ĐẠT → xếp 30_m07_vang_c_ghepthu" if dat else "BẠI → dừng") + ". " + tom), text=True, cwd=KHO)
    print(md)


def selftest() -> None:
    f = anh_xa(np.array([0.1, 0.5, 0.9]), np.array([0.2, 0.6, 1.0]))
    assert abs(float(f(np.array([0.5]))[0]) - 0.6) < 1e-3 and np.all(np.diff(f(np.linspace(0, 1, 50))) >= 0)
    A = np.random.default_rng(0).uniform(0, 1, (100, 6)).astype(np.float16)
    m = muc(A)
    assert m.shape == (24,) and np.isfinite(m).all() and np.all(np.diff(m.reshape(4, 6), axis=0) >= 0)
    h = np.load(RIR, allow_pickle=True)["h"]
    assert len(h) == 800
    kq = {"tag": "ft4v", "dinh_tuyen": {"that_kho": [0.01, 10]},
          "R": {"nen": {"goc|vi|ghep": [5, 10], "vang03|vi|ghep": [1, 10]}, "k3b": {"goc|vi|ghep": [5, 10], "vang03|vi|ghep": [3, 10]}}}
    s = bang(kq)
    assert "1/10 ×0.20 → 3/10 ×0.60" in s, s
    print("k3b selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["cham", "dung", "cong", "selftest"])
    ap.add_argument("--tag", default="ft4v", choices=list(SEED)); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--ten", default="chinh")
    a = ap.parse_args()
    {"cham": lambda: cham(a.tag, a.limit, a.ten), "dung": lambda: dung(a.tag, a.ten), "cong": cong, "selftest": selftest}[a.buoc]()
