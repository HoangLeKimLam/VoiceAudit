# -*- coding: utf-8 -*-
"""11/12 GEM_B: buoc 0 PP4 / PP8 / PP6 cua ban Gemini (goc: experts/P4/n1211/gem/goc/step0_pp{4,6,8}_*.py), noi vao du lieu kho.
Cach do khoa truoc so: lanes/P4/moi_0612/BAO_GEM_B.md. Cong: CONTEXT #593.
  python gemb.py kiem             tu kiem: LPC vector hoa == ban goc (tep that ngan)
  python gemb.py pp4              trich 24 dac trung (cache) + AUC tren moi xoa khong luoi
  python gemb.py pp8              Ridge phan du cao tan + dem thao tac bat rong so voi nen
  python gemb.py pp6              (GPU) 16 dac trung + w2v-BERT t12/t16 tai diem, dau B AUC
Ra: experts/P4/n1211/gem/b/out/*.md|json ; cache experts/P4/cache/n1211_gemb/"""
import argparse, hashlib, json, os, pickle, random, sys, time
import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1211/gem/goc"))
import step0_pp4_micro_dsp_16k as G4  # noqa: E402
import step0_pp6_split_silence_prosody as G6  # noqa: E402
import step0_pp8_hf_phoneme_residual as G8  # noqa: E402
from experts.P4 import common as C  # noqa: E402

OUT = os.path.join(KHO, "experts/P4/n1211/gem/b/out"); CD = os.path.join(KHO, "experts/P4/cache/n1211_gemb")
P4OP = "03_ghep_giong_that"; CO_LUOI = 8.0
HUB = os.path.join(os.environ.get("HF_HOME", ""), "hub")   # chot TRUOC khi items_nat (v6 setup_env) ghi de HF_HOME (nhu ssl_lon)


# ---------------------------------------------------------------- du lieu
def du_lieu():
    """(items natvi (b), zg {id: max zg}, rl [dict] vi)."""
    it = {i: v for i, v in C.items_nat().items() if v["set"] == "v6natvi" and v["cfg"] == "goc" and v["meta"].get("source") != "vss"}
    zg = {}
    for s in range(3):
        for i, v in pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1206_veto1/vi2_s{s}of3.pkl"), "rb")).items():
            zg[i] = max(h[3] for h in v["h"])
    rl = [r for r in json.load(open(os.path.join(KHO, "experts/P4/cache/n1120_b2/rl.json"))) if r["vi"]]
    return it, zg, rl


def ops(v):
    return [e for e in v["meta"]["edits"] if e.get("level2") == P4OP and e.get("kind") == "segment"]


def khong_luoi(i, v, zg):
    return bool(ops(v)) and zg.get(i, 0.0) < CO_LUOI


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")


def hgb():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=4, max_iter=200, random_state=42)


# ---------------------------------------------------------------- PP4
def lpc_vec(x, order=16, hop=32, win=320, pred_len=64):
    """= G4.compute_bilateral_lpc_surprise, vector hoa (tu tuong quan qua cumsum, giai Toeplitz theo lo)."""
    n_steps = max(1, (len(x) - 2 * win) // hop)
    c = win + hop * np.arange(n_steps); x64 = x.astype(np.float64); N = len(x); eps = 1e-6
    Cs = [np.concatenate([[0.0], np.cumsum(x64[: N - k] * x64[k:])]) for k in range(order + 1)]
    rl = np.stack([Cs[k][c - k] - Cs[k][c - win] for k in range(order + 1)], 1)
    rr = np.stack([Cs[k][c + win - k] - Cs[k][c] for k in range(order + 1)], 1)
    ij = np.abs(np.arange(order)[:, None] - np.arange(order)[None])

    def coef(r):
        r = r.copy(); r[:, 0] += eps * (r[:, 0] + 1e-4)
        try:
            return np.linalg.solve(r[:, :order][:, ij], r[:, 1:order + 1][..., None])[..., 0]
        except np.linalg.LinAlgError:
            return np.stack([np.linalg.lstsq(r[k, :order][ij], r[k, 1:order + 1], rcond=None)[0] for k in range(len(r))])
    al, ar = coef(rl), coef(rr)
    m = np.arange(pred_len); j = np.arange(order)
    ef, eb = np.zeros(n_steps), np.zeros(n_steps)
    for a in range(0, n_steps, 1000):
        cc = c[a:a + 1000]
        n = cc[:, None] + m[None]                                                  # dich muc x[c+m]
        ef[a:a + 1000] = ((x64[n] - np.einsum("sj,smj->sm", al[a:a + 1000], x64[n[..., None] - 1 - j])) ** 2).sum(1)
        nb = cc[:, None] - 1 - m[None]                                             # dich x[c-1-m], tu x[c-m+j]
        eb[a:a + 1000] = ((x64[nb] - np.einsum("sj,smj->sm", ar[a:a + 1000], x64[nb[..., None] + 1 + j])) ** 2).sum(1)
    sq = np.concatenate([[0.0], np.cumsum(x64 ** 2)])
    e_loc = (sq[c] - sq[c - pred_len]) / pred_len + (sq[c + pred_len] - sq[c]) / pred_len + 1e-6
    e_c = (sq[c + 16] - sq[c - 16]) / 32
    f = np.log1p(ef / pred_len / e_loc); b = np.log1p(eb / pred_len / e_loc)
    return np.maximum(f, b).astype(np.float32), np.log((e_c + 1e-7) / (0.5 * e_loc + 1e-7)).astype(np.float32)


G4.compute_bilateral_lpc_surprise = lpc_vec


def kiem(a):
    it, _, _ = du_lieu(); i = sorted(i for i, v in it.items() if v["real"])[0]
    x = G4.load_wav_16k(it[i]["wav"])[:16000 * 2]
    import importlib; g = importlib.reload(sys.modules["step0_pp4_micro_dsp_16k"])
    f0, s0 = g.compute_bilateral_lpc_surprise(x); f1, s1 = lpc_vec(x)
    print("lpc max|d|", float(np.abs(f0 - f1).max()), "spike max|d|", float(np.abs(s0 - s1).max()), "n", len(f0))
    assert np.abs(f0 - f1).max() < 1e-3 and np.abs(s0 - s1).max() < 1e-3
    G4.compute_bilateral_lpc_surprise = lpc_vec
    print("kiem dat")


def f24(key, wav):
    p = os.path.join(CD, "pp4", key + ".npy")
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); np.save(p + ".tmp.npy", G4.extract_24_micro_features(wav)); os.replace(p + ".tmp.npy", p)
    return np.load(p)


def pp4_trich(a):
    """chi trich cache 24 dac trung, phan manh j / m (theo thu tu sap xep)."""
    it, zg, rl = du_lieu(); t0 = time.time()
    L = [(i, v["wav"]) for i, v in sorted(it.items()) if v["real"] or any(e.get("sub") == "cat_bo" for e in ops(v))] + [(r["id"], r["wav"]) for r in rl]
    L = L[a.shard::a.n]
    for n, (k, w) in enumerate(L):
        f24(k, w)
        if n % 100 == 0:
            print(f"  {n}/{len(L)} {time.time() - t0:.0f}s", flush=True)
    print("trich xong", len(L), f"{time.time() - t0:.0f}s")


def pp4(a):
    it, zg, rl = du_lieu(); t0 = time.time()
    S = []                                    # (fold, y, eval_flag, nhom, vec_doixung, vec_nguyenvan)
    for i, v in sorted(it.items()):
        xo = [e["joint"] for e in ops(v) if e.get("sub") == "cat_bo"]
        if not (v["real"] or xo):
            continue
        F = f24(i, v["wav"]); k = int(v["fold"])
        if v["real"]:
            for q in np.linspace(5, len(F) - 6, min(20, max(1, len(F) - 10)), dtype=int):
                S.append((k, 0, True, "that", F[max(0, q - 2):q + 3].max(0), F[q]))
        for t in xo:
            mid = int(t / 0.02); lo, hi = max(0, mid - 2), min(len(F), mid + 3)
            if hi > lo:
                S.append((k, 1, khong_luoi(i, v, zg), "xoa", F[lo:hi].max(0), F[lo:hi].max(0)))
    for r in rl:
        F = f24(r["id"], r["wav"]); k = int(r["fold"])
        for q in np.linspace(5, len(F) - 6, min(20, max(1, len(F) - 10)), dtype=int):
            S.append((k, 0, True, "rl_khung", F[max(0, q - 2):q + 3].max(0), F[q]))
        q = int(r["tc"] / 0.02); S.append((k, 0, True, "rl_cat", F[max(0, q - 2):q + 3].max(0), F[max(0, q - 2):q + 3].max(0)))
    print(f"pp4: {len(S)} mau, trich xong {time.time() - t0:.0f}s", flush=True)
    fo = np.array([s[0] for s in S]); y = np.array([s[1] for s in S]); ev = np.array([s[2] for s in S]); nh = np.array([s[3] for s in S])
    res = {}
    for ten, col in (("doixung", 4), ("nguyenvan", 5)):
        X = np.stack([s[col] for s in S]); P = np.full(len(y), np.nan)
        for k in range(5):
            m = hgb().fit(X[fo != k], y[fo != k]); P[fo == k] = m.predict_proba(X[fo == k])[:, 1]
        pos = (y == 1) & ev; neg = y == 0
        r = {"auc_cong": auc(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[P[pos], P[neg]]),
             "n_xoa_khong_luoi": int(pos.sum()), "n_am": int(neg.sum())}
        for g in ("that", "rl_khung", "rl_cat"):
            mg = nh == g; r[f"auc_vs_{g}"] = auc(np.r_[np.ones(pos.sum()), np.zeros(mg.sum())], np.r_[P[pos], P[mg]])
        pc = (y == 1) & ~ev; r["auc_xoa_co_luoi_vs_am"] = auc(np.r_[np.ones(pc.sum()), np.zeros(neg.sum())], np.r_[P[pc], P[neg]])
        r["auc_theo_fold"] = [auc(np.r_[np.ones((pos & (fo == k)).sum()), np.zeros((neg & (fo == k)).sum())], np.r_[P[pos & (fo == k)], P[neg & (fo == k)]]) for k in range(5)]
        res[ten] = r; print(ten, json.dumps(r), flush=True)
    res["QUA_AUC"] = bool(res["doixung"]["auc_cong"] >= 0.76)
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "pp4.json"), "w"), indent=1)
    print("CONG PP4 AUC", "QUA" if res["QUA_AUC"] else "TRUOT", round(res["doixung"]["auc_cong"], 4))


# ---------------------------------------------------------------- PP8
def nen_bat():
    """{s: (set (id, khoa thao tac) nen bat theo Req 10, set id tep that nen da bao)}."""
    from v6.natural import req_check as RC
    out = {}
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        rs = pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1210_chac/rec_vi_f5_R1_{s}.pkl"), "rb"))
        bat, bao = set(), set()
        for r in rs:
            if RC.constraint_reasons(r) is not None:
                continue
            c = RC.contrib(r)
            if r["expected"] == "01" and c["n4"] > 0 and c["k4"] > 0:
                bao.add(r["id"])
            rows = RC.live_rows(r); rt = [RC.row_type(x) for x in rows]
            for e in (r.get("_m") or {}).get("edits") or []:
                t = RC.edit_type(e)
                if t in ("ghep", "xoa") and RC.is_segment(e) and any(RC.edge_ok(e, x, t) for x, tt in zip(rows, rt) if tt == t and RC.is_segment(x)):
                    bat.add((r["id"], khoa(e)))
        out[s] = (bat, bao)
    return out


def khoa(e):
    return (round(float(e.get("start") or -1), 3), round(float(e.get("end") or -1), 3), round(float(e.get("joint") or -1), 3))


def pp8(a):
    it, zg, _ = du_lieu()
    ids = sorted(i for i, v in it.items() if v["real"] or khong_luoi(i, v, zg))
    cache = {}
    for i in ids:
        hf, base, snr = G8.extract_hf_and_base_bands(it[i]["wav"]); h = C.frames(i); t = min(len(hf), len(h))
        cache[i] = (np.concatenate([h[:t], base[:t]], 1).astype(np.float32), hf[:t], snr[:t])
    print("pp8: trich", len(cache), flush=True)
    from sklearn.linear_model import Ridge
    s01, pos = {}, []                                  # pos: (id, khoa op, [diem moi mep])
    for k in range(5):
        tr = [i for i in ids if it[i]["real"] and it[i]["fold"] != k]
        R = Ridge(alpha=10.0).fit(np.concatenate([cache[i][0][cache[i][2]] for i in tr]), np.concatenate([cache[i][1][cache[i][2]] for i in tr]))
        for i in (i for i in ids if it[i]["fold"] == k):
            X, hf, sm = cache[i]; r = hf - R.predict(X); w = 25; J = np.zeros(len(r), np.float32)
            for q in range(w, len(r) - w):
                ml, mr = sm[q - w:q], sm[q:q + w]
                if ml.sum() >= 5 and mr.sum() >= 5:
                    J[q] = float(np.linalg.norm(r[q - w:q][ml].mean(0) - r[q:q + w][mr].mean(0)))
            if it[i]["real"]:
                s01[i] = float(J.max()) if len(J) else 0.0
            else:
                for e in ops(it[i]):
                    sc = []
                    for et in ([e["joint"]] if e.get("sub") == "cat_bo" else [e["start"], e["end"]]):
                        q = max(0, min(len(J) - 1, int(et / 0.02))); sc.append(float(J[max(0, q - 5):min(len(J), q + 6)].max()))
                    pos.append((i, khoa(e), sc))
    thr = float(np.quantile(list(s01.values()), 0.995))
    hit = {(i, kk) for i, kk, sc in pos if max(sc) >= thr}; t01 = {i for i, s in s01.items() if s >= thr}
    NB = nen_bat(); res = {"nguong": thr, "n_op_khong_luoi": len(pos), "n_mep": sum(len(p[2]) for p in pos), "op_pp8_bat": len(hit),
                           "mep_bat": sum(s >= thr for p in pos for s in p[2]), "tep01_vuot": sorted(t01), "theo_nen": {}}
    for s, (bat, bao) in NB.items():
        res["theo_nen"][s] = {"rong": len(hit - bat), "nen_bat_tren_tap": len({(i, kk) for i, kk, _ in pos} & bat), "tep01_moi": len(t01 - bao)}
    rong = np.mean([v["rong"] for v in res["theo_nen"].values()])
    res["rong_TB"] = float(rong); res["QUA"] = bool(rong >= 15 and all(v["tep01_moi"] == 0 for v in res["theo_nen"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "pp8.json"), "w"), indent=1)
    print(json.dumps(res, indent=1)); print("CONG PP8", "QUA" if res["QUA"] else "TRUOT", "rong TB", rong)


# ---------------------------------------------------------------- PP6
def pp6(a):
    import soundfile as sf, torch
    from transformers import AutoFeatureExtractor, AutoModel
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1118/b2")); import b2
    it, zg, rl = du_lieu()
    _f0 = G6.estimate_f0_and_cpp_frames; memo = {}

    def est(x, *aa, **kw):                             # cache theo tep: anchor_* goi lai cho moi diem
        if memo.get("x") is not x:                      # giu tham chieu x => id khong bi tai dung
            memo["x"], memo["r"] = x, _f0(x, *aa, **kw)
        return memo["r"]
    G6.estimate_f0_and_cpp_frames = est
    jobs = []                                         # (key, wav, fold, [(t, nhom)])
    for i, v in sorted(it.items()):
        xo = [e["joint"] for e in ops(v) if e.get("sub") == "cat_bo"]
        if xo:
            jobs.append((i, v["wav"], int(v["fold"]), [(t, "03_xoa") for t in xo]))
        if v["real"]:
            x = sf.read(v["wav"], dtype="float32")[0]; L = b2.khoang_lang(x); rng = random.Random(int(hashlib.md5(i.encode()).hexdigest()[:8], 16))
            pts = [(L[j][2], "01_natural_pause") for j in rng.sample(range(len(L)), min(3, len(L)))]
            if pts:
                jobs.append((i, v["wav"], int(v["fold"]), pts))
    jobs += [(r["id"], r["wav"], int(r["fold"]), [(float(r["tc"]), "01_rut_lang")]) for r in rl]
    hub = HUB; dev = "cuda"
    fx = AutoFeatureExtractor.from_pretrained("facebook/w2v-bert-2.0", cache_dir=hub)
    m = AutoModel.from_pretrained("facebook/w2v-bert-2.0", cache_dir=hub, dtype=torch.float16).eval().to(dev)
    R = []; t0 = time.time()
    for n, (key, wav, fold, pts) in enumerate(jobs):
        x = G6.load_wav_16k(wav)
        le = est(x)[0]; thr = np.percentile(le, 85) - 2.0
        pts = [(t, g) for t, g in pts if g != "03_xoa" or le[max(1, min(len(le) - 2, int(t / 0.02)))] < thr]   # xoa TRONG khoang nghi
        if not pts:
            continue
        inp = fx(x, sampling_rate=16000, return_tensors="pt"); inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            hs = m(**inp, output_hidden_states=True).hidden_states
        h12, h16 = hs[12][0].float().cpu().numpy(), hs[16][0].float().cpu().numpy()
        for t, g in pts:
            f_emb = G6.anchor_speech_islands_features(x, t, h12, h16)
            f_16 = G6.anchor_speech_islands_features(x, t, None, None)
            R.append({"id": key, "fold": fold, "t": t, "nhom": g, "f": f_emb.astype(np.float32), "f16": f_16.astype(np.float32)})
        if n % 200 == 0:
            print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    os.makedirs(CD, exist_ok=True); pickle.dump(R, open(os.path.join(CD, "pp6_diem.pkl"), "wb"))
    pp6_auc(R)


def pp6_auc(R=None):
    R = R if R is not None else pickle.load(open(os.path.join(CD, "pp6_diem.pkl"), "rb"))
    fo = np.array([r["fold"] for r in R]); g = np.array([r["nhom"] for r in R]); y = (g == "03_xoa").astype(int)
    res = {"n": {k: int((g == k).sum()) for k in ("03_xoa", "01_rut_lang", "01_natural_pause")}}
    for ten, col in (("emb", "f"), ("chi16", "f16")):
        X = np.stack([r[col] for r in R]); P = np.zeros(len(y))
        for k in range(5):
            P[fo == k] = hgb().fit(X[fo != k], y[fo != k]).predict_proba(X[fo == k])[:, 1]
        mr = g != "01_natural_pause"
        res[ten] = {"auc_xoa_vs_rut_lang": auc(y[mr], P[mr]), "auc_tat_ca": auc(y, P),
                    "auc_xoa_vs_nghi_tu_nhien": auc(y[g != "01_rut_lang"], P[g != "01_rut_lang"])}
        print(ten, res[ten], flush=True)
    res["QUA_AUC"] = bool(res["emb"]["auc_xoa_vs_rut_lang"] >= 0.78)
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, "pp6.json"), "w"), indent=1)
    print("CONG PP6 AUC", "QUA" if res["QUA_AUC"] else "TRUOT", round(res["emb"]["auc_xoa_vs_rut_lang"], 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["kiem", "pp4_trich", "pp4", "pp8", "pp6", "pp6_auc"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--n", type=int, default=1); a = ap.parse_args()
    {"kiem": kiem, "pp4_trich": pp4_trich, "pp4": pp4, "pp8": pp8, "pp6": pp6, "pp6_auc": lambda a: pp6_auc()}[a.cmd](a)
