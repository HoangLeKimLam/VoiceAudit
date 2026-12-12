# -*- coding: utf-8 -*-
"""GEM2-C RA (CONTEXT #604 B; cach do khoa truoc so o lanes/P4/moi_0612/BAO_GEM2_C.md muc RA): hoc lai thanh vien ghep bg
DUNG cong thuc ket_hop/ft_ben_s.py hoc --cot ghep (FT_SEED) + nhanh RIR + AGC (q4 c) chi tren khoi bang ghep (p sach 0,5 / cu 0,25 / RA 0,25).
  tang          (CPU) ban RA moi hang bang ghep -> cache/n1212_gem2_c/ra/ra_ghep.npy (N, L) int16 + ma_ra.pkl (chi so RIR)
  cache         (GPU) hs[12] -> ra/f12_ra_ghep.npy
  hoc --tag ra  (GPU, FT_SEED) LoRA + dau, OOF sach / tang / ra -> ra/m_<tag>_f*.pt, oof_<tag>_f*.npz
  oof --tag ra  (CPU) oof_ft_<tag>.npy (hang khoi ghep, ban sach) + hs_<tag>.json (= build.py hs_bg: kh.hang_so vi; en giu hs_bg goi)
  q4 --shard j --nshard m (GPU) snapshot goi (nhu q4.py) voi bg -> m_ra_f<k>.pt + hs vi moi: 50 tep thay vi (sach + RIR/AGC q4 c) + 150 tep that vi sach
  bao           (CPU) buoc 0: tau = p98 tep that sach (moi); ti so giu vet thay vi; bat sach"""
from __future__ import annotations

import hashlib, json, os, pickle, subprocess, sys, tempfile, time
import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop"))
CMD = sys.argv[1]; ARGV = sys.argv[:]; sys.argv = sys.argv[:1]
import ft_ben_s as FB  # noqa: E402
F = FB.F
RD = os.path.join(KHO, "experts", "P4", "cache", "n1212_gem2_c", "ra"); FB.RA = RD
Q4 = os.path.join(KHO, "experts", "P4", "cache", "n1212_gem2_c", "q4"); P7 = os.path.join(KHO, "experts", "P4", "cache", "n1211_gem_c", "pp7")
AGC = "dynaudnorm=f=100:g=5:m=30,acompressor=threshold=-30dB:ratio=8:attack=5:release=50:makeup=4"   # = q4.FF["c"]
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)  # noqa: E731


def arg(k, d=None):
    return ARGV[ARGV.index(k) + 1] if k in ARGV else d


# ------------------------------------------------------------------ tang
def _agc(w):
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        i, o = os.path.join(d, "i.wav"), os.path.join(d, "o.wav"); sf.write(i, w, 16000, subtype="FLOAT")
        subprocess.run(["/usr/bin/ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", i, "-af", AGC, "-c:a", "pcm_f32le", o], check=True)
        y, sr = sf.read(o, dtype="float32"); assert sr == 16000
    return np.pad(y, (0, max(0, len(w) - len(y))))[:len(w)]


_H = {}


def _tep(arg_):
    import soundfile as sf
    from scipy.signal import fftconvolve
    w, ks, s0s = arg_; n = sf.info(w).frames; out = []
    if not _H:
        _H["h"] = np.load(os.path.join(KHO, "experts/P4/cache/rir_bank_day.npz"), allow_pickle=True)["h"]
        q = {md5(r["id"]) % len(_H["h"]) for r in json.load(open(os.path.join(P7, "ds.json"))) if r["voip"]}
        _H["ok"] = np.array([j for j in range(len(_H["h"])) if j not in q])
    for k, s0 in zip(ks, s0s):
        a0, b0 = max(int(s0) - FB.PRE, 0), min(int(s0) + FB.L + FB.POST, n)
        x, sr = sf.read(w, start=a0, stop=b0, dtype="float32", always_2d=True); x = x.mean(1); assert sr == 16000
        rng = np.random.default_rng([14, int(k)]); j = int(_H["ok"][rng.integers(len(_H["ok"]))])
        h = np.asarray(_H["h"][j], np.float32); k0 = int(np.argmax(np.abs(h)))
        c = fftconvolve(x, h[k0:])[:len(x)].astype(np.float32); c = c / (np.abs(c).max() + 1e-9) * max(np.abs(x).max(), 1e-3)
        y = _agc(c); o = int(s0) - a0; z = y[o:o + FB.L]
        out.append((int(k), FB.i16(np.pad(z, (0, max(0, FB.L - len(z))))), j))
    return out


def tang():
    from multiprocessing import Pool
    T = FB.bang("ghep"); N = len(T["id"]); by = {}
    for k in range(N):
        by.setdefault(T["wav"][k], []).append(k)
    os.makedirs(RD, exist_ok=True); tmp = os.path.join(RD, "ra_ghep.npy.tmp")
    au = np.lib.format.open_memmap(tmp, "w+", np.int16, (N, FB.L)); ma = np.full(N, -1); t0 = time.time(); n = 0
    with Pool(int(arg("--jobs", "4"))) as pool:
        for res in pool.imap_unordered(_tep, [(w, ks, T["s0"][ks]) for w, ks in by.items()], chunksize=4):
            for k, y, j in res:
                au[k] = y; ma[k] = j
            n += len(res)
            if n % 3000 < len(res):
                print(f"  {n}/{N} hang, {time.time() - t0:.0f}s", flush=True)
    au.flush(); del au; os.replace(tmp, os.path.join(RD, "ra_ghep.npy")); pickle.dump(ma, open(os.path.join(RD, "ma_ra.pkl"), "wb"))
    assert (ma >= 0).all(); print(f"tang ra: {N} hang, {time.time() - t0:.0f}s, {len(set(ma.tolist()))} RIR khac nhau", flush=True)


def cache():
    import argparse
    FB.CD = RD; FB.cache(argparse.Namespace(src="ra_ghep", lim=0))


# ------------------------------------------------------------------ hoc (= ft_ben_s.hoc + trang thai 2 = RA cho khoi 0)
def lay(K, kb, kr, aug):
    out = np.empty((len(kb), FB.FR, 1024), np.float16)
    for j in range(len(K)):
        for t in (0, 1, 2):
            s = (kb == j) & (aug == t)
            if s.any():
                out[s] = K[j][t][kr[s]] if t < 2 else K[j][6][kr[s]]
    return out


def hoc():
    import torch
    from sklearn.metrics import roc_auc_score
    tag = arg("--tag"); ep_, bs, lr, paug, lap = 2, 32, 3e-4, 0.5, 2                               # = mac dinh ft_ben_s.py (job bg / bg_s1 / bg_s2)
    torch.set_num_threads(2); dev = "cuda"; K = [k + (None,) for k in FB.du_lieu("ghep")]
    assert K[0][5] == "ghep" and K[-1][5] == "moi"
    K[0] = K[0][:6] + (np.load(os.path.join(RD, "f12_ra_ghep.npy")),); assert len(K[0][6]) == len(K[0][3])
    X = FB.bang("xoa"); r = np.where((X["nhom"] == "b") & (X["y"] == 0))[0]; G = FB.bang("ghep")
    print(f"hang VSS: khoi ghep {int(G['vss'].sum())} / {len(G['vss'])}, khoi am xoa {int(X['vss'][r].sum())} / {len(r)}; khoi moi khong co cot vss", flush=True)
    kb = np.concatenate([np.full(len(k[3]), j) for j, k in enumerate(K)]); kr = np.concatenate([np.arange(len(k[3])) for k in K])
    P = np.concatenate([k[2] for k in K]); Y = np.concatenate([k[3] for k in K]).astype(np.float32); fold = np.concatenate([k[4] for k in K])
    for f in [int(x) for x in arg("--folds", "0,1,2,3,4").split(",")]:
        ra = os.path.join(RD, f"oof_{tag}_f{f}.npz")
        if os.path.exists(ra):
            print(f"da co {ra}", flush=True); continue
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        tr = np.concatenate([tr] + [tr[kb[tr] == len(K) - 1]] * (lap - 1))
        layers, head = F.mo_hinh(dev, torch.float16); W = F.trainable(layers, head)
        opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": lr},
                                 {"params": [head.w], "lr": 2e-2, "weight_decay": 0},
                                 {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": 1e-3}], weight_decay=0.01)
        spe = len(tr) // bs; steps = ep_ * spe
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, 2e-2, 1e-3], total_steps=steps, pct_start=0.1)
        sc = torch.amp.GradScaler(); t0, st = time.time(), 0; nra = 0
        print(f"fold {f}: hoc {len(tr)} (duong {int(Y[tr].sum())}), cham {len(te)}, {spe} buoc/epoch, tong {steps} buoc", flush=True)
        for ep in range(ep_):
            layers.train(); head.train(); rng = np.random.default_rng(1000 * f + ep + 100000 * F.SEED)
            for bi, b in enumerate(np.array_split(rng.permutation(tr), spe)):
                b = np.sort(b); aug = (rng.random(len(b)) < paug).astype(int)
                aug[(aug == 1) & (kb[b] == 0) & (rng.random(len(b)) < 0.5)] = 2; nra += int((aug == 2).sum())   # RA: nua so lan tang cuong cua khoi ghep
                x = torch.from_numpy(lay(K, kb[b], kr[b], aug)).to(dev).float(); y = torch.from_numpy(Y[b]).to(dev)
                with torch.autocast(dev, torch.float16):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(head(F.cua_so(F.chay_tren(layers, x), P[b]).float()), y)
                opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
                if bi % 300 == 0:
                    print(f"  ep {ep} buoc {bi}/{spe} loss {lo.item():.4f} {time.time() - t0:.0f}s ({(time.time() - t0) / st:.3f} s/buoc) "
                          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        layers.eval(); head.eval(); o = {}
        with torch.no_grad(), torch.autocast(dev, torch.float16):
            for t, nm in ((0, "sach"), (1, "tang"), (2, "ra")):
                v = np.full(len(te), np.nan, np.float32)
                for s in range(0, len(te), 64):
                    b = te[s:s + 64]; ok = (kb[b] == 0) if t == 2 else np.ones(len(b), bool)
                    if ok.any():
                        x = torch.from_numpy(lay(K, kb[b][ok], kr[b][ok], np.full(int(ok.sum()), t))).to(dev).float()
                        v[s:s + 64][ok] = head(F.cua_so(F.chay_tren(layers, x), P[b][ok]).float()).float().cpu().numpy()
                o[nm] = v
        pm = os.path.join(RD, f"m_{tag}_f{f}.pt"); torch.save({n: p.detach().cpu() for n, p in W.items()}, pm + ".tmp"); os.replace(pm + ".tmp", pm)
        np.savez(ra + ".tmp.npz", kb=kb[te], kr=kr[te], **o); os.replace(ra + ".tmp.npz", ra)
        m0 = kb[te] == 0
        print(f"fold {f}: xong {time.time() - t0:.0f}s, {nra} luot RA; AUC khoi 0 sach {roc_auc_score(Y[te][m0], o['sach'][m0]):.3f} "
              f"tang {roc_auc_score(Y[te][m0], o['tang'][m0]):.3f} ra {roc_auc_score(Y[te][m0], o['ra'][m0]):.3f}", flush=True)
        del layers, head, opt; torch.cuda.empty_cache()


def oof():
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop")); import kh as K
    from sklearn.metrics import roc_auc_score
    tag = arg("--tag"); G = FB.bang("ghep"); N = len(G["id"]); o = np.full(N, np.nan, np.float32); Z = {}
    for f in range(5):
        z = np.load(os.path.join(RD, f"oof_{tag}_f{f}.npz")); m = z["kb"] == 0
        for nm in ("sach", "tang", "ra"):
            Z.setdefault(nm, np.full(N, np.nan, np.float32))[z["kr"][m]] = z[nm][m]
    o = Z["sach"]; assert not np.isnan(o).any(); np.save(os.path.join(RD, f"oof_ft_{tag}.npy"), o)
    hb = json.load(open(os.path.join(KHO, "experts/P4/n1211/gem/c/goi/weights/hs_bg.json")))
    json.dump({"vi": K.hang_so(o), "en": hb["en"], "ghi_chu": f"vi = kh.hang_so(oof_ft_{tag}); en = hs_bg goi"}, open(os.path.join(RD, f"hs_{tag}.json"), "w"), indent=1)
    # bao kem: so voi bg cung seed tren khoi ghep (OOF sach / tang cu / RA)
    old = {"ra": ("n1116_ft_ben", "bg"), "ra_s1": ("n1117_ket_hop", "bg_s1"), "ra_s2": ("n1117_ket_hop", "bg_s2")}[tag]
    B = {}
    for f in range(5):
        z = np.load(os.path.join(KHO, "experts/P4/cache", old[0], f"oof_{old[1]}_f{f}.npz")); m = z["kb"] == 0
        for nm in ("sach", "tang"):
            B.setdefault(nm, np.full(N, np.nan, np.float32))[z["kr"][m]] = z[nm][m]
    y = G["y"]; vi = G["vi"].astype(bool)
    for nm, sel in (("tat ca", np.ones(N, bool)), ("vi", vi)):
        print(f"{tag} {nm}: AUC sach {roc_auc_score(y[sel], Z['sach'][sel]):.4f} (cu {roc_auc_score(y[sel], B['sach'][sel]):.4f}) · tang cu {roc_auc_score(y[sel], Z['tang'][sel]):.4f} "
              f"(cu {roc_auc_score(y[sel], B['tang'][sel]):.4f}) · RA {roc_auc_score(y[sel], Z['ra'][sel]):.4f}; corr sach vs cu {np.corrcoef(Z['sach'][sel], B['sach'][sel])[0, 1]:.4f}", flush=True)
    print("hs vi", {k: [round(x, 3) for x in v] for k, v in json.load(open(os.path.join(RD, f"hs_{tag}.json")))["vi"].items()}, "| goc", {k: [round(x, 3) for x in v] for k, v in hb["vi"].items()})


# ------------------------------------------------------------------ buoc 0 (nhu q4.py; chi thay bg + hs vi)
def ds0():
    R = [r for r in json.load(open(os.path.join(P7, "ds.json"))) if r["lang"] == "vi" and r["nhom"] in ("thay", "that")]
    return [r for r in R if r["nhom"] == "that" or r["voip"]]


def q4():
    import importlib.util
    sp = importlib.util.spec_from_file_location("gem_goi_score", os.path.join(KHO, "experts", "P4", "n1211", "gem", "c", "goi", "score.py"))
    SC = importlib.util.module_from_spec(sp); sys.modules["gem_goi_score"] = SC; sp.loader.exec_module(SC)
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    tag = arg("--tag", "ra"); hs = json.load(open(os.path.join(RD, f"hs_{tag}.json")))
    d0 = SC.duong; SC.duong = lambda f, d0=d0: {**d0(f), "bg": [os.path.join(RD, f"m_{tag}_f{f}.pt")]}
    n0 = SC.nap
    def nap(fold=5, dev="cpu", n0=n0):
        R = n0(fold, dev); R["bg"] = {**R["bg"], "vi": hs["vi"][str(fold)]}; return R
    SC.nap = nap
    j, m = int(arg("--shard")), int(arg("--nshard")); F1 = C.fuse1()
    R = [r for k, r in enumerate(ds0()) if k % m == j]
    keys = sorted([(r, v) for r in R for v in (("c", "qc") if r["nhom"] == "thay" else ("c",))], key=lambda q: (q[0]["fold"], q[0]["id"], q[1]))
    p = os.path.join(RD, f"q4_{tag}_{j}.pkl"); out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}; t0 = time.time()
    for n, (r, v) in enumerate(keys):
        k = f"{r['id']}|{v}"
        if k in out:
            continue
        x = SC.S.doc_wav(r["wav"] if v == "c" else os.path.join(Q4, "c", r["id"] + ".wav"))
        o = SC.score_file(x, {"fuse1": F1[r["id"]], "lang": r["lang"]}, fold=r["fold"], dev="cuda", bo=("mep", "w6_1", "w4", "g6"))
        out[k] = np.stack([o["ghep"], o["xoa"]], 1).astype(np.float16)
        if n % 20 == 0:
            pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"  {n}/{len(keys)}: {time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"q4 shard {j}: {len(out)} -> {p}, {time.time() - t0:.0f}s")


def bao():
    tag = arg("--tag", "ra"); O = {}
    for q in range(int(arg("--nshard", "2"))):
        O.update(pickle.load(open(os.path.join(RD, f"q4_{tag}_{q}.pkl"), "rb")))
    R = ds0(); that = [r for r in R if r["nhom"] == "that"]; thay = [r for r in R if r["nhom"] == "thay"]
    tau = float(np.quantile([float(O[f"{r['id']}|c"][:, 0].max()) for r in that], 0.98, method="higher"))
    bat = lambda c, js: [bool(np.asarray(c, np.float32)[max(int(t / 0.02) - 25, 0):int(t / 0.02) + 26].max() >= tau) for t in js]  # noqa: E731
    bc = sum(z for r in thay for z in bat(O[f"{r['id']}|c"][:, 0], r["g"])); bt = sum(z for r in thay for z in bat(O[f"{r['id']}|qc"][:, 0], r["g"]))
    nm = sum(len(r["g"]) for r in thay); fa = sum(float(O[f"{r['id']}|c"][:, 0].max()) >= tau for r in that if r["voip"])
    ok1, ok2 = bt / max(bc, 1) >= 0.80, bc >= 63
    s = (f"## RA buoc 0 ({tag}): {len(thay)} tep thay vi / {nm} moc, tau ghep vi (p98 {len(that)} tep that sach, ban moi) {tau:.4f} (nen 0,994)\n"
         f"- bat sach {bc} (nen 64, can >= 63) {'QUA' if ok2 else 'TRUOT'}\n- bat qua RIR + AGC {bt} (nen 48); ti so {bt / max(bc, 1):.3f} (nen 0,750, can >= 0,80) {'QUA' if ok1 else 'TRUOT'}\n"
         f"- tep that vi sach bi bao ghep (50 tep co ban VoIP o PP7) {fa} (nen 2)\n- **BUOC 0: {'QUA' if ok1 and ok2 else 'TRUOT'}**")
    print(s); open(os.path.join(RD, f"buoc0_{tag}.md"), "w", encoding="utf-8").write(s + "\n")


# ------------------------------------------------------------------ bo thuc te: diem day LoRA ra (seed 0) tren tep vi (= kh.py day --tag _bg, 9j_02)
def day():
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop")); import kh
    import argparse, glob
    kh.CDK = RD
    bo = sorted(os.path.basename(p)[len("day_ft_bg_"):-4] for p in glob.glob(os.path.join(KHO, "experts/P4/cache/n1117_ket_hop/day_ft_bg_p4_*.pkl")))
    print("bo:", bo, flush=True); kh.day(argparse.Namespace(tag="_ra", bo=bo))


# ------------------------------------------------------------------ cong #604 (B) tren records LEN cua g2cra (sau m4.py chac + bang)
def cong():
    sys.path.insert(0, KHO)
    for d in ("n1211/w", "n1211/wg"):
        sys.path.insert(0, os.path.join(KHO, "experts/P4", d))
    import w as Wm, wg as WG
    from experts.P4 import common as C
    CH = Wm.CH; it = C.items_nat(); G6 = Wm.nap("_g6"); S3 = ("vft4v", "vft4vs1", "vft4vs2"); D = os.path.join(KHO, "experts/P4/cache/n1212_gem2_c/g2cra")
    M = {}
    for lg, R in (("vi", "R1"), ("en", "R0")):
        ids = [r["id"] for r in Wm.rec(lg, S3[0])]
        def doc(p):
            d = {r["id"]: r for r in pickle.load(open(p, "rb"))}; return [d[i] for i in ids]
        b = [doc(WG.W4.format(lg=lg, R=R, s=s)) for s in S3]
        if lg == "vi":
            b = [[Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *WG.MK[it[r["id"]]["fold"]]) for r in x] for x in b]
        n = pickle.load(open(os.path.join(D, f"rec_{lg}_cuoi.pkl"), "rb")); assert all([r["id"] for r in x] == ids for x in n)
        M[lg] = (np.stack([CH.vec(x) for x in b]), np.stack([CH.vec(x) for x in n]), np.array([r["expected"] == "01" for r in b[0]]))
    def m(lg, k):
        X0, X1, _ = M[lg]; return [CH.chi(X0[j].sum(0))[k] for j in range(3)], [CH.chi(X1[j].sum(0))[k] for j in range(3)]
    def t(lg):
        X0, X1, real = M[lg]; return [X0[j][:, 0].sum() for j in range(3)], [X1[j][:, 0].sum() for j in range(3)]
    L = ["| ngôn ngữ | chỉ tiêu | nền W45 TB | RA TB | Δ | RA theo nền |", "|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for k in ("7a", "7b", "10P4", "11P4"):
            a, b = m(lg, k); L.append(f"| {lg} | {k} | {np.mean(a):.4f} | {np.mean(b):.4f} | {np.mean(b) - np.mean(a):+.4f} | {' / '.join('%.4f' % v for v in b)} |")
        a, b = t(lg); L.append(f"| {lg} | tệp thật bị báo | {np.mean(a):.1f} ({' / '.join('%d' % v for v in a)}) | {np.mean(b):.1f} | {np.mean(b) - np.mean(a):+.1f} | {' / '.join('%d' % v for v in b)} |")
    g1 = all(np.mean(t(lg)[1]) <= np.mean(t(lg)[0]) + 1 and all(y <= x + 2 for x, y in zip(*t(lg))) for lg in ("vi", "en"))
    mm = lambda lg, k: (np.mean(m(lg, k)[0]), np.mean(m(lg, k)[1]))  # noqa: E731
    g2 = mm("vi", "10P4")[1] >= mm("vi", "10P4")[0] + 0.000 and mm("vi", "7a")[1] >= mm("vi", "7a")[0] - 0.005
    g3 = all(mm("vi", k)[1] >= mm("vi", k)[0] - 0.005 for k in ("7a", "10P4", "11P4"))
    g4 = all(mm("en", k)[1] >= mm("en", k)[0] - 0.005 for k in ("7b", "10P4", "11P4"))
    v = lambda x: "✅" if x else "❌"  # noqa: E731
    L += ["", f"G1 {v(g1)} · G2 (10P4 vi ≥ nền + 0,000 & 7a vi ≥ nền − 0,005) {v(g2)} · G3 {v(g3)} · G4 {v(g4)} ⇒ OOF **{'QUA' if g1 and g2 and g3 and g4 else 'TRƯỢT'}**"]
    s = "\n".join(L); print(s); open(os.path.join(KHO, "experts/P4/n1212/gem2/c/out/ra_cong.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    {"tang": tang, "cache": cache, "hoc": hoc, "oof": oof, "q4": q4, "bao": bao, "day": day, "cong": cong}[CMD]()
