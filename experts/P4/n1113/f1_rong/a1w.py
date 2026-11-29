# -*- coding: utf-8 -*-
"""F1 (HUONG_FABLE_1311, CONTEXT #252): BAN CHEP a1.py voi cua so RONG — WIN = env A1_WIN (giay, mac dinh 0,6); ung ghi ung_w<10*WIN>.pkl / mel_w<10*WIN>.npy (KHONG de tep a1 goc); hoc nap mel bang mmap.
m01_nen_vi A1 (lanes/P4/nghien_cuu_1111/m01_nen_vi.md §7): whisper-small 6 tang dau TINH CHINH, cua so +-0,6 s quanh ung vien kenh ghep,
nhan = cach moc ghep <= 100 ms; OOF 5 fold theo nguoi noi; gop MUON ngoai HGB chi cho tep vi: s = logit(vft) + lam * k * z(new).
  ung      : bang ung vien (dinh cuc dai cot 0 cua vft4v / vft4vs1 / vft4vs2, moi tep nat goc vi + en) + cache log-mel cua so
  hoc      : --fold f [--steps N]  hoc tren fold != f, du doan fold f -> cache/pred_f<f>.npy
  cong     : cong A-0 tren fold 0 (vi, nen vft4v)
  gop      : --nen vft4v ... -> experts/P4/oof/m01_nen_vi_<nen>.pkl (can du 5 fold)
  rtf      : cpu-s/s 1 luong
  selftest"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402

HUB = "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub"
CD = os.environ.get("M01_CD", os.path.join(C.P4, "cache", "n1111_m01_nen_vi"))
SR, HOP, NL, LAM = 16000, 320, 6, 0.5
WIN = float(os.environ.get("A1_WIN", "0.6")); WT = f"w{int(round(WIN * 10))}"
DUOI = float(os.environ.get("A1_DUOI", "0"))                          # F1c: he so loss day duoi (dat truoc 0,5)
L = int(2 * WIN * SR)
NENS = ("vft4v", "vft4vs1", "vft4vs2")
CONG = {"auc": 0.84, "corr": 0.65, "auc_duoi": 0.65}           # cong A-0 dat truoc (m01_nen_vi.md §8)


def dinh(c: np.ndarray) -> np.ndarray:
    """khung ung vien kenh 0 cua mot OOF verify: cuc dai dia phuong > 2e-4 (ra_khung dat p o dinh, 0,7 p hai ben) (ham thuan)."""
    c = np.asarray(c, np.float32)
    l = np.r_[-1, c[:-1]]; r = np.r_[c[1:], -1]
    return np.where((c > 2e-4) & (c >= l) & (c >= r))[0]


def cua_so(n: int, ts) -> tuple[int, np.ndarray, np.ndarray]:
    """nhu k01 wh.cua_so: do dai W, diem bat dau, chi so khung (20 ms) cua ung vien trong cua so (ham thuan)."""
    T = n // HOP; W = min(L, T * HOP)
    st = np.array([int(np.clip(int(t) * HOP - W // 2, 0, T * HOP - W)) for t in ts], np.int64)
    return W, st, np.array([(int(t) * HOP - s) // HOP for t, s in zip(ts, st)], np.int64)


def doc_wav(p: str) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR, (p, sr)
    return x.mean(1) if x.ndim > 1 else x


def fe():
    from transformers import WhisperFeatureExtractor
    return WhisperFeatureExtractor.from_pretrained(glob.glob(f"{HUB}/models--openai--whisper-small/snapshots/*")[0])


def mel(F, xs: list) -> np.ndarray:
    M = F(xs, sampling_rate=SR, return_tensors="np", padding="longest").input_features
    return M[..., : M.shape[-1] // 2 * 2]


# ---------------------------------------------------------------- bang ung vien + cache mel
def ung(a) -> None:
    os.makedirs(CD, exist_ok=True)
    items = C.items_nat()
    V = {n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb")) for n in NENS}
    ids = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it.get("wav")
                 and it["meta"].get("lang") in ("vi", "en") and all(i in v for v in V.values()))
    if a.lim:
        rng = np.random.default_rng(0); ids = sorted(rng.choice(ids, a.lim, replace=False).tolist())
    F = fe(); R = {k: [] for k in ("id", "t", "y", "yx", "fold", "vi", "real", "vss", "k")}; Ms = []
    t0 = time.time()
    for n, i in enumerate(ids):
        it = items[i]; T = min(len(v[i]) for v in V.values())
        ts = np.unique(np.concatenate([dinh(v[i][:T, 0]) for v in V.values()]))
        if not len(ts):
            continue
        x = doc_wav(it["wav"])
        if len(x) < 1.2 * SR:                                            # nhu a1 goc: tep < 1,2 s bo (khong co trong nat)
            continue
        if len(x) < L:                                                   # F1: tep ngan hon cua so rong -> dem 0 cuoi tep (giu DUNG bang ung vien cua a1 goc)
            x = np.pad(x, (0, L - len(x)))
        W, st, kk = cua_so(len(x), ts)
        Ms.append(mel(F, [x[s:s + W] for s in st]).astype(np.float16))
        g, xo = C.joints2(it["meta"])
        for t, k in zip(ts, kk):
            R["id"].append(i); R["t"].append(int(t)); R["k"].append(int(k)); R["fold"].append(int(it["fold"]))
            R["y"].append(int(any(abs(t * C.DT - j) <= C.TOL for j in g))); R["yx"].append(int(any(abs(t * C.DT - j) <= C.TOL for j in xo)))
            R["vi"].append(it["meta"].get("lang") == "vi"); R["real"].append(bool(it["real"])); R["vss"].append(it["meta"].get("source") == "vss")
        if n % 1000 == 0:
            print(f"  {n}/{len(ids)} tep, {len(R['id'])} ung vien, {time.time() - t0:.0f}s", flush=True)
    tab = {k: np.array(v) for k, v in R.items()}
    np.save(os.path.join(CD, f"mel_{WT}.npy"), np.concatenate(Ms))
    pickle.dump(tab, open(os.path.join(CD, f"ung_{WT}.pkl"), "wb"))
    print(f"ung: {len(ids)} tep, {len(tab['id'])} ung vien (vi {tab['vi'].sum()}, duong {tab['y'].sum()}), {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- mo hinh
def mo_hinh(dev: str):
    import torch
    from transformers import WhisperModel

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            e = WhisperModel.from_pretrained(glob.glob(f"{HUB}/models--openai--whisper-small/snapshots/*")[0]).encoder
            e.layers = e.layers[:NL]; e.layer_norm = torch.nn.Identity()
            n = L // HOP
            e.config.max_source_positions = n
            e.embed_positions = torch.nn.Embedding.from_pretrained(e.embed_positions.weight.data[:n].clone(), freeze=True)
            self.e = e
            self.h = torch.nn.Sequential(torch.nn.Linear(3 * 768, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 1))

        def forward(self, x, k):
            Z = self.e(x).last_hidden_state                              # (B, 60, 768)
            k = k.clamp(6, Z.shape[1] - 7)
            ar = torch.arange(Z.shape[1], device=Z.device)[None]
            lm = ((ar >= k[:, None] - 5) & (ar < k[:, None])).float(); rm = ((ar > k[:, None]) & (ar <= k[:, None] + 5)).float()
            le = (Z * lm[..., None]).sum(1) / 5; ri = (Z * rm[..., None]).sum(1) / 5
            return self.h(torch.cat([le, ri, (le - ri).abs()], 1)).squeeze(1)
    return M().to(dev)


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    tab = pickle.load(open(os.path.join(CD, a.ung), "rb")); Mel = np.load(os.path.join(CD, a.mel), mmap_mode="r")
    tr = np.where(tab["fold"] != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mo_hinh(dev)
    opt = torch.optim.AdamW([{"params": m.e.parameters(), "lr": a.lr}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, 1e-3], total_steps=steps, pct_start=0.1)
    y = torch.tensor(tab["y"], dtype=torch.float32); k = torch.tensor(tab["k"]); rng = np.random.default_rng(a.seed)
    rl = torch.tensor(np.asarray(tab["real"], bool))
    m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // a.bs)):
            if st >= steps:
                break
            b = np.sort(b)
            x = torch.from_numpy(np.asarray(Mel[b], np.float32)).to(dev)
            o = m(x, k[b].to(dev)); yb = y[b].to(dev)
            lo = torch.nn.functional.binary_cross_entropy_with_logits(o, yb)
            if DUOI > 0:                                                 # F1c: day duoi — mau am la TEP THAT co diem cao nhat trong lo phai thap hon moi duong
                ng = (yb == 0) & rl[b].to(dev); ps = yb == 1
                if ng.any() and ps.any():
                    lo = lo + DUOI * torch.nn.functional.softplus(o[ng].max() - o[ps]).mean()
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  fold {a.fold} buoc {st}/{steps} loss TB 200 buoc {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros(len(te), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 256):
            b = te[s:s + 256]
            out[s:s + 256] = m(torch.from_numpy(np.asarray(Mel[b], np.float32)).to(dev), k[b].to(dev)).cpu().numpy()
    np.save(os.path.join(CD, f"pred{a.tag}_f{a.fold}.npy"), np.stack([te, out]).astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, f"m{a.tag}_f{a.fold}.pt"))
    from sklearn.metrics import roc_auc_score
    vi = tab["vi"][te]; yy = tab["y"][te]
    au = lambda m_: roc_auc_score(yy[m_], out[m_]) if len(np.unique(yy[m_])) == 2 else float("nan")  # noqa: E731
    print(f"fold {a.fold}: hoc {len(tr)}, du doan {len(te)}; AUC ung vien vi {au(vi):.3f}, en {au(~vi):.3f}; {(time.time() - t0) / 60:.1f} phut")


def nap_pred(tag: str = "", folds=range(5)) -> np.ndarray:
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); p = np.full(len(tab["id"]), np.nan)
    for f in folds:
        a = np.load(os.path.join(CD, f"pred{tag}_f{f}.npy")); p[a[0].astype(int)] = a[1]
    return p


def _lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def cong(a) -> None:
    """A-0 (fold 0, vi, nen vft4v): AUC ung vien >= 0,84; corr logit voi vft4v <= 0,65; AUC co dieu kien (vft4v p >= 0,5) >= 0,65."""
    from sklearn.metrics import roc_auc_score
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); new = nap_pred(a.tag, [0])
    v = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    m = (tab["fold"] == 0) & tab["vi"] & ~(tab["real"] & tab["vss"])
    pv = np.array([float(v[i][t, 0]) for i, t in zip(tab["id"][m], tab["t"][m])])
    keep = pv > 2e-4                                                     # chi dinh cua nen vft4v (bang la hop 3 seed)
    y, n, lv = tab["y"][m][keep], new[m][keep], _lg(pv[keep]); hi = pv[keep] >= 0.5
    r = {"n": int(keep.sum()), "duong": int(y.sum()), "auc": roc_auc_score(y, n), "auc_vft": roc_auc_score(y, lv), "corr": float(np.corrcoef(n, lv)[0, 1]),
         "auc_duoi": roc_auc_score(y[hi], n[hi]), "auc_duoi_vft": roc_auc_score(y[hi], lv[hi]), "n_duoi": int(hi.sum())}
    ok = r["auc"] >= CONG["auc"] and r["corr"] <= CONG["corr"] and r["auc_duoi"] >= CONG["auc_duoi"]
    s = (f"| fold 0 vi (nền vft4v) | n {r['n']} (dương {r['duong']}) | AUC ứng viên {r['auc']:.3f} (vft4v {r['auc_vft']:.3f}; cổng ≥ {CONG['auc']}) | "
         f"corr {r['corr']:.2f} (≤ {CONG['corr']}) | AUC đuôi p≥0,5 {r['auc_duoi']:.3f} (vft4v {r['auc_duoi_vft']:.3f}; n {r['n_duoi']}; ≥ {CONG['auc_duoi']}) | {'ĐẠT' if ok else 'BẠI'} |")
    print(s); print("CONG_OK" if ok else "CONG_BAI")


def gop(a) -> None:
    """oof/m01_nen_vi_<nen>.pkl: tep vi -> dung lai cot 0 tai dinh cua nen: s = logit(p) + LAM * (p99 - trung vi)_vft * z(new);
    z, hang so theo fold: trung vi / p99 tren ung vien tep that vi khong VSS cua fold khac. en, cot 1: giu nguyen."""
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb")); new = nap_pred(a.tag)
    items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    for nen in a.nen:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv = _lg(pv); ok = (pv > 2e-4) & ~np.isnan(new)
        thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
        cst = {}
        for f in range(5):
            r = thatvi & (tab["fold"] != f)
            if r.sum() < 20:                                             # chi xay ra o smoke (it tep)
                print(f"CANH BAO fold {f}: {r.sum()} ung vien tep that vi -> dung moi ung vien vi"); r = tab["vi"] & ok
            mv, qv = np.median(lv[r]), np.percentile(lv[r], 99); mn, qn = np.median(new[r]), np.percentile(new[r], 99)
            cst[f] = (qv - mv) / (qn - mn), mn
        out, nthay, thieu = {}, 0, 0
        for i, s in v.items():
            it = items.get(i); s = np.asarray(s, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc":
                c0 = s[:, 0].copy(); nc = c0.copy(); f = int(it["fold"]); D = dinh(c0); Ds = set(D.tolist())
                for t in D:                                              # chi doi dinh co du doan; hai khung ke nhan cung ti le (khong dinh: giu nguyen)
                    k = key.get((i, int(t)))
                    if k is None or np.isnan(new[k]):
                        thieu += 1; continue
                    sc, mn = cst[f]; p = 1 / (1 + np.exp(-(lv[k] + LAM * sc * (new[k] - mn)))); nthay += 1
                    nc[t] = p
                    for d in (-1, 1):
                        if 0 <= t + d < len(nc) and (t + d) not in Ds:
                            nc[t + d] = min(c0[t + d] * p / c0[t], p)
                s[:, 0] = nc
            out[i] = s
        p = C.save_oof(f"m01_nen_vi{a.tag}_{nen}", out)
        print(f"gop {nen}: thay {nthay} dinh vi, thieu du doan {thieu} -> {p}")


def rtf(a) -> None:
    """cpu-s/s 1 luong cho mo hinh A1 (fold 0) tren tep that vi noi lien; ung vien kenh ghep rai deu k / 16 s; + TB theo so ung vien that."""
    import json
    import torch
    torch.set_num_threads(1)
    m = mo_hinh("cpu"); m.load_state_dict(torch.load(os.path.join(CD, f"m{a.tag}_f0.pt"), map_location="cpu")); m.eval()
    F = fe()
    man = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))
    buf, n = [], 0
    for e in man:
        if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and e["meta"].get("source") != "vss":
            x = doc_wav(os.path.normpath(os.path.join(C.D.V4, e["wav"]))); buf.append(x); n += len(x)
            if n > 310 * SR:
                break
    x0 = np.concatenate(buf); cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])  # noqa: E731

    def chay(x, ts):
        W, st, kk = cua_so(len(x), ts)
        with torch.no_grad():
            m(torch.from_numpy(mel(F, [x[s:s + W] for s in st]).astype(np.float32)), torch.from_numpy(kk))
    chay(x0[:3 * SR], [10, 50, 100])
    res = []
    for s in (3, 10, 60, 300):
        x = x0[: s * SR]; T = len(x) // HOP
        for k in (8, 16):
            kk = k * int(np.ceil(s / 16)); ts = np.linspace(10, T - 10, kk).astype(int)
            c0 = cpu(); chay(x, ts); c = cpu() - c0
            res.append(f"RTF A1 {s}s {kk} ung vien: cpu-s/s {c / s:.4f} (1 luong, load {os.getloadavg()[0]:.0f})")
    tab = pickle.load(open(os.path.join(CD, "ung.pkl"), "rb"))
    m0 = tab["vi"]; ids, cnt = np.unique(tab["id"][m0], return_counts=True)
    c0 = cpu(); chay(x0[:10 * SR], np.linspace(10, 490, 8).astype(int)); per = (cpu() - c0) / 8
    dur = np.array([len(C.frames(i)) * C.DT for i in ids[:400]])
    rtf_t = per * cnt[:400] / dur
    res.append(f"RTF A1 theo ung vien that (natvi, 400 tep, TB {cnt[:400].mean():.1f} ung vien kenh ghep / tep): TB {rtf_t.mean():.4f}, p90 {np.percentile(rtf_t, 90):.4f} cpu-s/s 1 luong; /4 nhan ≈ {rtf_t.mean() / 4:.4f}")
    open(os.path.join(CD, "rtf.txt"), "w").write("\n".join(res) + "\n"); print("\n".join(res))


def selftest() -> None:
    c = np.full(40, 1e-4, np.float32); c[10] = 0.8; c[9] = c[11] = 0.56; c[30] = 0.3; c[29] = c[31] = 0.21
    assert dinh(c).tolist() == [10, 30]
    W, st, kk = cua_so(10 * SR, [0, 250, 499])
    assert W == L and st[0] == 0 and kk[1] == L // HOP // 2 and st[2] + W == 10 * SR // HOP * HOP
    import torch
    torch.set_num_threads(1)
    m = mo_hinh("cpu"); x = (np.random.default_rng(0).normal(size=(2, L)) * 0.05).astype(np.float32)
    M = mel(fe(), list(x)); assert M.shape == (2, 80, L // 160), M.shape
    with torch.no_grad():
        o = m(torch.from_numpy(M.astype(np.float32)), torch.tensor([30, 5]))
    assert o.shape == (2,) and torch.isfinite(o).all()
    print("a1 selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")
    ap.add_argument("--ung", default="ung.pkl"); ap.add_argument("--mel", default="mel.npy"); ap.add_argument("--nen", nargs="*", default=list(NENS))
    a = ap.parse_args()
    {"ung": ung, "hoc": hoc, "cong": cong, "gop": gop, "rtf": rtf, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
