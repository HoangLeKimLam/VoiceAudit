# -*- coding: utf-8 -*-
"""ssl_lon (lanes/P4/moi_1116/BRIEF.md): backbone SSL LON dong bang lam tin hieu DOC LAP cho moi XOA.
  tam            : bang tam -> cache/tam.pkl. (a) = ung vien ung.pkl (nhan yx cua lab_x.npz, +-0,1 s), (b) = DAY: moi moc xoa that
                   + am ngau nhien (5 / tep that, 2 / tep sua; cach moi moc sua >= 1 s). Kem H6 (h6i8f_vft4v cot 1), X1, kind, fade.
  trich --bb B   : (GPU) chay CA tep qua backbone, giu NL tang, cat +-25 khung (50 fps) quanh moi tam -> cache/f_<B>.npy (N, NL, 51, D) fp16
  hoc --bb B     : (GPU) dau nho (tron tang -> conv1d -> attention pool), 5 fold theo nguoi, 1 seed -> cache/oof_<B>.npy (logit)
  bao            : bang AUC -> stdout (markdown)
  selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HUB = os.path.join(os.environ.get("HF_HOME", ""), "hub")          # giu TRUOC khi v6.common.setup_env ghi de HF_HOME (items_nat)
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1116_ssl_lon")
UNG = os.path.join(C.P4, "cache", "n1113_h6i8")
H6 = os.path.join(C.OOF_DIR, "h6i8f_vft4v.pkl")
HW = 25                                       # +-25 khung 20 ms = +-0,5 s
BB = {  # ten: (repo HF, tang giu (chi so hidden_states), giay phep)
    "w2vbert": ("facebook/w2v-bert-2.0", (6, 10, 14, 18), "MIT"),
    "xlsr1b": ("facebook/wav2vec2-xls-r-1b", (10, 18, 26, 34), "Apache-2.0"),
    "gust": ("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", (6, 9, 12, 16), "Apache-2.0"),
}


def tam(a) -> None:
    import soundfile as sf
    items = C.items_nat(); tab = pickle.load(open(os.path.join(UNG, "ung.pkl"), "rb"))
    lab = np.load(os.path.join(UNG, "x1", "lab_x.npz")); h6 = pickle.load(open(H6, "rb"))
    x1 = np.full(len(tab["id"]), np.nan)
    for f in range(5):
        x = np.load(os.path.join(UNG, "x1", f"pred_f{f}.npy")); x1[x[:, 0].astype(int)] = x[:, 1]
    rng = np.random.default_rng(0)
    R = {k: [] for k in ("id", "tc", "nhom", "y", "x1")}
    for k, (i, t) in enumerate(zip(tab["id"], tab["t"])):
        R["id"].append(i); R["tc"].append((t + 0.5) * C.DT); R["nhom"].append("a"); R["y"].append(int(lab["yx"][k])); R["x1"].append(x1[k])
    goc = sorted(i for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en"))
    for i in goc:
        it = items[i]; dur = sf.info(it["wav"]).duration; _, xo = C.joints2(it["meta"])
        moc = [e[k] for e in it["meta"].get("edits", []) for k in ("start", "end", "joint") if e.get(k) is not None]
        for j in xo:
            R["id"].append(i); R["tc"].append(j); R["nhom"].append("b"); R["y"].append(1); R["x1"].append(np.nan)
        n, thu = (5 if it["real"] else 2), 0
        while n and thu < 200:
            thu += 1; t = rng.uniform(0.6, max(dur - 0.6, 0.7))
            if all(abs(t - m) >= 1.0 for m in moc):
                R["id"].append(i); R["tc"].append(t); R["nhom"].append("b"); R["y"].append(0); R["x1"].append(np.nan); n -= 1
    T = {k: np.array(v) for k, v in R.items()}
    ids = T["id"]
    T["fold"] = np.array([items[i]["fold"] for i in ids]); T["vi"] = np.array([items[i]["meta"]["lang"] == "vi" for i in ids])
    T["real"] = np.array([bool(items[i]["real"]) for i in ids]); T["vss"] = np.array([items[i]["meta"].get("source") == "vss" for i in ids])
    T["kind"] = np.array([items[i]["kind"] for i in ids])
    T["fade"] = np.array([max([e.get("fade_ms") or 0 for e in items[i]["meta"].get("edits", []) if e.get("sub") == "cat_bo"] or [np.nan]) for i in ids], float)
    hc, hm = np.full(len(ids), np.nan), np.full(len(ids), np.nan)        # H6 tai khung tam / max +-0,5 s
    for k, (i, tc) in enumerate(zip(ids, T["tc"])):
        if i in h6:
            c = np.asarray(h6[i][:, 1], np.float32); f = min(int(tc / C.DT), len(c) - 1)
            hc[k] = c[f]; hm[k] = c[max(f - HW, 0):f + HW + 1].max()
    T["h6"], T["h6m"] = hc, hm
    T["wav"] = {i: items[i]["wav"] for i in set(ids.tolist())}
    pickle.dump(T, open(os.path.join(CD, "tam.pkl"), "wb"))
    for g in "ab":
        m = T["nhom"] == g
        print(f"nhom {g}: {m.sum()} tam, duong {T['y'][m].sum()} (vi {(T['y'][m] & T['vi'][m]).sum()}), tep {len(set(ids[m]))}")
    b = (T["nhom"] == "b") & (T["y"] == 1) & T["vi"]
    print(f"moc xoa vi: {b.sum()}, khong ung vien (H6 max < 0,02): {(T['h6m'][b] < 0.02).mean():.3f}, thieu H6 {np.isnan(T['h6m'][b]).sum()}")


def nap_tam(a):
    return pickle.load(open(os.path.join(CD, "tam_hn.pkl" if a.hn else "tam.pkl"), "rb"))


def tam_hn(a) -> None:
    """Am KHO tu cham day OOF (day_<bb>_m.pkl): <= 3 dinh cao nhat / tep goc (cach >= 0,3 s), cach moi moc sua >= 1 s -> nhom "c", y 0; tam_hn.pkl = tam + c."""
    from scipy.signal import find_peaks
    T = pickle.load(open(os.path.join(CD, "tam.pkl"), "rb")); P = pickle.load(open(os.path.join(CD, f"day_{a.bb}_m.pkl"), "rb")); items = C.items_nat()
    R = {k: [] for k in ("id", "tc")}
    for i, s in P.items():
        moc = [e[k] for e in items[i]["meta"].get("edits", []) for k in ("start", "end", "joint") if e.get(k) is not None]
        pk, pr = find_peaks(np.asarray(s, float), distance=15)
        n = 0
        for t in pk[np.argsort(-pr.get("peak_heights", np.asarray(s, float)[pk]))] if len(pk) else []:
            tc = (t + 0.5) * C.DT
            if all(abs(tc - m) >= 1.0 for m in moc) and 0.5 <= tc:
                R["id"].append(i); R["tc"].append(tc); n += 1
            if n == 3:
                break
    ids = np.array(R["id"]); n = len(ids)
    new = {"id": ids, "tc": np.array(R["tc"]), "nhom": np.array(["c"] * n), "y": np.zeros(n, int), "x1": np.full(n, np.nan),
           "fold": np.array([items[i]["fold"] for i in ids]), "vi": np.array([items[i]["meta"]["lang"] == "vi" for i in ids]),
           "real": np.array([bool(items[i]["real"]) for i in ids]), "vss": np.array([items[i]["meta"].get("source") == "vss" for i in ids]),
           "kind": np.array([items[i]["kind"] for i in ids]), "fade": np.full(n, np.nan), "h6": np.full(n, np.nan), "h6m": np.full(n, np.nan)}
    T2 = {k: (dict(T["wav"], **{i: items[i]["wav"] for i in set(ids.tolist())}) if k == "wav" else np.r_[T[k], new[k]]) for k in T}
    pickle.dump(T2, open(os.path.join(CD, "tam_hn.pkl"), "wb"))
    print(f"tam_hn: them {n} am kho (tep that {new['real'].sum()}), tong {len(T2['id'])}")


def nap_bb(name, dev):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    repo = BB[name][0]
    fx = AutoFeatureExtractor.from_pretrained(repo, cache_dir=HUB)
    m = AutoModel.from_pretrained(repo, cache_dir=HUB, dtype=torch.float16 if dev == "cuda" else torch.float32).eval().to(dev)
    return fx, m


def trich(a) -> None:
    import torch
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"; hf = dev == "cuda"
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    T = nap_tam(a); L = BB[a.bb][1]; sfx = "_c" if a.hn else ""
    if a.hn:                                                                           # chi trich hang am kho (nhom c), file rieng
        T = {k: (v if k == "wav" else v[T["nhom"] == "c"]) for k, v in T.items()}
    N = len(T["id"])
    fx, m = nap_bb(a.bb, dev); D = m.config.hidden_size
    out = np.lib.format.open_memmap(os.path.join(CD, f"f_{a.bb}{sfx}.npy.tmp"), "w+", np.float16, (N, len(L), 2 * HW + 1, D))
    import soundfile as sf
    ids = sorted(dict.fromkeys(T["id"].tolist()), key=lambda i: -sf.info(T["wav"][i]).frames)[: a.lim or None]   # dai nhat truoc: dinh VRAM lo som
    t0, giay = time.time(), 0.0
    for n, i in enumerate(ids):
        r = np.where(T["id"] == i)[0]; x = doc_wav(T["wav"][i]); giay += len(x) / 16000
        inp = fx(x, sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 and hf else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            hs = m(**inp, output_hidden_states=True).hidden_states
        H = torch.stack([hs[l][0] for l in L])                                        # (NL, F, D)
        H = torch.nn.functional.pad(H, (0, 0, HW, HW)).cpu().numpy()
        for k in r:
            f = int(T["tc"][k] / C.DT); f = min(f, H.shape[1] - 2 * HW - 1)
            out[k] = H[:, f:f + 2 * HW + 1]
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} tep, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20 if hf else 0:.0f} MiB, H {H.shape}, x {len(x) / 16000:.2f}s", flush=True)
    out.flush(); del out
    if not a.lim:
        os.replace(os.path.join(CD, f"f_{a.bb}{sfx}.npy.tmp"), os.path.join(CD, f"f_{a.bb}{sfx}.npy"))
    dt = time.time() - t0
    print(f"trich {a.bb}: {len(ids)} tep, {giay / 3600:.2f} h am, {dt:.0f}s, RTF {dt / giay:.4f}, VRAM dinh (allocated) "
          f"{torch.cuda.max_memory_allocated() / 2**20 if hf else 0:.0f} MiB, reserved {torch.cuda.max_memory_reserved() / 2**20 if hf else 0:.0f} MiB, "
          f"so tham so {sum(p.numel() for p in m.parameters()) / 1e6:.0f} M", flush=True)


def dau(NL, D):
    import torch
    nn = torch.nn

    class Dau(nn.Module):
        def __init__(s):
            super().__init__()
            s.w = nn.Parameter(torch.zeros(NL)); s.ln = nn.LayerNorm(D); s.p = nn.Linear(D, 128)
            s.c = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
            s.a = nn.Linear(128, 1); s.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))

        def forward(s, x):                                                            # x (B, NL, 51, D)
            h = (torch.softmax(s.w, 0)[None, :, None, None] * x).sum(1)
            h = s.c(s.p(s.ln(h)).transpose(1, 2)).transpose(1, 2)                     # (B, 51, 128)
            at = torch.softmax(s.a(h), 1); mid = h[:, HW - 2:HW + 3].mean(1)
            return s.o(torch.cat([(at * h).sum(1), mid], 1))[:, 0]
    return Dau()


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = nap_tam(a)
    t0 = time.time(); F = np.load(os.path.join(CD, f"f_{a.bb}.npy"), mmap_mode="r")
    F = np.concatenate([F, np.load(os.path.join(CD, f"f_{a.bb}_c.npy"))]) if a.hn else F
    F = torch.from_numpy(np.ascontiguousarray(F[: a.lim or None])); N = len(F); assert a.lim or N == len(T["id"])
    print(f"nap {a.bb} {tuple(F.shape)} {time.time() - t0:.0f}s", flush=True)
    Y = torch.from_numpy(T["y"][:N].astype(np.float32)); fold = T["fold"][:N]; oof = np.full(N, np.nan)
    rng = np.random.default_rng(a.seed)
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        m = dau(F.shape[1], F.shape[3]).to(dev); opt = torch.optim.AdamW([{"params": [m.w], "lr": 2e-2, "weight_decay": 0}, {"params": [p for n, p in m.named_parameters() if n != "w"]}], 1e-3, weight_decay=0.01)
        steps = a.ep * (len(tr) // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [2e-2, 1e-3], total_steps=steps, pct_start=0.1)
        m.train(); st = 0
        for _ in range(a.ep):
            for b in np.array_split(rng.permutation(tr), len(tr) // a.bs):
                b = torch.from_numpy(b)
                with torch.autocast(dev, torch.float16, enabled=dev == "cuda"):
                    lo = torch.nn.functional.binary_cross_entropy_with_logits(m(F[b].to(dev).float()), Y[b].to(dev))
                opt.zero_grad(); lo.backward(); opt.step(); sch.step(); st += 1
        m.eval()
        with torch.no_grad():
            for s in range(0, len(te), 512):
                b = torch.from_numpy(te[s:s + 512]); oof[te[s:s + 512]] = m(F[b].to(dev).float()).float().cpu().numpy()
        vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
        print(f"fold {f}: hoc {len(tr)}, cham {len(te)}, loss cuoi {lo.item():.4f}, tron tang {torch.softmax(m.w, 0).detach().cpu().numpy().round(2)}, "
              f"{time.time() - t0:.0f}s, VRAM dinh {vram:.0f} MiB", flush=True)
        if a.luu:
            torch.save(m.state_dict(), os.path.join(CD, f"m_{a.bb}{a.tag}_f{f}.pt"))
    np.save(os.path.join(CD, f"oof_{a.bb}{a.tag}.npy"), oof)


def day(a) -> None:
    """(GPU) cham DAY moi tep goc natvi / naten: backbone ca tep, dau cua fold CUA tep, cua so moi 2 khung (40 ms) -> cache/day_<bb>.pkl {id: logit (T,) 20 ms}."""
    import soundfile as sf
    import torch
    torch.set_num_threads(1); dev = "cuda"
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    items = C.items_nat(); L = BB[a.bb][1]
    ids = sorted((i for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav") and v["meta"].get("lang") in ("vi", "en")),
                 key=lambda i: -sf.info(items[i]["wav"]).frames)[: a.lim or None]
    fx, m = nap_bb(a.bb, dev); D = m.config.hidden_size; heads = []
    for f in range(5):
        h = dau(len(L), D).to(dev).eval(); h.load_state_dict(torch.load(os.path.join(CD, f"m_{a.bb}{a.tag}_f{f}.pt"), map_location=dev)); heads.append(h)
    out, t0, giay = {}, time.time(), 0.0
    for n, i in enumerate(ids):
        x = doc_wav(items[i]["wav"]); giay += len(x) / 16000
        inp = fx(x, sampling_rate=16000, return_tensors="pt")
        inp = {k: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for k, v in inp.items()}
        with torch.no_grad():
            hs = m(**inp, output_hidden_states=True).hidden_states
            H = torch.nn.functional.pad(torch.stack([hs[l][0] for l in L]), (0, 0, HW, HW))     # (NL, F + 2HW, D)
            Fn = H.shape[1] - 2 * HW; c = torch.arange(0, Fn, 2, device=dev); s = []
            for b in range(0, len(c), 128):
                cc = c[b:b + 128]; w = H[:, cc[:, None] + torch.arange(2 * HW + 1, device=dev)[None]]       # (NL, B, 51, D)
                s.append(heads[items[i]["fold"]](w.transpose(0, 1).float()).float())
            s = torch.cat(s).cpu().numpy()
        T = int(round(len(x) / 16000 / C.DT)); out[i] = np.repeat(s, 2)[:T].astype(np.float16)
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} tep, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    pickle.dump(out, open(os.path.join(CD, f"day_{a.bb}{a.tag}.pkl"), "wb"))
    dt = time.time() - t0
    print(f"day {a.bb}: {len(ids)} tep, {giay / 3600:.2f} h, {dt:.0f}s, RTF {dt / giay:.4f}, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)


def bao_day(a) -> None:
    """Ty le moc xoa BAT (max +-0,5 s >= tau, tau = phan vi 0,995 'higher' cua max tep THAT goc) cho H6, probe, va hop max(ECDF H6, ECDF probe)."""
    items = C.items_nat(); h6 = pickle.load(open(H6, "rb")); P = pickle.load(open(os.path.join(CD, f"day_{a.bb}{a.tag}.pkl"), "rb"))
    q = lambda v: np.quantile(v, 0.995, method="higher")                                                     # noqa: E731
    for lgn in ("vi", "en"):
        ids = [i for i in P if items[i]["meta"]["lang"] == lgn and i in h6]
        that = [i for i in ids if items[i]["real"] and not (lgn == "vi" and items[i]["meta"].get("source") == "vss")]   # nhu BRIEF: vi bo VSS (tau H6 0,983)
        col = {"H6": {i: np.asarray(h6[i][:, 1], np.float32) for i in ids}, a.bb: {i: np.asarray(P[i], np.float32) for i in ids}}
        mx = {k: np.sort([v[i].max() for i in that]) for k, v in col.items()}
        col["hop"] = {i: np.maximum(*[np.searchsorted(mx[k], col[k][i][:min(len(col["H6"][i]), len(col[a.bb][i]))], "right") / len(mx[k]) for k in ("H6", a.bb)]) for i in ids}
        tau = {k: q([v[i].max() for i in that]) for k, v in col.items()}
        J = [(i, j) for i in ids for j in C.joints2(items[i]["meta"])[1]]
        def bat(k, i, j):
            c = col[k][i]; f = int(j / C.DT); return c[max(f - HW, 0):f + HW + 1].max() >= tau[k]
        nh = [col["H6"][i][max(int(j / C.DT) - HW, 0):int(j / C.DT) + HW + 1].max() < 0.02 for i, j in J]
        ky = [items[i]["kind"] == "xoa_loi_ky" for i, _ in J]
        print(f"{lgn}: {len(that)} tep that, {len(J)} moc xoa; tau " + ", ".join(f"{k} {v:.3f}" for k, v in tau.items()))
        for k in col:
            b = np.array([bat(k, i, j) for i, j in J])
            print(f"  {k}: bat {b.mean():.3f} | nhom khong ung vien ({sum(nh)}) {b[nh].mean():.3f} | xoa_loi_ky ({sum(ky)}) {b[ky].mean():.3f}")


def gop_day(a) -> None:
    """Cot xoa vi = max(nen, g(probe day)); g: noi suy logit theo phan vi max tep THAT khong VSS cua FOLD KHAC (nen vs probe), duoi trung vi -> 0,
    tren dinh: ngoai suy doc 1. en giu nguyen nen. --nen_arm h6wxa -> oof/<nen_arm>d_<s>.pkl"""
    items = C.items_nat(); P = pickle.load(open(os.path.join(CD, f"day_{a.bb}{a.tag}.pkl"), "rb"))
    for s in ("vft4v", "vft4vs1", "vft4vs2"):
        B = pickle.load(open(os.path.join(C.OOF_DIR, f"{a.nen_arm}_{s}.pkl"), "rb")); out = dict(B); n = 0
        vi = [i for i in B if i in P and items.get(i, {}).get("meta", {}).get("lang") == "vi"]
        ref = [i for i in vi if items[i]["real"] and items[i]["meta"].get("source") != "vss"]
        for f in range(5):
            r = [i for i in ref if items[i]["fold"] != f]
            mp = np.sort([float(np.max(P[i])) for i in r]); mb = np.sort(lg([float(np.max(B[i][:, 1])) for i in r]))
            med = np.median(mp)
            for i in (i for i in vi if items[i]["fold"] == f):
                x = np.asarray(P[i], np.float64); u = np.interp(x, mp, mb) + np.maximum(x - mp[-1], 0)
                g = np.where(x >= med, 1 / (1 + np.exp(-u)), 0.0)
                c = np.asarray(B[i], np.float32).copy(); m = min(len(c), len(g)); c[:m, 1] = np.maximum(c[:m, 1], g[:m]); out[i] = c; n += 1
        print(f"{a.nen_arm}d_{s}: {n} tep vi ->", C.save_oof(f"{a.nen_arm}d_{s}", out), flush=True)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(s)
    return roc_auc_score(y[ok], s[ok]) if ok.sum() and len(np.unique(y[ok])) == 2 else float("nan")


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def bao(a) -> None:
    from scipy.stats import spearmanr
    T = nap_tam(a); N = len(T["id"])
    S = {b: np.load(os.path.join(CD, f"oof_{b}.npy"))[:N] for b in a.bbs if os.path.exists(os.path.join(CD, f"oof_{b}.npy"))}
    S = {b: np.r_[v, np.full(N - len(v), np.nan)] for b, v in S.items()}             # oof cu (khong co nhom c) -> nan o hang c
    y, vi = T["y"] == 1, T["vi"]; am = ~y & T["real"] & ~(T["vss"] & vi)                  # am: tep that, bo VSS o vi (nhu x1.cong)
    A, B = T["nhom"] == "a", T["nhom"] == "b"
    # z TB voi H6 (logit), z theo fold: chuan hoa bang trung vi / p99 cua am o fold khac — chi de uoc AUC sau khi ghep
    def zf(s, ref):
        z = np.full(N, np.nan)
        for f in range(5):
            r = ref & (T["fold"] != f) & ~np.isnan(s); te = T["fold"] == f
            z[te] = (s[te] - np.median(s[r])) / (np.percentile(s[r], 99) - np.median(s[r]))
        return z
    print("| tap | nhom duong | n+ / n- | " + " | ".join(S) + " | X1 | H6 |")
    print("|---|---|---|" + "---|" * (len(S) + 2))
    for lgn, L in (("vi", vi), ("en", ~vi)):
        rows = [("(a) tat ca", A, None), ("(a) xoa_loi_ky", A, T["kind"] == "xoa_loi_ky"), ("(a) fade >= 20 ms", A, T["fade"] >= 20),
                ("(b) tat ca", B, None), ("(b) khong ung vien", B, T["h6m"] < 0.02), ("(b) xoa_loi_ky", B, T["kind"] == "xoa_loi_ky"),
                ("(b) fade >= 20 ms", B, T["fade"] >= 20)]
        for nm, G, P in rows:
            pos = G & L & y & (P if P is not None else True); neg = G & L & am; m = pos | neg
            sc = [auc(y[m], s[m]) for s in S.values()] + ([auc(y[m], T["x1"][m])] if nm.startswith("(a)") else [float("nan")]) \
                + [auc(y[m], (T["h6"] if nm.startswith("(a)") else T["h6m"])[m])]
            print(f"| {lgn} {nm} | | {pos.sum()} / {neg.sum()} | " + " | ".join(f"{v:.3f}" for v in sc) + " |")
    print("\nTuong quan voi H6 tren (a) (duong + am nhu tren), va AUC sau z-TB(probe, logit H6):")
    for lgn, L in (("vi", vi), ("en", ~vi)):
        m = A & L & (y | am)
        lh = lg(T["h6"]); zh = zf(lh, A & L & am)
        for b, s in S.items():
            ok = m & ~np.isnan(lh)
            zs = zf(s, A & L & am); zm = (zs + zh) / 2
            print(f"- {lgn} {b}: Pearson(probe, logit H6) {np.corrcoef(s[ok], lh[ok])[0, 1]:.3f}, Spearman {spearmanr(s[ok], lh[ok])[0]:.3f}; "
                  f"Pearson tren duong {np.corrcoef(s[ok & y], lh[ok & y])[0, 1]:.3f}, tren am {np.corrcoef(s[ok & ~y], lh[ok & ~y])[0, 1]:.3f}; "
                  f"AUC H6 {auc(y[ok], lh[ok]):.3f} -> z-TB(probe, H6) {auc(y[ok], zm[ok]):.3f}")


def selftest() -> None:
    import torch
    m = dau(4, 32); x = torch.randn(3, 4, 2 * HW + 1, 32)
    assert m(x).shape == (3,)
    assert abs(auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, np.nan])) - 1) < 1e-9
    print("ssl_lon selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--bb", default="w2vbert"); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--ep", type=int, default=6); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--tag", default=""); ap.add_argument("--luu", action="store_true"); ap.add_argument("--hn", action="store_true"); ap.add_argument("--nen_arm", default="h6wxa"); ap.add_argument("--bbs", nargs="*", default=list(BB))
    a = ap.parse_args()
    {"tam": tam, "tam_hn": tam_hn, "trich": trich, "hoc": hoc, "day": day, "bao_day": bao_day, "gop_day": gop_day, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
