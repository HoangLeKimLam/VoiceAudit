# -*- coding: utf-8 -*-
"""q12_rtf_bag: RTF THAT (wall-clock, torch N luong, taskset) cua ban ung vien ZW(bagK) + X0 + W + X. Hai process tach (v6 he thong / v6 kho, nhu q06 rtf_probe):
  xlsr --thr N --lap L : than XLS-R int8 16 tang, nhanh FT-2 (tu hs[6]), nhanh FT-4v 12 tang int8 (tu hs[0], dung) tren 5 tep natvi + 5 tep naten nguyen_ban
  tv   --thr N --lap L : thanh vien gop muon tren CUNG 10 tep (ung vien tu OOF): A1 whisper / Zipformer x seed "", _s1, _s2 (ZW vi, cong p >= 0,1 va khong cong),
                         W (A1 s0, tep en), X0 (dinh cot 1 >= 0,02: vi Zipformer s0, en A1 s0 + Zipformer s0) + micro chi phi theo kich lo
  bang + quan the: bao.py
Moi so: wall (perf_counter) + cpu (getrusage, moi luong). Tai: getloadavg + %ban cua cac nhan da ghim (/proc/stat) tru phan cua minh."""
from __future__ import annotations

import copy
import json
import os
import resource
import sys
import time

import numpy as np

K = "/data/work/longvnm/local/VoiceAudit_longvnm"
HT = "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p1"
OUT = os.path.join(K, "experts", "P4", "n1111", "q12_rtf_bag", "out")
SR = 16000
SEEDS = ("", "_s1", "_s2")
cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])  # noqa: E731


def pick() -> list:
    """(id, lang, fold, wav) — 1 tep goc 8–30 s moi fold, khong VSS, khong lockbox, theo thu tu manifest; nguyen_ban (vi: dung 5 tep q06 §1) + ghep_thay (tep sua: co ung vien qua cong)."""
    import soundfile as sf
    out = []
    for lang, s, kind in (("vi", "natvi", "nguyen_ban"), ("en", "naten", "nguyen_ban"), ("vi", "natvi", "ghep_thay"), ("en", "naten", "ghep_thay")):
        seen = set()
        for e in json.load(open(f"{K}/data_labels/v6/{s}/manifest.json", encoding="utf-8")):
            if e["kind"] != kind or e["cfg"] != "goc" or e["meta"].get("source") == "vss" or e["meta"].get("lockbox"):
                continue
            w = os.path.normpath(os.path.join(K, "data_labels", "realistic_v4", e["wav"])); f = int(e["meta"]["fold"])
            if f not in seen and 8 <= sf.info(w).duration <= 30:
                seen.add(f); out.append((e["id"], lang, f, w))
            if len(seen) == 5:
                break
    return out[:int(os.environ.get("Q12_N", len(out)))]   # Q12_N: smoke


def doc(w):
    import soundfile as sf
    y, sr = sf.read(w, dtype="float32"); assert sr == SR
    return y.mean(1) if y.ndim > 1 else y


class Ban:
    """% ban cua cac nhan da ghim (tu /proc/stat) trong khoang do, va phan cua process nay."""
    def __init__(self):
        self.cores = sorted(os.sched_getaffinity(0))

    def _s(self):
        r = {}
        for l in open("/proc/stat"):
            p = l.split()
            if p[0].startswith("cpu") and p[0][3:].isdigit() and int(p[0][3:]) in self.cores:
                v = list(map(int, p[1:])); r[int(p[0][3:])] = (sum(v) - v[3] - v[4], sum(v))
        return r

    def __enter__(self):
        self.a, self.c, self.t = self._s(), cpu(), time.perf_counter(); return self

    def __exit__(self, *e):
        b = self._s(); busy = sum(b[k][0] - self.a[k][0] for k in b); tot = sum(b[k][1] - self.a[k][1] for k in b)
        hz = os.sysconf("SC_CLK_TCK"); mine = (cpu() - self.c) * hz
        self.busy = busy / max(tot, 1) * len(self.cores); self.other = max(0.0, busy - mine) / max(tot, 1) * len(self.cores)  # don vi: so nhan


def timed(fn):
    c, t = cpu(), time.perf_counter(); r = fn(); return r, time.perf_counter() - t, cpu() - c


def xlsr(thr: int, laps: int) -> dict:
    import torch
    torch.set_num_threads(thr)
    sys.path.insert(0, HT)
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    from v6.product.fthead import FTHead
    NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
    files = pick()
    full = AutoModelForAudioClassification.from_pretrained(NAME, low_cpu_mem_usage=True); m = full.wav2vec2.eval(); del full
    m.encoder.layers = m.encoder.layers[:16]
    L12 = [copy.deepcopy(m.encoder.layers[i]) for i in range(12)]; ln = copy.deepcopy(m.encoder.layer_norm).float()
    mq = torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
    fx = AutoFeatureExtractor.from_pretrained(NAME)
    H = {f: (FTHead(f"{K}/.tmp_v6/cache/ft_ft2_f{f}.pt", L12, ln, int8=True), FTHead(f"{K}/.tmp_v6/cache/ft_ft4v_f{f}.pt", L12, ln, int8=True)) for f in range(5)}
    assert all(h2.first == 6 and h4.first == 0 and len(h4.layers) == 12 for h2, h4 in H.values())
    X = {i: (fx(doc(w), sampling_rate=SR, return_tensors="pt").input_values, len(doc(w)) / SR, f, lg) for i, lg, f, w in files}
    with torch.no_grad():                                              # khoi dong
        x = X[files[0][0]][0]; hs = mq(x, output_hidden_states=True).hidden_states; H[0][0].chunk_probs(hs[6]); H[0][1].chunk_probs(hs[0])
    R = {"thr": thr, "cores": sorted(os.sched_getaffinity(0)), "files": {i: dict(lang=lg, fold=f, dur=d) for i, (_, d, f, lg) in X.items()}, "laps": []}
    for lap in range(laps):
        rec = {}
        with Ban() as b:
            l0 = os.getloadavg()[0]
            for i, (x, d, f, lg) in X.items():
                with torch.no_grad():
                    hs, w0, c0 = timed(lambda: mq(x, output_hidden_states=True).hidden_states)
                    _, w2, c2 = timed(lambda: H[f][0].chunk_probs(hs[6]))
                    _, w4, c4 = timed(lambda: H[f][1].chunk_probs(hs[0]))
                rec[i] = dict(than=(w0, c0), ft2=(w2, c2), ft4=(w4, c4))
        R["laps"].append(dict(rec=rec, load=l0, busy=b.busy, other=b.other))
        print(f"xlsr thr {thr} lap {lap}: load {l0:.0f}, nhan ghim ban {b.busy:.2f}/{len(b.cores)} (nguoi khac {b.other:.2f}) | "
              + " · ".join(f"{k} wall/s {sum(r[k][0] for r in rec.values()) / sum(X[i][1] for i in rec):.4f}" for k in ("than", "ft2", "ft4")), flush=True)
    return R


def tv(thr: int, laps: int) -> dict:
    import pickle
    import torch
    torch.set_num_threads(thr)
    sys.path.insert(0, K)
    from experts.P4 import common as C
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    files = pick()
    V0 = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))            # cot 0 cua nen ZW (a2z.gop --nen vft4v)
    VS = pickle.load(open(os.path.join(C.OOF_DIR, "m01_nen_vi_vft4v.pkl"), "rb"))  # W (cot 0, en = vft4v) va X0 (cot 1)
    F = A1.fe()

    def a1f(m, x, ts):
        if not len(ts):
            return 0.0, 0.0
        def go():
            W, st, kk = A1.cua_so(len(x), ts)
            for s in range(0, len(ts), 16):
                m(torch.from_numpy(A1.mel(F, [x[a:a + W] for a in st[s:s + 16]]).astype(np.float32)), torch.from_numpy(kk[s:s + 16]))
        with torch.no_grad():
            _, w, c = timed(go)
        return w, c

    def zf(m, x, ts):
        if not len(ts):
            return 0.0, 0.0
        def go():
            W, st, kk = AZ.cua_so(len(x), ts)
            for s in range(0, len(ts), 16):
                m(torch.from_numpy(AZ.fbank([x[a:a + W] for a in st[s:s + 16]]).astype(np.float32)), torch.from_numpy(AZ.k_ra(kk[s:s + 16])))
        with torch.no_grad():
            _, w, c = timed(go)
        return w, c

    def nap(f):
        M = {}
        for t in SEEDS:
            a = A1.mo_hinh("cpu"); a.load_state_dict(torch.load(os.path.join(A1.CD, f"m{t}_f{f}.pt"), map_location="cpu")); M["a1" + t] = a.eval()
            z = AZ.mo_hinh("cpu", nap=False); z.load_state_dict(torch.load(os.path.join(AZ.CD, f"m{t}_f{f}.pt"), map_location="cpu", weights_only=True)); M["zf" + t] = z.eval()
        return M

    info, W = {}, {}
    for i, lg, f, w in files:
        x = doc(w); W[i] = x
        c0, c1 = np.asarray(V0[i])[:, 0], np.asarray(VS[i])[:, 1]; e0 = np.asarray(VS[i])[:, 0]
        D0 = A1.dinh(c0 if lg == "vi" else e0)
        info[i] = dict(lang=lg, fold=f, dur=len(x) / SR, g=[int(t) for t in D0 if (c0 if lg == "vi" else e0)[t] >= 0.1], all=[int(t) for t in D0],
                       x0=[int(t) for t in X0.dinh(c1)])
    R = {"thr": thr, "cores": sorted(os.sched_getaffinity(0)), "files": info, "laps": [{} for _ in range(laps)], "micro": {}}
    for f in range(5):
        fi = [i for i in info if info[i]["fold"] == f]
        if not fi:
            continue
        M = nap(f)
        x = W[fi[0]]; a1f(M["a1"], x, [50, 100]); zf(M["zf"], x, [50, 100])             # khoi dong
        for lap in range(laps):
            with Ban() as b:
                for i in fi:
                    x, d = W[i], info[i]
                    r = {}
                    for t in SEEDS:
                        if d["lang"] == "vi":
                            r["a1g" + t], r["zfg" + t] = a1f(M["a1" + t], x, d["g"]), zf(M["zf" + t], x, d["g"])
                            r["a1n" + t], r["zfn" + t] = a1f(M["a1" + t], x, d["all"]), zf(M["zf" + t], x, d["all"])
                    if d["lang"] == "en":
                        r["W"], r["Wg"] = a1f(M["a1"], x, d["all"]), a1f(M["a1"], x, d["g"])
                        r["x0a1"] = a1f(M["a1"], x, d["x0"])
                    r["x0zf"] = zf(M["zf"], x, d["x0"])
                    R["laps"][lap][i] = r
            R["laps"][lap].setdefault("_tai", []).append(dict(fold=f, load=os.getloadavg()[0], busy=b.busy, other=b.other))
        if f == 0:                                                     # micro: chi phi 1 lan goi (dac trung + forward) theo so ung vien, lo <= 16
            T = int(len(x) / SR / 0.02)
            for nm, fn, mm in (("a1", a1f, M["a1"]), ("zf", zf, M["zf"])):
                for n in (1, 2, 3, 4, 6, 8, 12, 16):
                    ts = np.linspace(30, T - 30, n).astype(int).tolist()
                    R["micro"][f"{nm}_{n}"] = [fn(mm, x, ts) for _ in range(max(3, laps))]
            print("micro " + " · ".join(f"{k} {np.median([w for w, _ in v]) * 1000:.0f}ms" for k, v in R["micro"].items()), flush=True)
        print(f"tv thr {thr} fold {f}: {len(fi)} tep, ung vien (g / all / x0) {[(len(info[i]['g']), len(info[i]['all']), len(info[i]['x0'])) for i in fi]}, "
              f"load {os.getloadavg()[0]:.0f}", flush=True)
        del M
    return R


if __name__ == "__main__":
    part = sys.argv[1]
    thr, laps, tag = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else ""
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    R = {"xlsr": xlsr, "tv": tv}[part](thr, laps)
    R["sec"] = time.time() - t0
    p = os.path.join(OUT, f"{part}_t{thr}{tag}.json"); json.dump(R, open(p, "w")); print("->", p, f"{R['sec']:.0f}s")
