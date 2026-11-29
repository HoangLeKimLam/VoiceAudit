# -*- coding: utf-8 -*-
"""k01_whisper (S7): dac trung whisper-small TANG 4, cua so +-0,6 s (W06, nhu probe h03b / h05x) tai moi UNG VIEN dinh cua verify.
Vector = |mean Z[k-5:k] - mean Z[k+1:k+6]| (768 chieu, = diffv cua h05x), Z = trang thai an tang 4 cua cua so 1,2 s quanh khung k.
Dac trung KHONG phu thuoc kenh (ghep / xoa): cache khoa theo (id, khung t) -> dung chung cho k05_xoa_vi.
  ext   --base ft4v [ft4vs1] --bo nat p4_dieukien ... [--lang vi] [--lim N] [--out DIR]
        ung vien = dinh C.peaks cua p6 (fuse1 voi cot 0/1 thay bang fu_<base>, nhu cham_bo_moi --p6-tron), k = 8 / 16 s / kenh;
        hop ung vien cua moi base; chi tinh khung chua co trong cache -> <out>/wh_<bo>.pkl = {id: {"t": int32 (n,), "W": float16 (n, 768)}}
        (bo "nat" = natvi / naten goc co wav nhu cham_bo_moi.dac_trung_nat). GPU: H05_DEV / --dev cuda.
  them  --bo B --ts tep.pkl   (cho k05) tinh them khung tuy y: tep.pkl = {id: [t, ...]} (khung 20 ms) -> gop vao wh_<B>.pkl
  rtf   [--sec 3 10 60]      CPU 1 luong: cpu-s / s am thanh voi 8 / 16 ung vien moi 16 s (chi ghep / hai kenh)
  selftest                   encoder cat 4 tang + bo layer_norm cuoi == hidden_states[4] cua encoder du; chi so cua so dung
Doc nhanh: python -c "import pickle; W = pickle.load(open('experts/P4/cache/n1011_k01_whisper/wh_nat.pkl', 'rb'))"."""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import resource
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402

HUB = "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub"
OUT = os.path.join(C.P4, "cache", "n1011_k01_whisper")
SR, HOP, WIN, LAYER = 16000, 320, 0.6, 4
L = int(2 * WIN * SR)


class Enc:
    """whisper-small encoder cat con LAYER tang, bo layer_norm cuoi (=> last_hidden_state == hidden_states[LAYER] cua ban du);
    khong dem 30 s: cat bang nhung vi tri theo do dai cua so (nhu audio_ctx cua whisper.cpp; giong h05x)."""

    def __init__(self, dev: str = "cpu", layers: int | None = LAYER):
        import torch
        from transformers import WhisperFeatureExtractor, WhisperModel
        self.torch, self.dev = torch, torch.device(dev)
        snap = glob.glob(f"{HUB}/models--openai--whisper-small/snapshots/*")[0]
        self.m = WhisperModel.from_pretrained(snap).encoder.eval()
        if layers:
            self.m.layers = self.m.layers[:layers]
            self.m.layer_norm = torch.nn.Identity()
        self.m.to(self.dev)
        self.fe = WhisperFeatureExtractor.from_pretrained(snap)
        self.pe = self.m.embed_positions.weight.data.clone()

    def run(self, xs: list) -> np.ndarray:
        """xs: cac mang cung do dai -> (B, T_enc, 768)."""
        t = self.torch
        F = self.fe(xs, sampling_rate=SR, return_tensors="pt", padding="longest").input_features
        F = F[..., : F.shape[-1] // 2 * 2]
        n = F.shape[-1] // 2
        self.m.config.max_source_positions = n
        self.m.embed_positions = t.nn.Embedding.from_pretrained(self.pe[:n]).to(self.dev)
        with t.no_grad():
            return self.m(F.to(self.dev)).last_hidden_state.float().cpu().numpy()


def diffv(Z: np.ndarray, k: int) -> np.ndarray:
    k = int(np.clip(k, 6, len(Z) - 7))
    return np.abs(Z[k - 5:k].mean(0) - Z[k + 1:k + 6].mean(0))


def cua_so(n: int, ts) -> tuple[int, list, list]:
    """do dai cua so W va (diem bat dau, chi so khung trong cua so) cho moi khung t (ham thuan, nhu h05x)."""
    T = n // HOP
    W = min(L, T * HOP)
    st = [int(np.clip(int(t) * HOP - W // 2, 0, T * HOP - W)) for t in ts]
    return W, st, [(int(t) * HOP - s) // HOP for t, s in zip(ts, st)]


def vecs(E: Enc, x: np.ndarray, ts, bs: int = 128) -> np.ndarray:
    W, st, kk = cua_so(len(x), ts)
    out = []
    for a in range(0, len(ts), bs):
        Z = E.run([x[s:s + W] for s in st[a:a + bs]])
        out += [diffv(z, k) for z, k in zip(Z, kk[a:a + bs])]
    return np.array(out, np.float16).reshape(-1, 768)


def doc_wav(p: str) -> np.ndarray:
    x, sr = sf.read(p, dtype="float32")
    assert sr == SR, (p, sr)
    return x.mean(1) if x.ndim > 1 else x


def ung_vien(base: str, bo: str, lang: str | None) -> dict:
    """{id: (wav, lang, tap khung ung vien)} dung nhu cham_bo_moi.file_feats tren p6 --p6-tron <base>."""
    import json
    from experts.P4 import cham_bo_moi as CB
    if bo == "nat":
        CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{base}.pkl"), "rb"))
        p6 = CB.p6_thay(C.fuse1(), "nat")
        its = {i: (it["wav"], it["meta"]["lang"]) for i, it in C.items_nat().items()
               if it["set"] in C.NAT and it["cfg"] == "goc" and it["wav"] and i in p6 and os.path.exists(os.path.join(C.D.FR, i + ".npy"))}
    else:
        pb = os.path.join(C.OOF_DIR, f"fu_{base}_{bo}.pkl")
        if os.path.exists(pb):
            CB.P6_OV[bo] = pickle.load(open(pb, "rb"))
        p6 = CB.p6_thay(pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb")), bo)
        recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
        its = {r["id"]: (os.path.normpath(os.path.join(C.D.V4, r["wav"])), r["meta"].get("lang")) for r in recs
               if r["id"] in p6 and os.path.exists(os.path.join(C.D.FR, r["id"] + ".npy")) and not r["meta"].get("lockbox")}
    out = {}
    for i, (w, lg) in its.items():
        if lang and lg != lang:
            continue
        T = min(np.load(os.path.join(C.D.FR, i + ".npy"), mmap_mode="r").shape[0], len(p6[i]))
        k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8
        out[i] = (w, lg, {int(t) for c in (0, 1) for t in C.peaks(np.asarray(p6[i][:T, c], np.float32), k=k)})
    return out


def gop(cache: dict, i: str, ts: np.ndarray, W: np.ndarray) -> None:
    o = cache.get(i)
    if o is None:
        cache[i] = {"t": ts.astype(np.int32), "W": W}
    else:
        cache[i] = {"t": np.concatenate([o["t"], ts]).astype(np.int32), "W": np.vstack([o["W"], W])}


def tinh(E: Enc, cache: dict, can: dict) -> int:
    """can = {id: (wav, tap khung)}: tinh khung con thieu, gop vao cache; tra so vector moi."""
    n, t0 = 0, time.time()
    for j, (i, (w, ts)) in enumerate(can.items()):
        co = set(cache[i]["t"].tolist()) if i in cache else set()
        moi = np.array(sorted(set(ts) - co), np.int32)
        if len(moi):
            gop(cache, i, moi, vecs(E, doc_wav(w), moi)); n += len(moi)
        if j % 500 == 0:
            print(f"  {j}/{len(can)} tep, {n} vector moi, {time.time() - t0:.0f}s", flush=True)
    return n


def luu(cache: dict, p: str) -> None:
    pickle.dump(cache, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


def ext(a) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(a.out, exist_ok=True)
    E = Enc(a.dev)
    for bo in a.bo:
        can = {}
        for b in a.base:
            for i, (w, lg, ts) in ung_vien(b, bo, a.lang or None).items():
                can.setdefault(i, (w, set()))[1].update(ts)
        if a.lim:
            can = dict(list(can.items())[:a.lim])
        p = os.path.join(a.out, f"wh_{bo}.pkl")
        cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
        t0 = time.time()
        n = tinh(E, cache, can)
        luu(cache, p)
        print(f"{bo}: {len(can)} tep, {sum(len(v[1]) for v in can.values())} khung ung vien, {n} vector moi, "
              f"{time.time() - t0:.0f}s -> {p}", flush=True)


def them(a) -> None:
    """k05: khung tuy y (vd ung vien nominate_z) cho bo a.bo[0]; wav lay nhu ung_vien (base dau tien chi de biet tep / wav)."""
    import torch
    torch.set_num_threads(1)
    bo = a.bo[0]
    ts = pickle.load(open(a.ts, "rb"))
    wavs = {i: w for i, (w, lg, _) in ung_vien(a.base[0], bo, None).items()}
    p = os.path.join(a.out, f"wh_{bo}.pkl")
    cache = pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    n = tinh(Enc(a.dev), cache, {i: (wavs[i], set(map(int, v))) for i, v in ts.items() if i in wavs})
    luu(cache, p)
    print(f"them {bo}: {n} vector moi -> {p}")


def rtf(a) -> None:
    """cpu-s / s am thanh, 1 luong, tren tep that vi noi lien; ung vien rai deu (k = 8 / 16 s / kenh)."""
    import json
    import torch
    torch.set_num_threads(1)
    man = json.load(open(os.path.join(C.BASE, "data_labels", "v6", "natvi", "manifest.json"), encoding="utf-8"))
    buf, n = [], 0
    for e in man:
        if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and e["meta"].get("source") != "vss":
            x = doc_wav(os.path.normpath(os.path.join(C.D.V4, e["wav"]))); buf.append(x); n += len(x)
            if n > max(a.sec) * SR:
                break
    x0 = np.concatenate(buf)
    E = Enc("cpu")
    cpu = lambda: sum(resource.getrusage(resource.RUSAGE_SELF)[:2])  # noqa: E731
    vecs(E, x0[:3 * SR], [10, 50, 100])                                  # khoi dong
    for s in a.sec:
        x = x0[: s * SR]; T = len(x) // HOP
        for kenh in (1, 2):
            k = kenh * 8 * int(np.ceil(s / 16))
            ts = np.linspace(10, T - 10, k).astype(int)
            c0, w0 = cpu(), time.time(); vecs(E, x, ts); c, w = cpu() - c0, time.time() - w0
            print(f"RTF {s}s {kenh} kenh ({k} ung vien): cpu-s/s {c / s:.4f}  wall {w / s:.4f}  load {os.getloadavg()[0]:.0f}", flush=True)


def selftest() -> None:
    import torch
    torch.set_num_threads(1)
    W, st, kk = cua_so(10 * SR, [0, 250, 499])
    assert W == L and st[0] == 0 and kk[0] == 0 and kk[1] == 30 and st[2] + W == 10 * SR // HOP * HOP
    rng = np.random.default_rng(0)
    x = (rng.normal(size=L) * 0.05).astype(np.float32)
    cut, full = Enc("cpu"), Enc("cpu", layers=None)
    F = cut.fe([x], sampling_rate=SR, return_tensors="pt", padding="longest").input_features
    F = F[..., : F.shape[-1] // 2 * 2]; n = F.shape[-1] // 2
    full.m.config.max_source_positions = n
    full.m.embed_positions = torch.nn.Embedding.from_pretrained(full.pe[:n])
    with torch.no_grad():
        ref = full.m(F, output_hidden_states=True).hidden_states[LAYER].numpy()
    got = cut.run([x])
    assert got.shape == (1, 60, 768) and np.abs(got - ref).max() < 1e-4, np.abs(got - ref).max()
    v = vecs(cut, np.concatenate([x, x]), [30, 45])
    assert v.shape == (2, 768) and np.isfinite(v.astype(np.float32)).all()
    print("wh selftest dat (L4 cat == hidden_states[4], max lech", f"{np.abs(got - ref).max():.2e})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); sys.exit()
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ext", "them", "rtf"])
    ap.add_argument("--base", nargs="*", default=["ft4v"])
    ap.add_argument("--bo", nargs="*", default=["nat"])
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dev", default=os.environ.get("H05_DEV", "cpu"))
    ap.add_argument("--ts", default="")
    ap.add_argument("--sec", nargs="*", type=int, default=[3, 10, 60])
    a = ap.parse_args()
    {"ext": ext, "them": them, "rtf": rtf}[a.step](a)
