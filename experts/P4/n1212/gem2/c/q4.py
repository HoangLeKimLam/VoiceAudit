# -*- coding: utf-8 -*-
"""GEM2-C cau hoi 4 (PHAN_TICH §4; cach do khoa truoc so o lanes/P4/moi_0612/BAO_GEM2_C.md): ti so giu vet thay / xoa qua TUNG bien doi rieng.
Tap + he thong + tau = PP7 vong 1 (n1211/gem/c/pp7.py: ds.json phan voip, snapshot goi 1.2.0, fuse1 P0 sach, tau p98 tep that sach).
  bien                (CPU) a = afftdn (khu on pho, KHONG than kinh: may khong co trong so RNNoise / DeepFilterNet offline)
                            b = 300-3400 Hz -> 8 kHz G.711 mu-law -> 16 kHz (khong co bo ma AMR-NB)
                            c = RIR rir_bank_day (md5(id) mod 2000, cat tu dinh, chuan dinh) -> dynaudnorm + acompressor ratio 8
                      -> cache/n1212_gem2_c/q4/<b>/<id>.wav ; kiem tre xcorr 40 tep dau moi bien doi
  cham --shard j --nshard m (GPU) score_file(fold nguoi noi) -> q4/cot_<j>.pkl {id|<b>: (T, 2) f16}
  bao                 (CPU) bat moc +-0,5 s >= tau PP7; ti so = bat qua bien doi / bat sach (pp7/cot_*.pkl |c)"""
from __future__ import annotations

import hashlib, json, os, pickle, subprocess, sys, tempfile, time
import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
P7 = os.path.join(KHO, "experts", "P4", "cache", "n1211_gem_c", "pp7"); DS = os.path.join(P7, "ds.json")
CD = os.path.join(KHO, "experts", "P4", "cache", "n1212_gem2_c", "q4"); BD = ("a", "b", "c"); BO_HT = ("mep", "w6_1", "w4", "g6"); HW = 25; DT = 0.02
FF = {"a": "afftdn=nr=20:nf=-40:tn=1", "c": "dynaudnorm=f=100:g=5:m=30,acompressor=threshold=-30dB:ratio=8:attack=5:release=50:makeup=4"}
CMD = sys.argv[1]; ARG = dict(zip(sys.argv[2::2], sys.argv[3::2])); sys.argv = sys.argv[:1]
md5 = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16)  # noqa: E731


def ff(x, af=None, mulaw=False):
    import soundfile as sf
    with tempfile.TemporaryDirectory() as d:
        i, o, m = os.path.join(d, "i.wav"), os.path.join(d, "o.wav"), os.path.join(d, "m.wav"); sf.write(i, x, 16000, subtype="FLOAT")
        q = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", i]
        if mulaw:
            subprocess.run(q + ["-af", "highpass=f=300,lowpass=f=3400", "-ar", "8000", "-c:a", "pcm_mulaw", m], check=True)
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", m, "-ar", "16000", "-c:a", "pcm_f32le", o], check=True)
        else:
            subprocess.run(q + ["-af", af, "-c:a", "pcm_f32le", o], check=True)
        y, sr = sf.read(o, dtype="float32"); assert sr == 16000
    return y


def bien():
    import soundfile as sf
    from scipy.signal import fftconvolve
    R = [r for r in json.load(open(DS)) if r["voip"]]; H = np.load(os.path.join(KHO, "experts/P4/cache/rir_bank_day.npz"), allow_pickle=True)["h"]
    for b in BD:
        os.makedirs(os.path.join(CD, b), exist_ok=True); lag = []; t0 = time.time()
        for k, r in enumerate(R):
            x, sr = sf.read(r["wav"], dtype="float32"); assert sr == 16000; x = x.mean(1) if x.ndim > 1 else x
            if b == "a":
                y = ff(x, FF["a"])
            elif b == "b":
                y = ff(x, mulaw=True)
            else:
                h = np.asarray(H[md5(r["id"]) % len(H)], np.float32); k0 = int(np.argmax(np.abs(h)))
                w = fftconvolve(x, h[k0:])[:len(x)].astype(np.float32); w = w / (np.abs(w).max() + 1e-9) * max(np.abs(x).max(), 1e-3)
                y = ff(w, FF["c"])
            y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)].astype(np.float32)
            if k < 40:
                a = max(len(x) // 2 - 32000, 0); s = x[a:a + 64000]; lag.append(max(range(-1000, 1001, 2), key=lambda d: float(np.dot(s, np.roll(y, -d)[a:a + 64000]))))
            p = os.path.join(CD, b, r["id"] + ".wav"); sf.write(p + ".tmp.wav", np.clip(y, -1, 1), 16000, subtype="PCM_16"); os.replace(p + ".tmp.wav", p)
        print(f"bien {b}: {len(R)} tep, {time.time() - t0:.0f}s; tre (mau, 40 tep dau) trung vi {np.median(lag)}, min {min(lag)}, max {max(lag)}", flush=True)


def keys(j, m):
    R = [r for k, r in enumerate(json.load(open(DS))) if r["voip"]]; R = [r for k, r in enumerate(R) if k % m == j and r["nhom"] != "that"]   # 12/12 11:10: bo tep that (gio GPU)
    return sorted([(r, b) for r in R for b in BD], key=lambda q: (q[0]["fold"], q[0]["id"], q[1]))


def cham():
    import importlib.util
    sp = importlib.util.spec_from_file_location("gem_goi_score", os.path.join(KHO, "experts", "P4", "n1211", "gem", "c", "goi", "score.py"))
    SC = importlib.util.module_from_spec(sp); sys.modules["gem_goi_score"] = SC; sp.loader.exec_module(SC)
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    j, m = int(ARG["--shard"]), int(ARG["--nshard"]); F1 = C.fuse1()
    p = os.path.join(CD, f"cot_{j}.pkl"); out = pickle.load(open(p, "rb")) if os.path.exists(p) else {}; t0 = time.time(); am = 0.0
    for n, (r, b) in enumerate(keys(j, m)):
        k = f"{r['id']}|{b}"
        if k in out:
            continue
        x = SC.S.doc_wav(os.path.join(CD, b, r["id"] + ".wav")); am += len(x) / 16000
        o = SC.score_file(x, {"fuse1": F1[r["id"]], "lang": r["lang"]}, fold=r["fold"], dev="cuda", bo=BO_HT)
        out[k] = np.stack([o["ghep"], o["xoa"]], 1).astype(np.float16)
        if n % 20 == 0:
            pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"  {n}: {len(out)} xong, {am:.0f} s am, {time.time() - t0:.0f}s", flush=True)
    pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"cham shard {j}: {len(out)} -> {p}, {time.time() - t0:.0f}s")


def bat(c, js, tau):
    c = np.asarray(c, np.float32); return [bool(c[max(int(t / DT) - HW, 0):int(t / DT) + HW + 1].max() >= tau) for t in js]


def bao():
    R = json.load(open(DS)); O = {}
    for q in range(2):
        O.update(pickle.load(open(os.path.join(P7, f"cot_{q}.pkl"), "rb")))
    for q in range(int(ARG.get("--nshard", "2"))):                           # 12/12 12:35: khoa "id|c" cua bien doi c TRUNG khoa ban sach PP7 -> them tien to "q"
        O.update({k.rsplit("|", 1)[0] + "|q" + k.rsplit("|", 1)[1]: v for k, v in pickle.load(open(os.path.join(CD, f"cot_{q}.pkl"), "rb")).items()})
    TAU = {}
    for lg in ("vi", "en"):
        that = [r for r in R if r["lang"] == lg and r["nhom"] == "that" and f"{r['id']}|c" in O]
        for c in (0, 1):
            TAU[lg, c] = float(np.quantile([float(O[f"{r['id']}|c"][:, c].max()) for r in that], 0.98, method="higher"))
    L = ["| biến đổi | lg | loại | mốc | τ | bắt sạch | bắt qua T | tỉ số |", "|---|---|---|---|---|---|---|---|"]; G = {}
    for b in ("v",) + tuple("q" + x for x in BD):
        for lg in ("vi", "en"):
            for nh, c, jk in (("thay", 0, "g"), ("xoa", 1, "x")):
                rr = [r for r in R if r["lang"] == lg and r["nhom"] == nh and r["voip"] and f"{r['id']}|{b}" in O]
                bc = [z for r in rr for z in bat(O[f"{r['id']}|c"][:, c], r[jk], TAU[lg, c])]; bt = [z for r in rr for z in bat(O[f"{r['id']}|{b}"][:, c], r[jk], TAU[lg, c])]
                G.setdefault((b, nh), [0, 0]); G[b, nh][0] += sum(bc); G[b, nh][1] += sum(bt)
                L.append(f"| {b} | {lg} | {nh} | {len(bc)} | {TAU[lg, c]:.3f} | {sum(bc)} | {sum(bt)} | {sum(bt) / max(sum(bc), 1):.3f} |")
        for nh in ("thay", "xoa"):
            a, t = G[b, nh]; L.append(f"| {b} | vi + en | {nh} | | | {a} | {t} | **{t / max(a, 1):.3f}** |")
    L += ["", "(v = VoIP mô phỏng PP7 vòng 1, đối chiếu; qa / qb / qc = biến đổi a / b / c; tệp thật không chấm qua a / b / c)", "", "| biến đổi | lg | tệp thật | báo sạch (ghép / xoá) | báo qua T (ghép / xoá) |", "|---|---|---|---|---|"]
    for b in ("v",):
        for lg in ("vi", "en"):
            rr = [r for r in R if r["lang"] == lg and r["nhom"] == "that" and r["voip"] and f"{r['id']}|{b}" in O]
            f = lambda v, c: sum(float(O[f"{r['id']}|{v}"][:, c].max()) >= TAU[lg, c] for r in rr)  # noqa: E731
            L.append(f"| {b} | {lg} | {len(rr)} | {f('c', 0)} / {f('c', 1)} | {f(b, 0)} / {f(b, 1)} |")
    s = "\n".join(L); print(s); open(os.path.join(CD, "bao.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    {"bien": bien, "cham": cham, "bao": bao}[CMD]()
