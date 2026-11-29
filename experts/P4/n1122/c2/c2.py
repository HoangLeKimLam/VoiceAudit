# -*- coding: utf-8 -*-
"""C2 (lanes/P4/moi_1116/BAO_C2.md): LoRA doan 6 s cot xoa hoc co TANG CUONG KENH. Boc ssl_ft8 (khong sua ma goc).
  tang [--lim N] [--nproc 4]   (CPU) 1 bien the tang cuong / hang cua FT8_BANG (ft_ben.tang1) -> cache/n1122_c2/aug_b2.npy (N, L) int16 + ma.json
  hoc --fold f --tag _w6b2k    (GPU) = ssl_ft8.hoc, hang HOC dung ban tang cuong voi xac suat C2_P (mac dinh 0,5); hang cham OOF luon sach
Moi truong nhu W6: FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2 FT8_BANG=.../tam_b2.pkl"""
import json, os, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ft_ben"))
import ssl_ft8 as M  # noqa: E402
CD = os.environ.get("C2_CD") or os.path.join(KHO, "experts", "P4", "cache", "n1122_c2"); AUG = os.path.join(CD, "aug_b2.npy")
PAUG = float(os.environ.get("C2_P", "0.5"))


def s0_cua(T, dai):
    """s0 DUNG nhu ssl_ft8.truc_tuyen (rng 0, tam u ~ U(DOAN/2 +- TAM)); dai = {id: so mau}."""
    u = np.random.default_rng(0).uniform(M.DOAN / 2 - M.TAM, M.DOAN / 2 + M.TAM, len(T["id"])); s0 = np.zeros(len(T["id"]), np.int64)
    for k in range(len(s0)):
        s0[k] = int(np.clip(int(T["tc"][k] * 16000) - u[k] * 16000, 0, max(dai[T["id"][k]] - M.L, 0)))
    return s0


def tang(a):
    import soundfile as sf
    from multiprocessing import Pool
    import ft_ben as FB
    FB.L = M.L                                                              # _tang_tep cat dung doan 6 s (fork: tien trinh con thua huong)
    os.makedirs(CD, exist_ok=True); T = M.nap_tam(); N = len(T["id"]); ids = list(dict.fromkeys(T["id"].tolist()))
    dai = {i: sf.info(T["wav"][i]).frames for i in ids}; s0 = s0_cua(T, dai)
    by = {}
    for k in range(a.lim or N):
        by.setdefault(T["id"][k], []).append(k)
    out = np.lib.format.open_memmap(AUG + ".tmp", "w+", np.int16, (N, M.L)); ma = {}; t0 = time.time(); d = 0
    with Pool(a.nproc) as p:
        for res in p.imap_unordered(FB._tang_tep, [(T["wav"][i], ks, [int(s0[k]) for k in ks], 2211) for i, ks in by.items()], chunksize=4):
            for k, y, x, m in res:
                out[k] = y; ma[k] = m
            d += 1
            if d % 500 == 0:
                print(f"  {d}/{len(by)} tep, {len(ma)} hang, {time.time() - t0:.0f}s", flush=True)
    out.flush(); del out; os.replace(AUG + ".tmp", AUG)
    json.dump({"s0": s0.tolist(), "ma": {str(k): v for k, v in ma.items()}}, open(os.path.join(CD, "ma_b2.json"), "w"))
    from collections import Counter
    c = Counter(t for m in ma.values() for t in ("vang", "on", "webrtc", "hpf", "mat", "opus", "amrwb", "aac", "mp3", "LOI") if t in m)
    print(f"tang: {len(ma)} hang, {time.time() - t0:.0f}s, {dict(c)}", flush=True)


def truc_tuyen_k(T, lim, dev):
    """Ban sao ssl_ft8.truc_tuyen + ban tang cuong cho hang HOC (fold != FOLD) voi xac suat PAUG."""
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    N = lim or len(T["id"]); u = np.random.default_rng(0).uniform(M.DOAN / 2 - M.TAM, M.DOAN / 2 + M.TAM, len(T["id"])); t0 = time.time()
    X = {i: doc_wav(T["wav"][i]).astype(np.float16) for i in dict.fromkeys(T["id"][:N].tolist())}
    s0s, ps = np.zeros(N, np.int64), np.zeros(N, np.int64)
    for k in range(N):
        c = int(T["tc"][k] * 16000); s0s[k] = int(np.clip(c - u[k] * 16000, 0, max(len(X[T["id"][k]]) - M.L, 0))); ps[k] = min(int((c - s0s[k]) / 320), M.FR - 1)
    A = np.load(AUG, mmap_mode="r"); assert A.shape == (len(T["id"]), M.L), A.shape
    s0j = np.array(json.load(open(os.path.join(CD, "ma_b2.json")))["s0"][:N]); lech = int((s0j != s0s).sum())
    assert lech == 0, f"s0 lech {lech} hang giua tang va hoc"
    print(f"truc tuyen K: {N} hang, {len(X)} tep, {time.time() - t0:.0f}s; p tang cuong {PAUG}, fold cham {FOLD}; s0 khop", flush=True)
    fx, m = M.SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:M.K]; m.eval()
    rng = np.random.default_rng(770000 + FOLD); fold = T["fold"]; dem = [0, 0]

    def lay(b):
        segs = []
        for k in b:
            if fold[k] != FOLD and rng.random() < PAUG:
                segs.append(np.asarray(A[k], np.float32) / 32767.0); dem[0] += 1
            else:
                segs.append(M.doan(X[T["id"][k]].astype(np.float32), s0s[k])); dem[1] += 1
        inp = fx(segs, sampling_rate=16000, return_tensors="pt")
        assert inp["input_features"].shape[1] == M.FR, inp["input_features"].shape
        inp = {kk: (v.to(dev).half() if v.dtype == torch.float32 else v.to(dev)) for kk, v in inp.items()}
        with torch.no_grad():
            return m(**inp, output_hidden_states=True).hidden_states[M.K].float()
    lay.dem = dem
    return N, ps, lay


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["tang", "hoc"]); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--tag", default="_w6b2k"); ap.add_argument("--ep", type=int, default=2); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bo", default="")
    a = ap.parse_args()
    if a.cmd == "tang":
        tang(a)
    else:
        assert M.ONLINE and M.DOAN == 6 and a.tag not in ("", "_w6b2", "_w6"), "phai chay cau hinh W6 voi tag rieng"
        FOLD = a.fold; M.truc_tuyen = truc_tuyen_k; M.hoc(a)
