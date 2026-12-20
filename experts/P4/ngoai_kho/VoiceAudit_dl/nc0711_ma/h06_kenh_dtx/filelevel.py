"""(D) cap tep cho gai HF: diem tep that = max toan tep; nguong = phan vi 95 % tep that cung kenh; % moi xoa vuot nguong (+-40 ms).
(E) kiem DTX co chay: ty le khung SID/NO_DATA toan tep + tin hieu 2 s lang."""
import sys, os, numpy as np, soundfile as sf
sys.argv = [sys.argv[0], "35"]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.py")).read().split("rows = []")[0])
def series(z):
    e, hf, fl = feats(z); T = len(hf); i = np.arange(T)
    s = hf - 0.5 * (hf[np.clip(i - 4, 0, T - 1)] + hf[np.clip(i + 4, 0, T - 1)]); s[:60] = s[-60:] = -99
    return s
res = {}; occ = []
for s in pick:
    e0 = src_meta[s]; y, _ = sf.read(wav(e0["wav"]), dtype="float32")
    zs = {"goc": y, "ns1": CH.webrtc(y, 1, False)}
    for c in ("app_volte_ghi_cuoc_goi", "app_zalo_tin_nhan", "app_goi_ghi_lai"):
        zs[c] = sf.read(by_src[s][c], dtype="float32")[0]
    if len(occ) < 20: occ.append(1 - amr_dtx(y)[1].mean())
    xo = [x["joint"] for x in e0["meta"]["edits"] if x.get("sub") == "cat_bo"]
    for v, z in zs.items():
        sr_ = series(z)
        if xo: res.setdefault(v, [[], []])[1] += [sr_[max(0, int(t * 100) - 5):int(t * 100) + 4].max() for t in xo]
        elif e0["kind"].startswith("nguyen_ban"): res.setdefault(v, [[], []])[0].append(sr_.max())
print("| kenh | n tep that / moi xoa | nguong P95 max tep that | % moi xoa vuot |\n|---|---|---|---|")
for v, (r0, r1) in res.items():
    th = np.percentile(r0, 95); print(f"| {v} | {len(r0)} / {len(r1)} | {th:.1f} dB | {np.mean(np.array(r1) >= th):.0%} |")
print("ty le khung SID/NO_DATA moi tep (20 tep dau):", np.round(occ, 3).tolist())
z, a = amr_dtx(np.r_[np.random.default_rng(0).normal(0, 0.003, 32000), np.zeros(32000)].astype(np.float32))
print("tin hieu thu 2 s on trang -40 dBFS + 2 s 0: ty le SID/NO_DATA =", round(1 - a.mean(), 2))
