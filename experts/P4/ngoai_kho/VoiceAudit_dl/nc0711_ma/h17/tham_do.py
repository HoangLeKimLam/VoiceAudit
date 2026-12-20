# h17 tham do (CPU, 2 luong): fuse1 tren nguon ngoai VietMed (8 kHz, MIT) + cong thuc xoa kieu bo ngoai, doi chung natvi.
# Chi ghi vao thu muc scratchpad nay. Khong dung p4_suatay_claude / VSS nghe mu.
import importlib.util, io, json, os, pickle, sys, time
import numpy as np, soundfile as sf, librosa, pyarrow.parquet as pq

K = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tk", K + "/experts/P4/trich_khung.py"); tk = importlib.util.module_from_spec(spec); spec.loader.exec_module(tk)
SR, DT = 16000, 0.02
rng = np.random.default_rng(17)


def rms20(y):
    n = len(y) // 320
    return np.sqrt((y[:n * 320].reshape(n, 320) ** 2).mean(1) + 1e-12)


def xoa(y, kieu):
    """Xoa mot doan 0,3-1,5 s. tho: cat cung giua tieng (Muller / LENS-DF). ky: cat o 2 cuc tieu nang luong (giua 2 tu, HQ-MPSD), OLA cosine 30 ms."""
    e = rms20(y); n = len(e); lo = int(0.6 / DT); hi = n - int(0.6 / DT)
    if kieu == "tho":
        ok = np.where(e > np.median(e))[0]; ok = ok[(ok > lo) & (ok < hi)]
        for _ in range(200):
            a = rng.choice(ok); b = a + rng.integers(15, 75)
            if b < hi and e[b] > np.median(e):
                return np.concatenate([y[:a * 320], y[b * 320:]]), a * DT
        return None, None
    thr = np.percentile(e, 20); cand = [i for i in range(lo, hi) if e[i] <= thr and e[i] == e[max(0, i - 5):i + 6].min()]
    pairs = [(a, b) for a in cand for b in cand if 15 <= b - a <= 100]
    if not pairs:
        return None, None
    a, b = pairs[rng.integers(len(pairs))]; L = int(0.03 * SR); s0, s1 = a * 320 + 160, b * 320 + 160
    w = 0.5 * (1 - np.cos(np.pi * np.arange(L) / L))                     # cosine 0->1
    mid = y[s0 - L // 2:s0 + L - L // 2] * (1 - w) + y[s1 - L // 2:s1 + L - L // 2] * w
    return np.concatenate([y[:s0 - L // 2], mid, y[s1 + L - L // 2:]]), s0 / SR


def diem(P, y, t):
    z, pb = tk.cham(P, y); pb = pb.astype(np.float32)
    if t is None:
        return pb
    i = int(round(t / DT)); w = int(0.5 / DT)
    return pb, pb[max(0, i - w):i + w + 1].max(0)


def main():
    t0 = time.time()
    P, D = tk.nap_he_thong(2); P.set_fold(0)                              # nguoi VietMed khong thuoc fold nao -> fold 0 la OOF
    rows = []
    vm = pq.read_table(K + "/data/real_pilot/vietmed/data/test-00000-of-00001.parquet").to_pylist()
    vm = [r for r in vm if 5.5 <= r["duration"] <= 9]
    by = {}
    for r in vm:
        by.setdefault(r["rec_condition"], []).append(r)
    pick = []
    for c, lst in sorted(by.items()):
        idx = rng.permutation(len(lst))[:6]
        pick += [lst[k] for k in idx]
    for k, r in enumerate(pick):                                         # ~42 tep that + xoa tren nua dau
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        pb = diem(P, y, None)
        row = {"bo": "vietmed", "cond": r["rec_condition"], "spk": r["speaker_name"], "max_that": pb.max(0)[:2].tolist()}
        for kieu in ("tho", "ky"):
            if k % 2 == (0 if kieu == "tho" else 1):
                ye, t = xoa(y, kieu)
                if ye is not None:
                    _, m = diem(P, ye, t); i = int(round(t / DT)); w = int(0.5 / DT)
                    row[kieu] = {"t": t, "moc": m[:2].tolist(), "cung_cho_that": pb[max(0, i - w):i + w + 1].max(0)[:2].tolist()}
        rows.append(row); print(k, row["cond"], f"{time.time() - t0:.0f}s", flush=True)
    # doi chung trong mien: natvi nguyen_ban khong VSS, mo hinh fold cua nguoi noi
    goc = pickle.load(open(K + "/.tmp_v6/cache/boundary_oof_fuse1.pkl", "rb"))
    m = json.load(open(K + "/data_labels/v6/natvi/manifest.json"))
    re = [e for e in m if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and e["id"] in goc and e["meta"]["source"] != "vss"]
    re = [re[k] for k in rng.permutation(len(re))]
    n = 0
    for e in sorted(re[:60], key=lambda e: D.person_fold(e["meta"])):
        y = tk.doc_wav(os.path.normpath(os.path.join(tk.V4, e["wav"])))
        if not 5 <= len(y) / SR <= 12 or n >= 30:
            continue
        P.set_fold(D.person_fold(e["meta"])); pb0 = goc[e["id"]].astype(np.float32)
        kieu = ("tho", "ky")[n % 2]; ye, t = xoa(y, kieu)
        if ye is None:
            continue
        _, mm = diem(P, ye, t); i = int(round(t / DT)); w = int(0.5 / DT)
        rows.append({"bo": "natvi", "cond": e["meta"]["source"], kieu: {"t": t, "moc": mm[:2].tolist(), "cung_cho_that": pb0[max(0, i - w):i + w + 1].max(0)[:2].tolist()}})
        n += 1; print("natvi", n, kieu, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(rows, open(os.path.join(OUT, "ket_qua.json"), "w"), ensure_ascii=False, indent=0)
    print("xong", time.time() - t0)


if __name__ == "__main__":
    main()
