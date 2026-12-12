# -*- coding: utf-8 -*-
"""11/12 luong Z (huong A4 ban phan tich ngoai): MANG CHUOI AM TIET tren ranh gioi CTC du doan «co doan bi xoa giua u_i va u_i+1».
Cong dat truoc: lanes/P4/moi_0612/BAO_Z.md. Chi vi, tap hoc natvi goc khong VSS (= 3 180 tep cua records nen), 5 fold nguoi noi, OOF.
  trich  (CPU) ranh gioi khe(kmin=1) + dac trung z / cau truc / nang luong / F0 / CTC  -> cache/n1211_z/feat.pkl
  hoc    (GPU/CPU) BiGRU 64 tren chuoi ranh gioi ca tep, 5 fold                      -> cache/n1211_z/oof.pkl
  do     (CPU) cong Z0a / Z0b tren records MULCQG + LEN vi R1 f5, TB 3 nen          -> stdout (md)"""
import argparse, os, pickle, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
for d in ("experts/P4/n1204/khe_asr", "experts/P4/n1210/chac"):
    sys.path.insert(0, os.path.join(KHO, d))
CD = os.path.join(KHO, "experts/P4/cache/n1211_z"); NEN = os.path.join(KHO, "experts/P4/cache/n1210_chac/rec_vi_f5_R1_{s}.pkl")
S3 = ("vft4v", "vft4vs1", "vft4vs2"); DT, TOL, HOP = 0.02, 5, 320


def _cs(F):
    return np.vstack([np.zeros((1, F.shape[1])), np.cumsum(F, 0)])


def _tb(cs, s, e):                  # TB hang [s, e)
    s, e = max(s, 0), min(e, len(cs) - 1)
    return (cs[e] - cs[s]) / (e - s) if e > s else np.full(cs.shape[1], np.nan)


def _slope(v):
    v = v[~np.isnan(v)]
    return float(np.polyfit(np.arange(len(v)), v, 1)[0]) if len(v) >= 2 else np.nan


def dac_trung(am, P, blank, ws, z, x):
    import khe as K
    import parselmouth
    gaps = K.khe(am, blank, ws, 1)
    if not gaps:
        return None, None
    T = len(am); ch = np.flatnonzero((am != blank) & (am != ws))
    st = np.r_[ch[0], [b + 1 for _, b in gaps]]; en = np.r_[[a - 1 for a, _ in gaps], ch[-1]]; ul = en - st + 1
    gl = np.array([b - a + 1 for a, b in gaps]); rate = len(st) / max((ch[-1] - ch[0] + 1) * DT, 0.5)
    e = np.log(np.array([np.mean(x[t * HOP:(t + 1) * HOP] ** 2) if t * HOP < len(x) else 0.0 for t in range(T)]) + 1e-10)
    pt = parselmouth.Sound(x.astype(np.float64), 16000).to_pitch(time_step=DT); f = pt.selected_array["frequency"]
    f0 = np.full(T, np.nan); idx = np.clip((pt.xs() / DT).astype(int), 0, T - 1); f0[idx[f > 0]] = f[f > 0]
    v = f0[~np.isnan(f0)]; s0 = 12 * np.log2(f0 / np.median(v)) if len(v) else f0; ssd = np.nanstd(s0) if len(v) > 2 else 1.0; s0 = s0 / (ssd + 1e-6)
    zc = _cs(z - z.mean(0)); ec = _cs(e[:, None]); um = np.array([_tb(ec, a, b + 1)[0] for a, b in zip(st, en)])
    em, esd = np.median(um), e.std() + 1e-6; mg, mu = np.median(gl), np.median(ul); Pc = _cs(P.astype(np.float64))
    R = []
    for j, (a, b) in enumerate(gaps):
        L0, L1, R0, R1 = st[j], en[j] + 1, st[j + 1], en[j + 1] + 1
        zl, zr, zg = _tb(zc, L0, L1), _tb(zc, R0, R1), _tb(zc, a, b + 1)
        sl, sr = s0[L0:L1], s0[R0:R1]; vl, vr = sl[~np.isnan(sl)], sr[~np.isnan(sr)]
        fl, fr = (vl[-1] if len(vl) else np.nan), (vr[0] if len(vr) else np.nan)
        pg = _tb(Pc, a, b + 1)
        R.append(np.r_[zl, zr, np.abs(zl - zr), zg, [zl @ zr / (np.linalg.norm(zl) * np.linalg.norm(zr) + 1e-9),
                 np.log(gl[j] / mg), np.log(ul[j] / mu), np.log(ul[j + 1] / mu), np.log(rate),
                 (_tb(ec, a, b + 1)[0] - em) / esd, (e[max(L1 - 5, L0):L1].mean() - e[R0:min(R0 + 5, R1)].mean()) / esd,
                 (e[max(L1 - 5, L0):L1].mean() - um[j]) / esd, (e[R0:min(R0 + 5, R1)].mean() - um[j + 1]) / esd,
                 fl, fr, fr - fl, len(vl) / len(sl), len(vr) / len(sr), _slope(sl[-5:]), _slope(sr[:5]),
                 pg[0], pg[1], P[a:b + 1, 1].astype(float).max()]])
    return np.array(gaps), np.nan_to_num(np.array(R, np.float32))


def trich(a):
    from experts.P4 import common as C
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    it = C.items_nat(); ctc = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1204_khe/ctc_vi.pkl"), "rb"))
    ids = [r["id"] for r in pickle.load(open(NEN.format(s=S3[0]), "rb"))][:a.lim or None]; out = {}; t0 = time.time(); nj = hit = 0
    for n, i in enumerate(ids):
        c = ctc[i]; ab, X = dac_trung(c["am"].astype(int), c["P"], c["blank"], c["ws"], C.frames(i), doc_wav(it[i]["wav"]))
        xj = [t / DT for t in C.joints2(it[i]["meta"])[1]]; nj += len(xj)
        if ab is None:
            continue
        y = np.array([any(a0 - TOL <= f <= b0 + 1 + TOL for f in xj) for a0, b0 in ab], np.int8)
        hit += sum(any(a0 - TOL <= f <= b0 + 1 + TOL for a0, b0 in ab) for f in xj)
        out[i] = {"ab": ab, "X": X, "y": y, "fold": it[i]["fold"], "real": bool(it[i]["real"])}
        if n % 500 == 0:
            print(f"  {n}/{len(ids)} {time.time() - t0:.0f} s", flush=True)
    os.makedirs(CD, exist_ok=True); pickle.dump(out, open(os.path.join(CD, "feat_lim.pkl" if a.lim else "feat.pkl"), "wb"))
    nb = sum(len(v["y"]) for v in out.values()); npos = sum(int(v["y"].sum()) for v in out.values())
    print(f"trich: {len(out)} tep, {nb} ranh gioi, duong {npos}, moi xoa {nj}, phu ±0,1 s {hit} ({hit / max(nj, 1):.1%}), D={X.shape[1]}, {time.time() - t0:.0f} s")


def hoc(a):
    import torch
    torch.manual_seed(0); rng = np.random.default_rng(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
    F = pickle.load(open(os.path.join(CD, a.feat), "rb")); ids = sorted(F); fo = np.array([F[i]["fold"] for i in ids]); oof = {}

    class Net(torch.nn.Module):
        def __init__(s, d):
            super().__init__(); s.g = torch.nn.GRU(d, 64, batch_first=True, bidirectional=True); s.o = torch.nn.Linear(128, 1)

        def forward(s, x):
            return s.o(s.g(x)[0])[..., 0]

    def lo(sub, mu, sd):
        L = max(len(F[i]["y"]) for i in sub); X = np.zeros((len(sub), L, len(mu)), np.float32); Y = np.zeros((len(sub), L), np.float32); M = np.zeros_like(Y)
        for k, i in enumerate(sub):
            n = len(F[i]["y"]); X[k, :n] = (F[i]["X"] - mu) / sd; Y[k, :n] = F[i]["y"]; M[k, :n] = 1
        return [torch.from_numpy(v).to(dev) for v in (X, Y, M)]

    for k in range(5):
        tr = [i for i, f in zip(ids, fo) if f != k]; te = [i for i, f in zip(ids, fo) if f == k]; t0 = time.time()
        A = np.concatenate([F[i]["X"] for i in tr]); mu, sd = A.mean(0), A.std(0) + 1e-6
        net = Net(len(mu)).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        if k == 0:
            print("tham so", sum(p.numel() for p in net.parameters()), flush=True)
        tr = sorted(tr, key=lambda i: len(F[i]["y"]))                         # lo theo do dai cho it dem
        B = [tr[s:s + 32] for s in range(0, len(tr), 32)]
        for ep in range(a.ep):
            net.train(); tot = 0.0
            for b in rng.permutation(len(B)):
                X, Y, M = lo(B[b], mu, sd); opt.zero_grad()
                l = (torch.nn.functional.binary_cross_entropy_with_logits(net(X), Y, pos_weight=torch.tensor(5.0, device=dev), reduction="none") * M).sum() / M.sum()
                l.backward(); opt.step(); tot += float(l)
        net.eval()
        with torch.no_grad():
            for s in range(0, len(te), 64):
                sub = te[s:s + 64]; X, _, _ = lo(sub, mu, sd); P = net(X).cpu().numpy()
                for q, i in enumerate(sub):
                    oof[i] = P[q, :len(F[i]["y"])].astype(np.float32)
        print(f"fold {k}: {len(tr)} tep hoc, loss cuoi {tot / len(B):.4f}, {time.time() - t0:.0f} s", flush=True)
    pickle.dump(oof, open(os.path.join(CD, a.oof), "wb")); print("xong oof", len(oof))


def them(rs, F, S, th, it):
    """records moi: them dong xoa [c-0,25; c+0,25] tai ranh gioi diem > nguong fold (nhu dong LEN cua chac.py)."""
    from v6.natural import req_check as RC
    sys.path.insert(0, os.path.join(KHO, "experts/P4/n1209/len1")); import len1 as L1
    new = []
    for r in rs:
        i = r["id"]
        if r.get("final") == "04" or i not in S:
            new.append(r); continue
        rows = list(r.get("rows") or []); k = 0; s = S[i]
        for j in np.argsort(-s):
            if s[j] <= th[it[i]]:
                break
            c = (F[i]["ab"][j, 0] + F[i]["ab"][j, 1] + 1) / 2 * DT
            if any(RC.row_type(x) == "xoa" and RC.is_segment(x) and RC.joint_dist(c, x) <= 0.5 for x in rows):
                continue
            rows.append({**L1.XO, "start": max(0.0, c - 0.25), "end": c + 0.25}); k += 1
        r2 = {**r, "rows": sorted(rows, key=lambda x: float(x["start"]) if x.get("start") is not None else -1), "final": "03" if k and r.get("final") in ("01", "02") else r.get("final")}
        new.append(r2 if k and not (RC.constraint_reasons(r2) is not None and RC.constraint_reasons(r) is None) else r)
    return new


def bat(r):
    """tap chi so thao tac xoa (doan) duoc bat boi dong xoa cua record."""
    from v6.natural import req_check as RC
    rows = [x for x in RC.live_rows(r) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
    return {n for n, e in enumerate((r.get("_m") or {}).get("edits") or []) if RC.edit_type(e) == "xoa" and RC.is_segment(e) and any(RC.seg_match(e, x, "xoa") for x in rows)}


def do(a):
    import chac as CH
    F = pickle.load(open(os.path.join(CD, a.feat), "rb")); S = pickle.load(open(os.path.join(CD, a.oof), "rb"))
    fold = {i: F[i]["fold"] for i in F}; real = [i for i in F if F[i]["real"]]; mx = {i: float(S[i].max()) for i in S}
    y = np.concatenate([F[i]["y"] for i in sorted(S)]); p = np.concatenate([S[i] for i in sorted(S)])
    from sklearn.metrics import roc_auc_score
    print(f"# Z bước 0 — {len(S)} tệp, {len(y)} ranh giới, dương {int(y.sum())}, AUC ranh giới {roc_auc_score(y, p):.3f}\n")
    print("| hạng ngưỡng | ghi chú | ngưỡng fold 0–4 | Z0a mối mới (3 nền) | TB | Z0b tệp thật mới (3 nền) | TB | tệp thật vượt (mọi) | 7b vi nền → mới (TB) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for rk, note in ((3, "ĐẶT TRƯỚC"), (1, "phụ"), (2, "phụ")):
        th = {k: sorted((mx[i] for i in real if fold[i] != k), reverse=True)[rk - 1] for k in range(5)}
        vuot = sum(mx[i] > th[fold[i]] for i in real); A, Bz, b7 = [], [], []
        for s in S3:
            rs = pickle.load(open(NEN.format(s=s), "rb"))
            nw = them(rs, F, S, th, fold)
            A.append(sum(len(bat(r2) - bat(r)) for r, r2 in zip(rs, nw)))
            Bz.append(sum(r["expected"] == "01" and r["final"] == "01" and r2["final"] == "03" for r, r2 in zip(rs, nw)))
            b7.append((float(CH.chi(CH.vec(rs).sum(0))["7b"]), float(CH.chi(CH.vec(nw).sum(0))["7b"])))
        b7 = np.mean(b7, 0)
        print(f"| {rk} | {note} | {' / '.join(f'{th[k]:.2f}' for k in range(5))} | {' / '.join(map(str, A))} | {np.mean(A):.1f} | {' / '.join(map(str, Bz))} | {np.mean(Bz):.2f} | {vuot} | {b7[0]:.4f} → {b7[1]:.4f} |")
        if rk == 3:
            gate = (np.mean(A), np.mean(Bz))
    print(f"\n**Z0a** {gate[0]:.1f} (cần ≥ 40) ⇒ {'QUA' if gate[0] >= 40 else 'TRƯỢT'}; **Z0b** {gate[1]:.2f} (cần ≤ 1) ⇒ {'QUA' if gate[1] <= 1 else 'TRƯỢT'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "hoc", "do"]); ap.add_argument("--oof", default="oof.pkl"); ap.add_argument("--lim", type=int, default=0)
    ap.add_argument("--feat", default="feat.pkl"); ap.add_argument("--ep", type=int, default=15)
    a = ap.parse_args(); {"trich": trich, "hoc": hoc, "do": do}[a.cmd](a)
