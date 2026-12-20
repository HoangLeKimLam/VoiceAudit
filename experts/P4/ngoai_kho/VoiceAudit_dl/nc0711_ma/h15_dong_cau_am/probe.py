# -*- coding: utf-8 -*-
"""h15 thăm dò đồng cấu âm (CPU). Ứng viên = cực tiểu năng lượng giữa hai đoạn lời (giống bien(): cắt ở chỗ năng lượng thấp nhất).
Mép trái = 6 khung 10 ms có năng lượng ngay TRƯỚC khoảng trũng, mép phải = 6 khung ngay SAU — KHÔNG có khung nào chứa mối nối,
nên mọi tách biệt chỉ đến từ lệch ngữ cảnh hai bên. Cặp tự nhiên (L_i, R_i) vs cặp ghép (L_i, R_j), j cùng tệp, cách 0,5–5 s.
P2: tệp xoa_loi / xoa_loi_ky (bộ sinh nhóm): mối thật vs các cực tiểu tự nhiên khác cùng tệp."""
import json, os, sys
import numpy as np, soundfile as sf, librosa, parselmouth
from joblib import Parallel, delayed

ROOT = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
SR, H, W, K = 16000, 160, 400, 6


def cands(x):
    """(i_min, g0, g1) khung; g0..g1 = khoảng trũng quanh cực tiểu."""
    e = 10 * np.log10(librosa.feature.rms(y=x, frame_length=W, hop_length=H, center=False)[0] ** 2 + 1e-10)
    es = np.convolve(e, np.ones(3) / 3, "same")
    sp = np.percentile(e, 90)
    out, last = [], -99
    for i in range(30, len(es) - 30):
        if es[i] != es[i - 12:i + 13].min() or es[i] > sp - 15 or i - last < 25:
            continue
        if es[i - 30:i].max() < sp - 10 or es[i + 1:i + 31].max() < sp - 10:
            continue
        thr = (es[i] + sp) / 2
        g0 = i
        while g0 > 0 and es[g0 - 1] < thr: g0 -= 1
        g1 = i
        while g1 < len(es) - 1 and es[g1 + 1] < thr: g1 += 1
        if g0 - K < 0 or g1 + K >= len(es): continue
        out.append((i, g0, g1)); last = i
    return out, e


def feat_file(wav, extra=None):
    x, sr = sf.read(wav, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    M = librosa.feature.mfcc(y=x, sr=SR, n_mfcc=13, n_fft=W, hop_length=H, win_length=W, center=False)
    cs, e = cands(x)
    fm = parselmouth.Sound(x.astype(np.float64), SR).to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500)
    n = M.shape[1]
    tt = (np.arange(n) * H + W / 2) / SR
    F = np.array([[fm.get_value_at_time(k, t) or np.nan for k in (1, 2, 3)] for t in tt])
    F = np.where(np.isfinite(F), F, np.nan)
    rows = []
    for i, g0, g1 in cs:
        L = [M[1:13, g0 - K:g0].T, F[g0 - K:g0], e[g0 - K:g0]]
        R = [M[1:13, g1 + 1:g1 + 1 + K].T, F[g1 + 1:g1 + 1 + K], e[g1 + 1:g1 + 1 + K]]
        rows.append(dict(t=i * H / SR + W / 2 / SR, gap=(g1 - g0 + 1) * 0.01, L=L, R=R))
    return rows


def pair_feats(L, R):
    """vector cặp. B = cơ sở (≈ hai phía của verify_v1: chênh MFCC trung bình, chênh mức); C = đồng cấu (hướng quỹ đạo, formant)."""
    t = np.arange(K)
    sl = lambda Y: np.polyfit(t, Y, 1)[0]
    Lm, Rm = L[0][-3:].mean(0), R[0][:3].mean(0)
    Ls, Rs = sl(L[0]), sl(R[0])
    d = Rm - Lm
    cos = lambda u, v: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
    B = np.r_[np.linalg.norm(d), abs(L[2][-3:].mean() - R[2][:3].mean()), np.abs(d)]
    lf, rf = np.log(np.maximum(L[1], 50)), np.log(np.maximum(R[1], 50))
    ok = np.isfinite(lf).all() and np.isfinite(rf).all()
    if ok:
        lfs, rfs = sl(lf), sl(rf); df = rf[:2].mean(0) - lf[-2:].mean(0)
        Cf = np.r_[df, lfs, rfs, lfs * df, rfs * df, cos(lfs[:2], df[:2]), cos(rfs[:2], df[:2])]
    else:
        Cf = np.full(17, np.nan)
    C = np.r_[cos(Ls, d), cos(Rs, d), Ls * d, Rs * d, np.linalg.norm(Ls), np.linalg.norm(Rs), Cf, float(ok)]
    return B, C


def items(kinds, lang_set):
    m = json.load(open(f"{ROOT}/data_labels/v6/{lang_set}/manifest.json"))
    out = []
    for e in m:
        if e["cfg"] != "goc" or e["kind"] not in kinds or e["meta"].get("lockbox") or e["meta"]["source"] == "vss":
            continue
        out.append(e)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    res = {}
    for ls, lang in (("natvi", "vi"), ("naten", "en")):
        nb = items({"nguyen_ban"}, ls)
        if lang == "en": nb = [nb[k] for k in rng.choice(len(nb), 320, replace=False)]
        de = items({"xoa_loi", "xoa_loi_ky"}, ls)
        al = nb + de
        R = Parallel(n_jobs=2, batch_size=4)(delayed(feat_file)(os.path.normpath(f"{ROOT}/data_labels/realistic_v4/" + e["wav"])) for e in al)
        res[lang] = [(e["id"], e["kind"], e["meta"]["fold"], e["meta"]["person"], [ed.get("joint") for ed in e["meta"]["edits"]], r) for e, r in zip(al, R)]
        print(lang, len(nb), len(de), sum(len(r) for r in R), flush=True)
    import pickle
    pickle.dump(res, open(f"{OUT}/rows.pkl", "wb"))
