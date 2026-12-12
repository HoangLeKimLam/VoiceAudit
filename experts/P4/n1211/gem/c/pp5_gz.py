# -*- coding: utf-8 -*-
"""GEM_C PP5 (b) (BAO_GEM_C.md): bo do pha Goertzel 16 kHz cua Gemini (NGUYEN BAN, step0_pp5) co trung quyet dinh MULCQG / LEN khong.
  mul : 79 ung vien bo r3_kiem (= r3_kiem.kiem --n 15 --dai 5): quyet dinh cache (zloc - Z0[fold] > 0) vs diem Goertzel = max khung trong +-0,5 s
  len --lg vi|en : 40 tep bo len_kiem (cung hat 20261211): co / khong su kien (cache TTCUR ev) vs max Goertzel ca tep
  rtf : RTF CPU (process_time) tren tep vi 302 s
Trung = MOT nguong (oracle) cho quyet dinh trung het. In AUC + so khop tot nhat."""
from __future__ import annotations

import os
import sys
import time

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts/P4/n1211/gem/goc"))
CMD = sys.argv[1]; ARG = dict(zip(sys.argv[2::2], sys.argv[3::2])); sys.argv = sys.argv[:1]
from step0_pp5_rtf_cascade_goertzel import goertzel_grid_phase_jump_16k as GZ  # noqa: E402


def oracle(s, y):
    """(so khop tot nhat qua moi nguong, n, AUC): y bool, s diem."""
    s, y = np.asarray(s, float), np.asarray(y, bool); th = np.r_[-np.inf, np.unique(s), np.inf]
    best = max(int(((s > t) == y).sum()) for t in th)
    from sklearn.metrics import roc_auc_score
    return best, len(y), (roc_auc_score(y, s) if 0 < y.sum() < len(y) else float("nan"))


def mul():
    for p in ("", "experts/P4/n1205/luoi_codec", "experts/P4/n1206/a1f", "experts/P4/n1211/r"):
        sys.path.insert(0, os.path.join(KHO, p))
    import pickle
    import soundfile as sf
    import cuc_bo as CB
    import luoi_cd as CD
    import luoi_moi as LM
    import luoi_tt as LT
    import score as S
    import tt
    H = CD.H; n, dai = 15, 5
    ref = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb"))
    D = [x for x in LM.ds() if x[0] in ref]; by = {}
    for i, w, s, _ in D:
        by.setdefault(s, []).append((i, w))
    tep = [x for s in sorted(by) for x in by[s][:: max(1, len(by[s]) // max(n, 1))][:n]]
    U = CB.ung(); Z = CB.z0_fold({i: [{"hop": h, "z": z} for _, _, h, z in v] for i, v in ref.items()}, U, 0.99)
    UNG = {i: (sorted(set(U[i])), CB.FOLD[i]) for i, _ in tep if i in U}
    R = LT.nap("p4_tepdai_dev_vi"); V = LT.vi_bo("p4_tepdai_dev_vi")
    ds_ = sorted((i for i in R if i in V), key=lambda i: -len(R[i][0]["z"]) * R[i][0]["hop"])[:dai]
    tep += [(i, ("tt", V[i][0], [np.asarray(r["z"], np.float32) for r in R[i]])) for i in ds_]
    RT = tt.gop_bo("p4_tepdai_dev_vi"); UNG.update({i: (sorted(set(int(x) for x in RT[i]["h6"]["D"])), V[i][2]) for i in ds_ if RT.get(i, {}).get("h6") is not None})
    ys, ss, am = [], [], 0.0
    for i, w in tep:
        if isinstance(w, tuple):
            x = S.doc_wav(w[1]).astype(np.float64); zr = w[2]
        else:
            x, sr = sf.read(w, dtype="float64"); assert sr == 16000; zr = [np.asarray(z, np.float32) for _, _, _, z in ref[i]]
        g = GZ(x); am += len(x) / 16000; ts, f = UNG.get(i, ([], 0))
        for t_ in ts:
            t0, t1 = t_ * 0.02 - 0.5, t_ * 0.02 + 0.5
            za = CB.zloc([{"hop": N / r_, "z": r} for (r_, N), r in zip(H, zr)], t0, t1)
            a, b = max(int(t0 / 0.02), 0), min(int(t1 / 0.02) + 1, len(g))
            ys.append(za - Z[f] > 0); ss.append(float(g[a:b].max()) if b > a else 0.0)
    k, N, auc = oracle(ss, ys)
    print(f"MULCQG: {len(tep)} tep, {am:.0f} s, {N} ung vien, cong (cache) {int(np.sum(ys))}; Goertzel nguong oracle khop {k} / {N}; AUC {auc:.3f}", flush=True)
    print(f"  -> {'TRUNG' if k == N else 'KHONG TRUNG'}", flush=True)


def len_():
    lg = ARG["--lg"]
    import pickle
    for q in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop",
              "experts/P4/h6i8_v1", "experts/P4/n1209/len2"):
        sys.path.insert(0, os.path.join(KHO, q))
    sys.path.insert(0, KHO)
    import len2 as L
    import score
    import tt
    E = pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1210_ttcur/ev_{lg}.pkl"), "rb")); R = E["tep"]
    BO = ("p4_vangtruoc p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_fosd p4_suatay_claude p4_suatay_mophong p4_catlang_B p4_xoakhop_mophong p4_tachkenh").split()
    F = {}
    for b in BO:
        for i, v in tt.tep_bo(b).items():
            if i in R and str(v[1].get("lang", ""))[:2] == lg:
                F[i] = v[0]
    co = sorted(i for i in F if R[i]["ev"]); khong = sorted(i for i in F if not R[i]["ev"] and R[i]["zg"] >= L.G0)
    rng = np.random.default_rng(20261211); n = 40
    chon = list(rng.choice(co, min(len(co), n // 2), replace=False)) + list(rng.choice(khong, min(len(khong), n // 2), replace=False))
    ys, ss, dt = [], [], []
    for i in chon:
        x = score.doc_wav(F[i]).astype(np.float64); g = GZ(x); ev = R[i]["ev"]
        ys.append(bool(ev)); ss.append(float(g.max()))
        if ev:                                                              # do them: dinh Goertzel gan su kien LEN nhat (giay)
            tmax = np.argmax(g) * 0.02; dt.append(min(abs(tmax - float(p)) for _, p, _ in ev))
    k, N, auc = oracle(ss, ys)
    print(f"LEN {lg}: {N} tep ({int(np.sum(ys))} co su kien); Goertzel nguong oracle khop {k} / {N}; AUC {auc:.3f}; "
          f"|argmax Goertzel - su kien| trung vi {np.median(dt) if dt else float('nan'):.2f} s (do them)", flush=True)
    print(f"  -> {'TRUNG' if k == N else 'KHONG TRUNG'}", flush=True)


def rtf():
    import soundfile as sf
    x, _ = sf.read(os.path.join(KHO, "data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav"), dtype="float64"); am = len(x) / 16000
    GZ(x[:16000 * 5])
    for k in range(3):
        c0 = time.process_time(); w0 = time.perf_counter(); GZ(x); c = time.process_time() - c0; w = time.perf_counter() - w0
        print(f"lap {k}: {am:.0f} s, RTF CPU {c / am:.4f}, tuong {w / am:.4f}", flush=True)


if __name__ == "__main__":
    {"mul": mul, "len": len_, "rtf": rtf}[CMD]()
