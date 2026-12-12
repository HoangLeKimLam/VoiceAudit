# -*- coding: utf-8 -*-
"""12/12 GEM2-A M1 (CONTEXT #600; BAO_GEM2_A.md): tail reranker cua goc/step0_v2_m1_tail_reranker.py noi vao bang de cu kho, chi vi.
  diem  -> diem rerank OOF (hoc trong (nen, fold), sieu tham so bang CV long) + proxy cua script + cot xoa moi cache/n1212_gem2a/m1x_<s>.pkl
  bang  -> records chuoi m1 vs nen W45 + cong #600 M1 -> n1212/gem2/a/out/m1.md"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import du  # noqa: E402
G = du.goc("step0_v2_m1_tail_reranker")
OUT = os.path.join(du.KHO, "experts/P4/n1212/gem2/a/out")
LUOI = [("LR", 0.03), ("LR", 0.1), ("LR", 0.3), ("HGB", 2)]          # BAO: luoi co dinh, hoa -> don gian hon (thu tu nay)


def fit(cfg, X, df, tr):
    """= vong hoc cua run_step0_m1 (am: file-max tep that + top 10 % de cu tep that, file-max x2; duong: nhan_03; can trong so). -> ham diem."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    d = df.loc[tr]; d01 = d[d["la_tep_that"] == 1]
    fm = d01.groupby("file")["score_base"].idxmax().to_numpy(); thr = float(np.quantile(d01["score_base"].to_numpy(), 0.90))
    neg = np.unique(np.concatenate([fm, d01[d01["score_base"] >= thr].index.to_numpy()])); pos = d[d["nhan_03"] == 1].index.to_numpy()
    ids_ = np.concatenate([pos, neg]); y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    wn = np.where(np.isin(neg, fm), 2.0, 1.0); sw = np.r_[np.full(len(pos), wn.sum() / max(1, len(pos))), wn]
    sc = StandardScaler().fit(X[ids_])
    m = LogisticRegression(C=cfg[1], max_iter=1000, random_state=42) if cfg[0] == "LR" else \
        HistGradientBoostingClassifier(max_depth=cfg[1], max_iter=100, learning_rate=0.05, l2_regularization=1.0, random_state=42)
    m.fit(sc.transform(X[ids_]), y, sample_weight=sw)
    return lambda idx: m.decision_function(sc.transform(X[idx]))


def chon(X, df, tr):
    """CV long: 4 fold trong (theo fold OOF) cua tap train; tieu chi f1_7b_proxy (eval_at_p0_filemax_budget) TB."""
    fo = df.loc[tr, "fold"].to_numpy(); best = None; diem = {}
    for cfg in LUOI:
        sc = np.zeros(len(tr))
        for g in np.unique(fo):
            f = fit(cfg, X, df, tr[fo != g]); sc[fo == g] = f(tr[fo == g])
        d = df.loc[tr, ["fold", "file", "la_tep_that", "nhan_03"]].copy(); d["sc"] = sc
        diem[cfg] = G.eval_at_p0_filemax_budget(d, "sc")["f1_7b_proxy"]
        if best is None or diem[cfg] > diem[best] + 1e-9:
            best = cfg
    return best, diem


def diem(a):
    J = {}
    for s in du.S3:
        df = du.bang_de_cu(s).reset_index(drop=True); X, ten = G.build_tail_features(df.assign(t=df["t"] * du.DT), Path(du.cong_dir(s)))   # script: t (giay) -> khung round(t / 0,02)
        df["score_rerank"] = np.nan; df["L_moi"] = np.nan
        df["score_lcb_zero_shot"] = df["z_tang1"] + df[["logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2"]].mean(1) \
            - 0.75 * np.std(df[["logit_w2v_s0", "logit_w2v_s1", "logit_w2v_s2"]].to_numpy(), axis=1) + df["mulcqg"]
        for f in range(5):
            tr = np.where(df["fold"] != f)[0]; va = np.where(df["fold"] == f)[0]
            cfg, dd = chon(X, df, tr); m = fit(cfg, X, df, tr)
            r_tr, r_va = m(tr), m(va); df.loc[va, "score_rerank"] = r_va
            df.loc[va, "L_moi"] = du.anh_xa(r_tr, df.loc[tr, "score_base"].to_numpy(), r_va)
            J[f"{s}|{f}"] = {"chon": cfg, "f1_trong": {str(k): v for k, v in dd.items()}}
            print(s, "fold", f, "chon", cfg, {str(k): v for k, v in dd.items()}, flush=True)
        J[s] = {k: G.eval_at_p0_filemax_budget(df, c) for k, c in (("base", "score_base"), ("lcb_zero_shot", "score_lcb_zero_shot"), ("tail_rerank", "score_rerank"))}
        print(s, "proxy script:", json.dumps(J[s]), flush=True)
        df.to_pickle(os.path.join(du.CD, f"m1_diem_{s}.pkl")); du.ghi_cot(s, df, "L_moi", "m1")
    json.dump(J, open(os.path.join(OUT, "m1_diem.json"), "w"), indent=1, default=str)


def bang(a):
    L, R, Gt, P = du.so_pp(a.tag)
    J = json.load(open(os.path.join(OUT, "m1_diem.json")))
    pr = {k: np.mean([J[s][k]["tp_xoa"] for s in du.S3]) for k in ("base", "lcb_zero_shot", "tail_rerank")}
    pf = {k: np.mean([J[s][k]["fp01_files"] for s in du.S3]) for k in ("base", "lcb_zero_shot", "tail_rerank")}
    d7 = np.mean(R[("vi", "7b")][1]) - np.mean(R[("vi", "7b")][0]); dt = np.mean(R[("vi", "that")][1]) - np.mean(R[("vi", "that")][0])
    dx = np.mean(P["xb1"]) - np.mean(P["xb0"]); mf = max(P["dfold"].values())
    v = [("bắt thêm ròng ≥ +18 mối xoá / nền", dx >= 18, f"{dx:+.1f}"), ("7b vi ≥ +0,015", d7 >= 0.015, f"{d7:+.4f}"),
         ("tệp 01 vi ≤ nền + 1", dt <= 1, f"{dt:+.1f}"), ("không fold nào > +1 (Δ tệp thật vi fold, TB 3 nền)", mf <= 1, f"max {mf:+.2f}")]
    L = ["# M1 — tail reranker (bước 0, cổng #600)", "", "Chọn siêu tham số (CV lồng) theo (nền | fold): " + "; ".join(f"{k} {J[k]['chon']}" for k in J if "|" in k), "",
         f"Proxy của script (bảng đề cử, TB 3 nền, không phải cổng): tp_xoa đề cử base {pr['base']:.1f} / LCB 0-shot {pr['lcb_zero_shot']:.1f} / rerank {pr['tail_rerank']:.1f}; "
         f"tệp thật có đề cử vượt ngưỡng base {pf['base']:.1f} / LCB {pf['lcb_zero_shot']:.1f} / rerank {pf['tail_rerank']:.1f}", ""] + L
    L += ["### Cổng #600 M1", ""] + [f"- {n}: {s} ⇒ {'ĐẠT' if ok else 'TRƯỢT'}" for n, ok, s in v]
    q = all(ok for _, ok, _ in v); L += ["", f"⇒ **M1 bước 0: {'QUA' if q else 'TRƯỢT'}** (G1–G4 tham khảo: {Gt})", ""]
    s = "\n".join(L); print(s); open(os.path.join(OUT, "m1.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["diem", "bang"]); ap.add_argument("--tag", default="m1"); a = ap.parse_args()
    {"diem": diem, "bang": bang}[a.cmd](a)
