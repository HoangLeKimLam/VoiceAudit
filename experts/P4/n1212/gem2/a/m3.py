# -*- coding: utf-8 -*-
"""12/12 GEM2-A M3 (CONTEXT #600; BAO_GEM2_A.md): 12 dac trung cross-fade cua goc/step0_v2_m3_crossfade_superposition.py tren bang de cu kho, chi vi.
  diem  -> goi NGUYEN run_step0_m3 (AUC + proxy) ; lap lai vong ghep cua script de co diem trong mau cho anh xa -> cot xoa m3x_<s>
           AUC < 0,70 -> ghi out/m3.md TRUOT, khong ghi co m3_qua_auc (chuoi bo qua)
  bang  -> records chuoi m3 vs nen W45 + cong #600 M3 -> out/m3.md"""
import argparse, functools, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import du  # noqa: E402
G = du.goc("step0_v2_m3_crossfade_superposition")
G.extract_12_crossfade_features_at_t = functools.lru_cache(maxsize=None)(G.extract_12_crossfade_features_at_t)   # chi nho dem, khong doi ham
OUT = os.path.join(du.KHO, "experts/P4/n1212/gem2/a/out"); CO = os.path.join(du.CD, "m3_qua_auc")


def bang_s():
    d = pd.concat([du.bang_de_cu(s) for s in du.S3], ignore_index=True)
    return d.assign(t=(d["t"] + 0.5) * du.DT, t_khung=d["t"])                 # script: t (giay) = tam de cu


def diem(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    df = bang_s(); res = G.run_step0_m3(df, lang="vi"); print("script:", json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(OUT, "m3_diem.json"), "w"), indent=1)
    if os.path.exists(CO):
        os.remove(CO)
    auc = res["sym_auc_cf_gt5ms_vs_top5pct_01"]
    if auc < 0.70:
        L = ["# M3 — 12 đặc trưng cross-fade (bước 0, cổng #600)", "", f"- AUC đối xứng xoá cross-fade > 5 ms vs top-5 % đề cử tệp thật: **{auc:.4f}** (cần ≥ 0,70) ⇒ TRƯỢT",
             f"- (kèm) AUC mọi xoá vs top-5 %: {res['sym_auc_all_xoa_vs_top5pct_01']:.4f}; proxy script Δ f1 {res['mean_3seeds_delta_f1_7b_proxy']:+.4f}, Δ tệp thật {res['mean_3seeds_delta_fp01_files']:+.2f}",
             "", "⇒ **M3 bước 0: TRƯỢT** (vế AUC; theo BAO không chạy chuỗi thước P0)", ""]
        s = "\n".join(L); print(s); open(os.path.join(OUT, "m3.md"), "w", encoding="utf-8").write(s + "\n"); return
    open(CO, "w").write(f"{auc}\n")
    sub = df.reset_index(drop=True)
    Xcf = np.nan_to_num(np.stack([G.extract_12_crossfade_features_at_t(w, float(t)) for w, t in zip(sub["wav_path"], sub["t"])]), nan=0.0, posinf=5.0, neginf=-5.0)
    for s in du.S3:                                                          # = vong ghep cua run_step0_m3 + diem trong mau cho anh xa
        idx = np.where(sub["nen"] == s)[0]; dn = sub.loc[idx]; Xf = np.column_stack([dn["score_base"].to_numpy(), Xcf[idx]]); dn = dn.assign(L_moi=np.nan)
        for f in range(5):
            tr, va = (dn["fold"] != f).to_numpy(), (dn["fold"] == f).to_numpy(); d_tr = dn[tr]; d01 = d_tr[d_tr["la_tep_that"] == 1]
            fm = d01.groupby("file")["score_base"].idxmax().to_numpy(); thr = float(np.quantile(d01["score_base"], 0.90))
            neg = np.unique(np.concatenate([fm, d01[d01["score_base"] >= thr].index.to_numpy()])); pos = d_tr[d_tr["nhan_03"] == 1].index.to_numpy()
            lm = {g: l for l, g in enumerate(idx)}; tl = [lm[i] for i in np.concatenate([pos, neg])]
            y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]; wp = np.where(sub.loc[pos, "crossfade_ms"].to_numpy() > 5.0, 2.0, 1.0)
            wn = np.full(len(neg), wp.sum() / max(1, len(neg))); sc = StandardScaler(); clf = LogisticRegression(C=0.2, max_iter=500)
            clf.fit(sc.fit_transform(Xf[tl]), y, sample_weight=np.r_[wp, wn])
            r_tr, r_va = clf.decision_function(sc.transform(Xf[tr])), clf.decision_function(sc.transform(Xf[va]))
            dn.loc[dn.index[va], "L_moi"] = du.anh_xa(r_tr, dn.loc[dn.index[tr], "score_base"].to_numpy(), r_va)
        du.ghi_cot(s, dn.assign(t=dn["t_khung"]), "L_moi", "m3")


def bang(a):
    L, R, Gt, P = du.so_pp(a.tag); J = json.load(open(os.path.join(OUT, "m3_diem.json")))
    d7 = np.mean(R[("vi", "7b")][1]) - np.mean(R[("vi", "7b")][0]); dt = np.mean(R[("vi", "that")][1]) - np.mean(R[("vi", "that")][0]); auc = J["sym_auc_cf_gt5ms_vs_top5pct_01"]
    v = [("AUC xoá cross-fade > 5 ms vs top-5 % tệp thật ≥ 0,70", auc >= 0.70, f"{auc:.4f}"), ("7b vi ≥ +0,012", d7 >= 0.012, f"{d7:+.4f}"), ("tệp 01 vi ≤ nền + 1", dt <= 1, f"{dt:+.1f}")]
    L = ["# M3 — 12 đặc trưng cross-fade (bước 0, cổng #600)", "", f"Proxy script (không phải cổng): Δ f1 {J['mean_3seeds_delta_f1_7b_proxy']:+.4f}, Δ tệp thật {J['mean_3seeds_delta_fp01_files']:+.2f}", ""] + L
    L += ["### Cổng #600 M3", ""] + [f"- {n}: {s} ⇒ {'ĐẠT' if ok else 'TRƯỢT'}" for n, ok, s in v]
    q = all(ok for _, ok, _ in v); L += ["", f"⇒ **M3 bước 0: {'QUA' if q else 'TRƯỢT'}** (G1–G4 tham khảo: {Gt})", ""]
    s = "\n".join(L); print(s); open(os.path.join(OUT, "m3.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["diem", "bang"]); ap.add_argument("--tag", default="m3"); a = ap.parse_args()
    {"diem": diem, "bang": bang}[a.cmd](a)
