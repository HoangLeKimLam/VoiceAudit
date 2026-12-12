# -*- coding: utf-8 -*-
"""12/12 GEM2-A M6 nhanh B (CONTEXT #600; BAO_GEM2_A.md): cong w2v cho dong LEN bien yeu, en, tren nen W45 (en = W4).
Bang dong LEN -> goi NGUYEN run_part_b_len_borderline_gate (proxy) + lap lai dung bo loc cua no de dung lai records -> thuoc P0 -> out/m6b.md"""
import json, os, pickle, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import du  # noqa: E402
G = du.goc("step0_v2_m6_proposal_recall_and_len_gate")
OUT = os.path.join(du.KHO, "experts/P4/n1212/gem2/a/out"); W_KHONG = -99.0          # khong co hang bang H6 trong +-0,5 s (= «-inf», huu han cho np.quantile)


def kh(x):
    return json.dumps(x, sort_keys=True, default=str)


def len_mod():
    sys.path.insert(0, os.path.join(du.KHO, "experts/P4/n1209/len2")); import len2 as L
    return L, pickle.load(open(os.path.join(L.CD, "q_en.pkl"), "rb"))


def bang_len():
    from v6.natural import req_check as RC
    L, Q = len_mod(); I = du.it()
    rs0 = du.nap(f"{du.VA}/cache/n1206_bac1/rec_mulcqg_{du.S3[0]}.pkl")["en"]; real = [r["id"] for r in rs0 if r["expected"] == "01"]
    lam = {i: (L.lam_sao(Q[i][1].astype(np.float64)) if i in Q and Q[i][0] >= L.G0 else 0.0) for i in set(real) | set(Q)}
    th = {k: float(np.quantile([lam.get(i, 0.0) for i in real if I[i]["fold"] != k], 0.995, method="higher")) for k in range(5)}
    tab = du.nap(du.VA + "/cache/n1113_h6i8/ung.pkl"); n = len(tab["id"])
    F = np.stack([np.load(os.path.join(du.FT8, f"oof_ft_{t}.npy"))[:n] for t in ("w6b2", "w6b2_s1", "w6b2_s2")], 1).mean(1)
    T = {}
    for k in np.where(~tab["vi"])[0]:
        T.setdefault(tab["id"][k], []).append(((tab["t"][k] + 0.5) * du.DT, F[k]))
    rows = []; REC = {}
    for s in du.S3:
        pre = {r["id"]: r for r in du.nap(f"{du.VA}/cache/n1211_w/rec_w4_{s}.pkl")["en"]}; REC[s] = pre
        for r in du.rec_w45("en", s):
            i = r["id"]; k0 = {kh(x) for x in pre[i].get("rows") or []}; new = [x for x in r.get("rows") or [] if kh(x) not in k0]
            if not new:
                continue
            p0 = RC.constraint_reasons(pre[i]) is None and RC.contrib(pre[i])["k4"]; p1 = RC.constraint_reasons(r) is None and RC.contrib(r)["k4"]
            ed = [e for e in (r.get("_m") or {}).get("edits") or [] if RC.edit_type(e) == "xoa" and RC.is_segment(e)]
            mg = float(np.log(max(lam.get(i, 0.0), 1e-12)) - np.log(th[I[i]["fold"]]))
            for x in new:
                typ = RC.row_type(x); a, b = float(x["start"]), float(x["end"]); moc = [(a + b) / 2] if typ == "xoa" else [a, b]
                w = [f for tc, f in T.get(i, []) if np.isfinite(f) and min(abs(tc - m) for m in moc) <= 0.5]
                rows.append(dict(file=i, fold=I[i]["fold"], nen=s, lang="en", t=moc[0], typ=typ, kh=kh(x), len_zg_margin=mg, local_w2v_score=max(w) if w else W_KHONG,
                                 is_tp_xoa=int(typ == "xoa" and any(RC.seg_match(e, x, "xoa") for e in ed)), la_tep_that=int(r["expected"] == "01"),
                                 is_len_only_fp01=int(r["expected"] == "01" and bool(p1) and not p0)))
    return pd.DataFrame(rows), REC, th


def loc(dn):
    """= vong loc cua run_part_b_len_borderline_gate (giu nguyen nguong) -> mat na giu."""
    keep = np.ones(len(dn), bool)
    for f in sorted(dn["fold"].unique()):
        tr = dn[dn["fold"] != f]; va = np.where((dn["fold"] == f).to_numpy())[0]
        tz = float(np.quantile(tr["len_zg_margin"].to_numpy(), 0.40)); t01 = tr[tr["la_tep_that"] == 1]["local_w2v_score"].to_numpy()
        tw = float(np.quantile(t01, 0.75)) if len(t01) >= 4 else float(np.quantile(tr["local_w2v_score"].to_numpy(), 0.30))
        for j in va:
            if dn["len_zg_margin"].iloc[j] < tz and dn["local_w2v_score"].iloc[j] < tw:
                keep[j] = False
    return keep


def dung_lai(r, pre, giu):
    from v6.natural import req_check as RC
    k0 = {kh(x) for x in pre.get("rows") or []}; new = [x for x in r.get("rows") or [] if kh(x) not in k0]; kept = [x for x in new if kh(x) in giu]
    if len(kept) == len(new):
        return r
    if not kept:
        return pre
    r2 = {**pre, "rows": sorted(list(pre.get("rows") or []) + kept, key=lambda x: float(x["start"]) if x.get("start") is not None else -1),
          "final": "03" if pre.get("final") in ("01", "02") else pre.get("final")}
    return pre if (RC.constraint_reasons(r2) is not None and RC.constraint_reasons(pre) is None) else r2


def main():
    import chac as CH
    df, REC, th = bang_len(); df.to_pickle(os.path.join(du.CD, "m6b_len.pkl"))
    prox = G.run_part_b_len_borderline_gate(df, lang="en"); print("proxy script:", json.dumps(prox), flush=True)
    X0, X1, info = [], [], []
    for s in du.S3:
        dn = df[df["nen"] == s].reset_index(drop=True); keep = loc(dn); bo = dn[~keep]
        gf = {}
        for f_, k_, g_ in zip(dn["file"], dn["kh"], keep):
            gf.setdefault(f_, set()).update([k_] if g_ else [])
        b = du.rec_w45("en", s); n = [dung_lai(r, REC[s][r["id"]], gf[r["id"]]) if r["id"] in gf else r for r in b]
        X0.append(CH.vec(b)); X1.append(CH.vec(n))
        info.append(dict(nen=s, dong_len=len(dn), bo=int((~keep).sum()), bo_tp=int(bo["is_tp_xoa"].sum()), bo_tep_that=int(bo[bo["la_tep_that"] == 1]["file"].nunique())))
    X0, X1 = np.stack(X0), np.stack(X1)
    p = lambda X, k: [float(CH.chi(X[j].sum(0))[k]) for j in range(3)]  # noqa: E731
    t0, t1 = [int(X0[j][:, 0].sum()) for j in range(3)], [int(X1[j][:, 0].sum()) for j in range(3)]
    dt = np.mean(t1) - np.mean(t0); d7 = np.mean(p(X1, "7b")) - np.mean(p(X0, "7b"))
    L = ["# M6 nhánh B — cổng w2v cho dòng LEN biên yếu (en, nền W45 = W4 en; bước 0, cổng #600)", "",
         f"θ LEN2 en theo fold: { {k: round(v, 2) for k, v in th.items()} }", "", "| nền | dòng LEN | bỏ | bỏ trúng xoá | tệp thật có dòng bỏ |", "|---|---|---|---|---|"] + \
        [f"| {d['nen']} | {d['dong_len']} | {d['bo']} | {d['bo_tp']} | {d['bo_tep_that']} |" for d in info] + ["",
         "| en | nền W45 (3 nền) | mới (3 nền) | Δ TB |", "|---|---|---|---|"]
    for k in ("7a", "7b", "10P4", "11P4"):
        L.append(f"| {k} | {' / '.join('%.4f' % v for v in p(X0, k))} | {' / '.join('%.4f' % v for v in p(X1, k))} | {np.mean(p(X1, k)) - np.mean(p(X0, k)):+.4f} |")
    L.append(f"| tệp thật bị báo | {' / '.join(map(str, t0))} | {' / '.join(map(str, t1))} | {dt:+.1f} |")
    L += ["", f"Proxy script (không phải cổng): fp01 giảm TB {prox['mean_3seeds_fp01_saved']}, tỉ lệ mất TP LEN {prox['mean_3seeds_len_tp_loss_rate']}", "", "### Cổng #600 M6 B", ""]
    v = [("tệp thật en giảm ≥ 1,5 / nền (TB)", dt <= -1.5, f"{dt:+.1f}"), ("7b en tụt ≤ 0,004", d7 >= -0.004, f"{d7:+.4f}")]
    L += [f"- {n}: {s} ⇒ {'ĐẠT' if ok else 'TRƯỢT'}" for n, ok, s in v] + ["", f"⇒ **M6 B bước 0: {'QUA' if all(o for _, o, _ in v) else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); open(os.path.join(OUT, "m6b.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
