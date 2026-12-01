# -*- coding: utf-8 -*-
"""P5 · kiem 'ro ri' AntiDeepfake (30/11): AUC / bat @ nham 1% tach theo CONG CU chua thay: vieneu (2025, vi, chac chan khong co
trong 29 kho cua AntiDeepfake), styletts2 (co the nam trong MLAAD / DFADD), qwen3tts (01/2026, ra SAU AntiDeepfake -> sach).
Bo phan loai tuyen tinh hoc tren cap song sinh cong cu HOC (nhu do_lop_chuathay.py); qwen3 chua tung vao bo phan loai.
  trich: python kiem_ro_ri.py trich <gustking|nii-yamagishilab/...>   ·   do: python kiem_ro_ri.py do"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import do_lop_chuathay as d
LAY = {"gustking": 4, "mms-300m-anti-deepfake": 12, "mms-300m": 12, "wav2vec2-xls-r-300m": 12}   # lop chot TRUOC khi xem diem


def q3_samples():
    S = []
    for s in ("p5tts3_vi", "p5tts3_en"):
        for x in json.load(open(os.path.join(d.BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            e = (x["meta"].get("edits") or [{}])[0]
            if e.get("start") is not None and e.get("kind") != "global" and e.get("op") != "may_ca_file":
                S.append({"x": x, "y": 1, "lang": x["meta"]["lang"], "person": x["meta"].get("person"), "held": True})
    return S


if sys.argv[1] == "trich":
    orig = d.samples; d.samples = q3_samples; d.OUT = os.path.join(HERE, "do_lop2_q3"); d.trich(sys.argv[2]); d.samples = orig
else:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from v6.boundary import detect as D
    P = d.samples(); Q = q3_samples()
    y = np.array([p["y"] for p in P]); lang = np.array([p["lang"] for p in P]); held = np.array([p["held"] for p in P])
    eng = np.array([(p["x"]["meta"]["edits"][0].get("engine") if p["held"] else "") for p in P])
    fold = np.array([D.person_fold({"person": p["person"]}) for p in P])
    ql = np.array([q["lang"] for q in Q])
    print(f"doan qwen3 vi {int((ql == 'vi').sum())} en {int((ql == 'en').sum())}")
    print("| loi | cong cu | ngon ngu | n | AUC | bat @ nham 5% | bat @ nham 1% |\n|---|---|---|---|---|---|---|")
    for tag, L in LAY.items():
        X = np.load(os.path.join(HERE, "do_lop2", tag + ".npz"))["X"][:, L].astype(np.float32)
        XQ = np.load(os.path.join(HERE, "do_lop2_q3", tag + ".npz"))["X"][:, L].astype(np.float32)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(X[~held], y[~held])  # moi cap cong cu hoc
        oof = np.zeros(len(y))
        for f in range(5):
            tr = (fold != f) & ~held; te = fold == f
            oof[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        sq = clf.predict_proba(XQ)[:, 1]
        for lg in ("vi", "en"):
            neg = oof[(lang == lg) & (y == 0)]
            groups = [("da hoc", oof[(lang == lg) & ~held & (y == 1)])] + [(e, oof[(lang == lg) & (eng == e)]) for e in ("vieneu", "styletts2")] + [("qwen3tts", sq[ql == lg])]
            for nm, pos in groups:
                if len(pos) < 5: continue
                auc = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
                r5, r1 = (np.mean(pos > np.quantile(neg, 1 - q)) for q in (0.05, 0.01))
                print(f"| {tag} L{L} | {nm} | {lg} | {len(pos)} | {auc:.3f} | {r5:.2f} | {r1:.2f} |")
