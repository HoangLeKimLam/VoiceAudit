# -*- coding: utf-8 -*-
"""P4 25/10 (CONTEXT §19.3a) — thong ke TUONG DOI trong tep co tach tep sua / tep that duoi vang khong?
AUC (tep co thao tac loai c vs tep that, cung cond) cho: max = logit(max cot) (nhu nguong hien tai);
rel = logit(max) - trung vi logit cot (dinh so voi nen cua chinh tep); prom = logit(dinh 1) - logit(dinh 2) (cach >= 0,3 s).
  PYTHONPATH=. python -X utf8 experts/P4/do_tuong_doi_auc.py --bo p4_dieukien p4_dieukien_kenh   -> experts/P4/dem/TUONG_DOI_AUC.md"""
import argparse, json, os, pickle
from collections import defaultdict
import numpy as np
from scipy.signal import find_peaks
from experts.P4 import common as C

def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))

def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean()) if len(p) and len(n) else float("nan")

def stats(col):
    z = lg(col); pk, _ = find_peaks(z, distance=C.D.MAXD); h = np.sort(z[pk])[::-1] if len(pk) else np.array([z.max()])
    return {"max": float(z.max()), "rel": float(z.max() - np.median(z)), "prom": float(h[0] - (h[1] if len(h) > 1 else np.median(z)))}

ap = argparse.ArgumentParser(); ap.add_argument("--bo", nargs="+", default=["p4_dieukien", "p4_dieukien_kenh"]); a = ap.parse_args()
items = C.items_nat(); goc = C.fuse1()
L = ["# Thong ke tuong doi trong tep — fuse1, AUC tep sua vs tep that cung cond (CONTEXT §19.3a)", "",
     "| bo | cond | cot | n sua / that | AUC max | AUC rel | AUC prom |", "|---|---|---|---|---|---|---|"]
for bo in a.bo:
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
    S = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
    srcs = {r["src"] for r in recs}
    recs += [{"id": s, "src": s, "meta": items[s]["meta"]} for s in srcs if s in items and s in goc]
    S = {**S, **{s: goc[s] for s in srcs if s in goc}}
    acc = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["id"] not in S: continue
        cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1] if r["id"] != r["src"] else "goc"
        g, x = C.joints2(r["meta"]); P = np.asarray(S[r["id"]], np.float32)
        e03 = [e for e in r["meta"].get("edits", []) if str(e.get("level2", "")).startswith("03")]
        for c, js in ((0, g), (1, x)):
            st = stats(P[:, c])
            key = "sua" if js else ("that" if not e03 else None)
            if key: acc[(cond, c)][key].append(st)
    for (cond, c), d in sorted(acc.items(), key=lambda kv: (kv[0][1], kv[0][0] != "goc", kv[0][0])):
        s, t = d["sua"], d["that"]
        L.append(f"| {bo} | {cond} | {'ghep' if c == 0 else 'xoa'} | {len(s)} / {len(t)} | " + " | ".join(f"{auc([v[k] for v in s], [v[k] for v in t]):.3f}" for k in ("max", "rel", "prom")) + " |")
p = os.path.join(C.DEM, "TUONG_DOI_AUC.md"); open(p, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
