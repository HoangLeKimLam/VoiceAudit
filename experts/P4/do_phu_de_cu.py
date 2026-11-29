# -*- coding: utf-8 -*-
"""P4 - DO PHU DE CU cot xoa (24/10, sau nhom soi): tren mot bo, theo cond: % moc xoa that co dinh fuse1 (<= 8 / 16 s, cach >= 0,3 s) trong +-100 ms;
cung so khi them ung vien nominate_z (buoc nhay khung XLS-R); p6 trung vi tai dinh trung. Chi doc, khong hoc.
  PYTHONPATH=. python -X utf8 experts/P4/do_phu_de_cu.py --bo p4_dieukien_kenh"""
import argparse, json, os, pickle, collections
import numpy as np
from experts.P4 import common as C
from experts.P4.verify_v1.score import nominate_z
from v6.natural import req_check as RC

ap = argparse.ArgumentParser(); ap.add_argument("--bo", default="p4_dieukien_kenh"); a = ap.parse_args()
recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8"))
p6 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{a.bo}.pkl"), "rb"))
goc = C.fuse1()                                                  # hang «goc»: tep nguon natvi / naten (OOF fuse1 goc)
srcs = {r["src"] for r in recs}
items = C.items_nat()
recs += [{"id": s, "src": s, "meta": items[s]["meta"]} for s in srcs if s in items and s in goc]
p6.update({s: goc[s] for s in srcs if s in goc})
S = collections.defaultdict(lambda: [0, 0, 0, []])    # cond -> [n moc, phu fuse1, phu fuse1+z, p6 tai dinh trung]
for r in recs:
    if r["id"] not in p6: continue
    xo = C.joints2(r["meta"])[1]                                   # moc xoa that (nhu arm_verify.labels_at)
    if not xo: continue
    cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1] if r["id"] != r["src"] else "goc"
    P = p6[r["id"]].astype(np.float32); T = len(P); z = C.frames(r["id"])[:T]
    k = 8 * int(np.ceil(T * C.DT / 16)) if T * C.DT > 16 else 8
    pf = C.peaks(P[:, 1], k=k); pz = [t for t in C.peaks(nominate_z(z)[:, 1], k=k) if not len(pf) or np.abs(pf - t).min() >= C.D.MAXD]
    for t0 in xo:
        s = S[cond]; s[0] += 1
        hit = [t for t in pf if abs((t + 0.5) * C.DT - t0) <= C.TOL]
        s[1] += bool(hit); s[2] += bool(hit) or any(abs((t + 0.5) * C.DT - t0) <= C.TOL for t in pz)
        if hit: s[3].append(P[hit[0], 1])
print("| cond | n moc xoa | phu fuse1 | phu fuse1 + z | p6 trung vi tai dinh trung |"); print("|---|---|---|---|---|")
for c, (n, f, fz, pp) in sorted(S.items(), key=lambda kv: kv[0] != "goc"):
    print(f"| {c} | {n} | {f / n:.0%} | {fz / n:.0%} | {np.median(pp) if pp else float('nan'):.2f} |")
