# -*- coding: utf-8 -*-
"""h03 tham do B (du lieu that cua nhom): moc xoa natvi / naten (goc) + amilong (AMI micro xa = phong vang TRUOC khi sua)
so voi diem min cac khoang lang tu nhien cach moi moc >= 0,5 s trong CUNG tep. Kem diem fuse1 cot xoa tai cung diem."""
import json, os, sys, pickle, time
import numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import env, file_stats, point_feats, gaps, SR
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
from experts.P4 import common as C
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
OUT = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(3)
f1 = C.fuse1()
todo = []
for s, n in (("natvi", 220), ("naten", 220), ("amilong", 999)):
    m = json.load(open(os.path.join(BASE, "data_labels/v6", s, "manifest.json")))
    c = [e for e in m if e["cfg"] == "goc" and not e["meta"].get("lockbox") and e["id"] in f1 and C.joints2(e["meta"])[1]]
    if s != "amilong":
        c = [e for e in c if e["kind"].startswith("xoa_loi")]
    rng.shuffle(c); todo += [(s, e) for e in c[:n]]
rows = []; t0 = time.time()
for s, e in todo:
    w = os.path.normpath(os.path.join(V4, e["wav"]))
    if not os.path.exists(w): continue
    x, sr = sf.read(w, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    E, bb, tc = env(x); st = file_stats(E, bb); G = gaps(bb, tc)
    gj, xj = C.joints2(e["meta"]); alljt = [t for t, _ in C.D.joints(e["meta"])]
    sp = [(ed["start"], ed["end"]) for ed in e["meta"]["edits"] if ed.get("start") is not None]
    p = f1[e["id"]][:, 1].astype(np.float32)
    def fs(t):
        k = int(t / C.DT); return float(p[max(0, k - 2):k + 3].max())
    def ingap(t): return any(g[0] - 0.01 <= t <= g[1] + 0.01 for g in G)
    dur = len(x) / SR
    for t in xj:
        if 0.15 < t < dur - 0.15:
            rows.append((s, e["id"], 1, e["kind"], ingap(t), fs(t), point_feats(E, bb, tc, st, t), [ed.get("fade_ms") for ed in e["meta"]["edits"] if ed.get("sub") == "cat_bo"][0]))
    ok = lambda t: min([abs(t - u) for u in alljt] + [9]) >= 0.5 and not any(a - 0.3 <= t <= b + 0.3 for a, b in sp) and 0.2 < t < dur - 0.2
    cu = [t for t in rng.uniform(0, dur, 60) if ok(t)][:12]                                 # U: diem bat ky
    cg = [t for t in (rng.uniform(g[0], g[1]) for g in G) if ok(t)]                       # G: diem bat ky TRONG khoang lang
    cm = [g[2] for g in G if ok(g[2])]                                                   # M: diem min khoang lang (kieu bien())
    for lab, cs in (("U", cu), ("G", cg[:12]), ("M", cm[:12])):
        for t in cs:
            rows.append((s, e["id"], 0, lab, ingap(t), fs(t), point_feats(E, bb, tc, st, t), None))
print("tep", len(todo), "dong", len(rows), "s", round(time.time() - t0, 1))
pickle.dump(rows, open(os.path.join(OUT, "real_rows.pkl"), "wb"))
