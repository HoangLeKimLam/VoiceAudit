# h03 tham do E: rui ro vu oan cua dau hieu "lo duoi san" tren tep THAT nguyen_ban theo nguon (VSS gom). Chi doc nguyen_ban natvi/naten.
import json, os, sys, pickle, numpy as np, soundfile as sf, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import env, file_stats, point_feats, gaps, SR
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"; V4 = os.path.join(BASE, "data_labels", "realistic_v4")
rng = np.random.default_rng(11); by = collections.defaultdict(list)
for s in ("natvi", "naten"):
    for e in json.load(open(os.path.join(BASE, "data_labels/v6", s, "manifest.json"))):
        if e["cfg"] == "goc" and e["kind"] == "nguyen_ban" and not e["meta"].get("lockbox"): by[e["meta"]["source"]].append(e)
R = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stm_rows.pkl"), "rb"))
j = np.array([r[5][2] for r in R if r[2] == "xoa"]); print(f"p4_suatay_mophong moc xoa: dip_floor trung vi {np.median(j):.1f} dB, <-10 dB {np.mean(j < -10):.2f}")
for src, L in sorted(by.items()):
    rng.shuffle(L); mins = []
    for e in L[:80]:
        x, _ = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        E, bb, tc = env(x); st = file_stats(E, bb); G = [g for g in gaps(bb, tc) if 0.2 < g[2] < len(x) / SR - 0.2]
        if G: mins.append(min(point_feats(E, bb, tc, st, g[2])[2] for g in G))
    m = np.array(mins); print(f"{src:6s} tep={len(m)} min dip_floor moi tep: trung vi {np.median(m):.1f} dB | ti le tep co lo < -6 dB {np.mean(m < -6):.2f}, < -10 dB {np.mean(m < -10):.2f}, < -20 dB {np.mean(m < -20):.2f}")
