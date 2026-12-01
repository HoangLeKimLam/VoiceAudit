# -*- coding: utf-8 -*-
"""P5 · cham dau ca tep (01/12): bat tep giong may CA tep theo nhom (da hoc / CHUA THAY / qua kenh) o nguong = phan vi (1 - fa) diem
tep THAT tu nhien natvi / naten fold khac; bao nham tren doi giong AI (02), ghep that, that tu nhien.
  python experts/P5/dau_tep/cham_dau.py heads_a.pkl:cot [heads_b.pkl:cot ...]   (duong tuong doi BASE)"""
import collections, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dau_tep as DT  # noqa: E402
M = DT.e6(); it = M.items()
from v6.data import lockbox as LB  # noqa: E402
held = LB.heldout_engines()
def nhom(i):
    v = it[i]; m = v["meta"]; lg = v["lang"]
    if M._e1.is_tts_file(m):
        if not (M.frame_labels(m, 50).all()): return None
        h = "CHUA THAY" if (set(LB.engines_of(m)) & held) or not v["train"] else "da hoc"
        return f"may ca tep {h} · {lg}" + (" · qua kenh" if m.get("cfg", "goc") != "goc" or v["set"] == "p5_xu_ly" else "")
    k = m.get("kind") or ""
    if v["set"] in ("v6natvi", "v6naten"):
        et = {str(e.get("level2", "")) for e in m.get("edits", [])}
        if not et: return f"BN that tu nhien · {lg}"
        if "doi_giong_ai" in k or any("02_giong_toan_cuc" == x for x in et): return f"BN doi giong toan tep (02) · {lg}"
        if any(x.startswith("03_ghep") for x in et): return f"BN ghep that · {lg}"
    return None
G = {i: nhom(i) for i in it}
fa = float(os.environ.get("FA", "0.0025"))
cols = []
for spec in sys.argv[1:]:
    p, _, c = spec.rpartition(":"); H = pickle.load(open(os.path.join(DT.BASE, p), "rb")); cols.append((os.path.basename(p), dict(zip(H["ids"], np.asarray(H["P"])[:, int(c)]))))
rows = collections.defaultdict(dict); ns = collections.Counter(g for g in G.values() if g)
for name, S in cols:
    ref = collections.defaultdict(list)
    for i, g in G.items():
        if g and g.startswith("BN that tu nhien") and i in S: ref[(it[i]["lang"], it[i]["fold"])].append(S[i])
    thr = {(lg, f): np.quantile(np.concatenate([ref[(lg, k)] for k in range(5) if k != f]), 1 - fa) for lg in ("vi", "en") for f in range(5)}
    hit = collections.Counter()
    for i, g in G.items():
        if g and i in S: hit[g] += S[i] >= thr[(it[i]["lang"], it[i]["fold"])]
    for g in ns: rows[g][name] = hit[g] / ns[g]
print("| nhom | n | " + " | ".join(n for n, _ in cols) + " |\n|---|---|" + "---|" * len(cols))
for g in sorted(rows): print(f"| {g} | {ns[g]} | " + " | ".join(f"{rows[g].get(n, float('nan')):.3f}" for n, _ in cols) + " |")
