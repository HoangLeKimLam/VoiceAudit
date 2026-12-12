# chan doan SAU v12 (khong doi cong): mo moi dang bat bi phu quyet theo loai thao tac (kind) x kenh, nen DU, 3 nen
import collections, json, os, sys
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1206/veto1")
import veto1 as V
from experts.P4 import common as C
IT = C.items_nat()
for lg in ("vi", "en"):
    P = json.load(open(os.path.join(V.CD, f"chon_{lg}.json")))["fold"]; X = V.nap(lg); T = collections.defaultdict(lambda: [0, 0])
    for s in V.S3:
        K = V.cot(lg, s, "h6w6b2m3"); R = V.doc_rec("du", s, lg, IT, K); ids = [(i, r["fold"]) for i, r in R.items()]; Q = V.quyet(X, P, ids, K)
        for i, f in ids:
            for t, st_, en_, j, m, kind in R[i]["edits"]:
                if not m:
                    continue
                rg = Q.get((1 if t == "xoa" else 0, i), [])
                hit = any(v[2] and any(v[0] * V.DT <= e1 + V.DT and (v[1] + 1) * V.DT >= s1 - V.DT for s1, e1 in m) for v in rg)
                k = ("ky" if "ky" in kind else "khong_ky", t); T[k][0] += 1; T[k][1] += hit
                T[(kind, t)][0] += 1; T[(kind, t)][1] += hit
    print(f"## {lg} (3 nen cong don): loai | moi dang bat | bi phu | ti le")
    for k, (n, h) in sorted(T.items(), key=lambda x: -x[1][1]):
        print(f"| {k[0]} | {k[1]} | {n} | {h} | {h / max(n, 1):.3f} |")
