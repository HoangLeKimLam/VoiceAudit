# -*- coding: utf-8 -*-
"""q13: soi sau nhom z05_1 / lech_khac / nham."""
import numpy as np
from collections import Counter
from experts.P4.n1111.q13_req10_vi.ana import nap, nhom

X = nap()
for s, x in X.items():
    B = x["bang"]
    Z = [b for b in B if nhom(b) == "z05_1"]
    zs = np.array([b["wS"] / b["tg"] for b in Z]); zt = np.array([b["wT"] / b["tg"] for b in Z])
    lo = np.minimum(zs, zt); L = np.array([b["L"] for b in Z])
    cr = np.array([b["capor"] / b["tcap"] for b in Z]); d20 = np.array([b["dur"] <= 20 for b in Z])
    bestme = np.array([b["cap"][1] is not None and abs(b["cap"][1][0] - b["s"]) <= .5 and abs(b["cap"][1][1] - b["t"]) <= .5 for b in Z])
    print(f"{s} z05_1 n {len(Z)}: mep yeu/tg trung vi {np.median(lo):.2f}; ca hai mep >= 0,5 tg {int((lo >= .5).sum())}; L<0,5 s {int((L < .5).sum())}; "
          f"tep <= 20 s {int(d20.sum())}; cap oracle/nguong cap >=1 {int((cr >= 1).sum())}, 0,8-1 {int(((cr >= .8) & (cr < 1)).sum())}, 0,5-0,8 {int(((cr >= .5) & (cr < .8)).sum())}; "
          f"cap tot nhat cua tep = cap dung {int(bestme.sum())}; c0 dinh ca 2 mep <= 0,5 s {sum(b['dS'] <= .5 and b['dT'] <= .5 for b in Z)}")
    q = np.array([max(b["wS"], b["wT"]) / b["tg"] for b in Z])
    print("   max mep / tg phan vi 10/50/90:", np.round(np.percentile(q, [10, 50, 90]), 2), " fade:", Counter(b["fade"] for b in Z).most_common(), " kind:", Counter(b["kind"] for b in Z).most_common(4))
    K = [b for b in B if nhom(b) == "lech_khac"]
    print(f"{s} lech_khac n {len(K)}: " + "; ".join(f"[{b['bx'][0]-b['s']:+.2f},{b['bx'][1]-b['t']:+.2f}] L{b['L']:.1f}" for b in K[:40]))
    N = [b for b in B if nhom(b) == "nham"]
    print(f"{s} nham n {len(N)}: L trung vi {np.median([b['L'] for b in N]):.2f}; L<0,5 {sum(b['L'] < .5 for b in N)}; "
          f"ca 2 mep max(c0,c1) dinh <= 0,5 s {sum(b['dSm'] <= .5 and b['dTm'] <= .5 for b in N)}; nx>0 {sum(b['nx'] > 0 for b in N)}; tep<=20 {sum(b['dur'] <= 20 for b in N)}")
    M = [b for b in B if nhom(b) == "mat_dong"]
    print(f"{s} mat_dong n {len(M)}: nG tep " + str(Counter(b['nG'] for b in M)) + " nX " + str(Counter(b['nX'] for b in M)))
