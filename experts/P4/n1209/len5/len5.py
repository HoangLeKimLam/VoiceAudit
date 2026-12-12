# -*- coding: utf-8 -*-
"""09/12 LEN5V (CONTEXT #555): LEN4 (troi, D 12) + theta lambda = MAX tep that fold khac + DINH LOAI su kien mot lan doi bang cot bien fuse9:
su kien «xoa» tai t -> GHEP [t - 0,25; t + 0,25] neu max vuot nguong cot 0 (ghep) >= max vuot nguong cot 1 (xoa) trong t +- 0,25 s.
  cham --lg vi --ten len5v ; tt --lg vi --ten len5v"""
import os, pickle, sys
import numpy as np
sys.argv, ARGV = sys.argv[:1], sys.argv
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1209/len4")
import len4 as L4  # noqa: E402
L = L4.L; DT, W = 0.02, 0.25
PB = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1209_len5/pb_{s}.pkl"; _pb = {}


def loai(s, i, ev):
    if s not in _pb:
        _pb[s] = pickle.load(open(PB.format(s=s), "rb"))
    P = _pb[s].get(i)
    if P is None:
        return ev
    out = []
    for typ, t1, t2 in ev:
        if typ == "xoa":
            a, b = max(int((t1 - W) / DT), 0), min(int((t1 + W) / DT) + 1, len(P))
            if b > a and float(P[a:b, 0].max()) >= float(P[a:b, 1].max()):
                typ, t1, t2 = "ghep", max(0.0, t1 - W), t1 + W
        out.append((typ, t1, t2))
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cham", "tt"]); ap.add_argument("--dev", default="cuda"); ap.add_argument("--ten", default="len5v")
    ap.add_argument("--lg", default="vi"); a = ap.parse_args(ARGV[1:]); a.kappa = None; L.LG = a.lg; L4.D = 12; L.QTH = 1.0; L.LOAI = loai
    {"cham": L.cham, "tt": L.tt_}[a.cmd](a)
