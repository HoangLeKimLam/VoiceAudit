# -*- coding: utf-8 -*-
"""09/12 LEN6V (CONTEXT #556): LEN5V + chi them dong vao tep NEN da ket luan 03 (quyet dinh cap tep khong doi => Req 4 khong doi theo cau truc).
  cham --lg vi --ten len6v ; tt khong can (khong doi tep nao)"""
import pickle, sys
sys.argv, ARGV = sys.argv[:1], sys.argv
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1209/len5"); sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1209/len1")
import len5 as L5  # noqa: E402
import len1 as L1  # noqa: E402
L = L5.L; _f = {}


def loai(s, i, ev):
    if s not in _f:
        _f[s] = {r["id"]: r.get("final") for r in pickle.load(open(L1.REC.format(t="mulcqg", s=s), "rb"))[L.LG]}
    return L5.loai(s, i, ev) if _f[s].get(i) == "03" else []


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cham"]); ap.add_argument("--ten", default="len6v"); ap.add_argument("--lg", default="vi")
    a = ap.parse_args(ARGV[1:]); a.kappa = None; L.LG = a.lg; L5.L4.D = 12; L.QTH = 1.0; L.LOAI = loai
    L.cham(a)
