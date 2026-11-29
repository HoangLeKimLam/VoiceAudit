# -*- coding: utf-8 -*-
"""27/11 (CONTEXT #429): bo thuc te cua ung vien W6B2M3 voi ngan sach kenh 03 RIENG en = 0,45 % (vi giu 0,5 %) — boc do_dieu_kien.nguong,
con lai y het w6b2m3_tt.py chay (harness v18.tt_bang, ban FBGE_FTBE, nen vft4v). A1R khong doi o nao o bo thuc te (bao_kv khong dung A1).
  env FT_CD=.../ft8 FT_TAG=_w6b2m3 FT8_*; python experts/P4/n1126/kiem/tt_en045.py --md M --bo ...  -> cache/n1118_vong/tt_rows_w6b2m3_en045.json"""
import argparse, os, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))
sys.path.insert(0, KHO)
from experts.P4 import do_dieu_kien as DK  # noqa: E402
Q = {"vi": 0.005, "en": 0.0045}


def nguong(scores, real, q=None):
    mx = {i: np.asarray(scores[i], np.float32)[:, :2].max(0) for i in real if i in scores}; out = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            v = np.array([mx[i] for i, (l, fo) in real.items() if i in mx and l == lg and fo != f])
            out[(lg, f)] = tuple(float(np.quantile(v[:, c], 1 - Q.get(str(lg)[:2], 0.005))) for c in (0, 1))
    return out


DK.nguong = nguong
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True); ap.add_argument("--bo", nargs="+", required=True); a = ap.parse_args()
    import bao_kv as B
    import ft8_tt
    B.FT = ft8_tt; B.DK = DK if hasattr(B, "DK") else None
    goc = B.tt.oof
    B.tt.oof = lambda n: goc("h6w6b2m3_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_w6b2m3_en045", cong=[]))
