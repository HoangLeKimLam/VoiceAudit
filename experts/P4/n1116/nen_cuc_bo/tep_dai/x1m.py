# -*- coding: utf-8 -*-
"""nen_cuc_bo/tep_dai: thay thanh vien X1 (x1x, x1g) cua cot xoa FTBE bang X1 HOC LAI (thu muc <D> = HN_D cua x1c: m_f{k}.pt + h6i8/pred_f*.npy).
  hs   --d D                  : hang so z H6 cho x1x / x1g moi (= hang_so.py phan X5: bang n1113_h6i8, nen vft4vq cot 1, ref that vi khong VSS fold khac)
                                -> D/hs_x1.json
  cham --d D --bo B [B ...]   : X1 moi (mo hinh fold = person_fold) tai cac dinh h6["D"] da luu cua thuc_te/tt.py -> D/x1_<B>.pkl {id: (xx, xg)}
  kiem --d <x1 goc>           : phep thu: voi X1 GOC (n1111_q03_xoa_tvien/x1, bang n1113_h6i8/x1) phai tai lap h6 thuc_te + hang_so.json
Dung trong bao_kv.py qua ban "X1M" / "FBG_X1M" (bien X1M_D=<D>, FT_NAT=<oof natvi cot xoa cua ban moi>)."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in (KHO, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"), os.path.join(KHO, "experts", "P4", "n1115", "dong_goi")):
    sys.path.insert(0, p)
import tt  # noqa: E402
from tt import C, S  # noqa: E402


def hs(a) -> None:
    import hang_so as H
    th = H.tab_(H.D6); nh = len(th["id"]); vq = H.oof("vft4vq")
    src = {"x1x": H.nap_pred(os.path.join(a.d, "h6i8"), nh, 1, hang=False), "x1g": H.nap_pred(os.path.join(a.d, "h6i8"), nh, 2, hang=False)}
    ph = H.lay(vq, th, 1); lh = S.P.lg_x(ph); refh = th["real"] & (ph >= 0.02) & th["vi"] & ~th["vss"]
    zh = {k: H.hs_zf(m, lh, refh, th["fold"]) for k, m in src.items()}
    out = {f: {k: zh[k][f] for k in src} for f in range(6)}
    json.dump(out, open(os.path.join(a.d, "hs_x1.json"), "w"), indent=1); print("->", os.path.join(a.d, "hs_x1.json"))


def nap_x1(path: str):
    import torch
    x = S.P.mo_hinh_z("cpu")
    x.h = torch.nn.Sequential(torch.nn.Linear(3 * 512, 256), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(256, 2))
    x.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)); return x.eval()


def cham(a) -> None:
    import torch
    torch.set_num_threads(1)
    for bo in a.bo:
        out_p = os.path.join(a.d, f"x1_{bo}.pkl")
        if os.path.exists(out_p):
            print("da co", out_p); continue
        tb, R = tt.tep_bo(bo), tt.gop_bo(bo); out = {}
        ids = sorted((i for i, r in R.items() if r["h6"] is not None and len(r["h6"]["D"])), key=lambda i: tb[i][2])
        M, fo = None, None
        for i in ids:
            f = tb[i][2]
            if f != fo:
                M, fo = {"x1": nap_x1(os.path.join(a.d, f"m_f{f}.pt"))}, f
            xx, xg = S.tv_x1(M, S.doc_wav(tb[i][0]), R[i]["h6"]["D"]); out[i] = (xx.astype(np.float32), xg.astype(np.float32))
        pickle.dump(out, open(out_p + ".tmp", "wb")); os.replace(out_p + ".tmp", out_p)
        print(f"{bo}: {len(out)} tep vi co dinh -> {out_p}", flush=True)


def kiem(a) -> None:
    """X1 goc: cham lai 5 tep tepdai_dev_vi, so x1x / x1g voi h6 da luu cua tt.py (phai ~ trung)."""
    import torch
    torch.set_num_threads(1)
    tb, R = tt.tep_bo("p4_tepdai_dev_vi"), tt.gop_bo("p4_tepdai_dev_vi"); d = []
    for i in [i for i in sorted(R) if R[i]["h6"] is not None and len(R[i]["h6"]["D"])][:5]:
        M = {"x1": nap_x1(os.path.join(a.d, f"m_f{tb[i][2]}.pt"))}; xx, xg = S.tv_x1(M, S.doc_wav(tb[i][0]), R[i]["h6"]["D"]); h = R[i]["h6"]
        d.append(max(np.nanmax(np.abs(xx - h["x1x"])), np.nanmax(np.abs(xg - h["x1g"]))))
    print(f"kiem X1 goc vs h6 tt.py: max|Δ| tung tep {np.round(d, 4)}")
    assert max(d) < 1e-2


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("buoc", choices=["hs", "cham", "kiem"]); ap.add_argument("--d", required=True)
    ap.add_argument("--bo", nargs="*", default=[]); a = ap.parse_args()
    {"hs": hs, "cham": cham, "kiem": kiem}[a.buoc](a)
