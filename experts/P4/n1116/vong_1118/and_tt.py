# -*- coding: utf-8 -*-
"""dieu phoi 18/11 22:40 (CONTEXT #357): bo thuc te cho CONG VA (fmin = min z LoRA 3 s / 8 s) qua harness v18.tt_bang (bao_kv, tau vi bo VSS, nen vft4v, ban FBGE_FTBE).
  dung   : ghep day_ft_<bo>.pkl (3 s) + day_ft_w8_<bo>.pkl (8 s) -> cache/n1116_thuc_te/ft/day_ft_and_<bo>.pkl {id: (2, T) f16}; hs_ft.json + hs_ft_w8.json -> hs_ft_and.json
  chay   : cot xoa = ftand_tt.ftbe + OOF natvi h6and_vft4v (tau) -> cache/n1118_vong/tt_rows_and.json + --md
  cong   : so tt_rows_and vs tt_rows_goc18 (cong dat truoc, nhu W8) -> --md (noi them), cache/n1118_vong/CONG_tt_and.json"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong")
TT = os.path.join(KHO, "experts", "P4", "cache", "n1116_thuc_te")
NGOAI = ("p4_that_ngoai_", "p4_tepdai_dev_")


def dung(a) -> None:
    for b in a.bo:
        p3, p8, po = (os.path.join(TT, "ft", f"day_ft{t}_{b}.pkl") for t in ("", "_w8", "_and"))
        A, B = pickle.load(open(p3, "rb")), pickle.load(open(p8, "rb")); out, thieu = {}, 0
        for i, x in A.items():
            if i not in B:
                thieu += 1; continue
            x, y = np.asarray(x, np.float16), np.asarray(B[i], np.float16); m = min(len(x), len(y)); out[i] = np.stack([x[:m], y[:m]])
        pickle.dump(out, open(po + ".tmp", "wb")); os.replace(po + ".tmp", po); print(f"{b}: {len(out)} tep, thieu 8 s {thieu}", flush=True)
    H = {"3": json.load(open(os.path.join(TT, "hs_ft.json"))), "8": json.load(open(os.path.join(TT, "hs_ft_w8.json")))}
    json.dump(H, open(os.path.join(TT, "hs_ft_and.json"), "w"))


def chay(a) -> None:
    import bao_kv as B
    import ftand_tt
    B.FT = ftand_tt
    goc = B.tt.oof
    B.tt.oof = lambda n: goc("h6and_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_and", cong=[]))


def cong(a) -> None:
    import ge as GE
    O_ = GE.O_
    R0 = json.load(open(os.path.join(CD, "tt_rows_goc18.json"))); R1 = json.load(open(os.path.join(CD, "tt_rows_and.json")))
    ban = "FBGE_FTBE"; tut, ngoai, tot = [], [], []
    for k, v in R1.items():
        bo, b_ = k.split("|")
        if b_ != ban or k not in R0:
            continue
        r0 = R0[k]
        for j, nm in enumerate(O_):
            if not v[j] or not r0[j] or not v[j][1] or not r0[j][1]:
                continue
            d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
            s = f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}"
            if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                tut.append(s)
            if "vu oan" in nm and bo.startswith(NGOAI) and dk > 1:
                ngoai.append(s)
            if "vu oan" not in nm and d > 0.02 and dk > 1:
                tot.append(s)
    ok = [("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
          ("vu oan tệp thật ngoài / tệp dài không tăng > 1 tệp / bộ", not ngoai, f"{len(ngoai)} ô" + "".join(f"\n  - {x}" for x in ngoai))]
    qua = all(o for _, o, _ in ok)
    L = ["", "**Cổng thực tế VÀ (đặt trước, CONTEXT #357): FBGE_FTBE với cột xoá z ft = min(z 3 s, z 8 s) − FBGE_FTBE ứng viên** (nền vft4v, harness bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
        [f"- (ngoài cổng) ô tăng > 2 điểm % và > 1 tệp: {len(tot)}" + "".join(f"\n  - {x}" for x in tot), "", f"⇒ **VÀ thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    p = os.path.join(CD, "CONG_tt_and.json"); json.dump({"qua": qua, "tut": tut, "ngoai": ngoai, "tot": tot}, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["dung", "chay", "cong"])
    ap.add_argument("--md", default=""); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); {"dung": dung, "chay": chay, "cong": cong}[a.cmd](a)
