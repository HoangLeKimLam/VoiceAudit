# -*- coding: utf-8 -*-
"""21/11: ban sao cho W6B2M3 (_w6b2m3 = TB 3 seed LoRA, oof h6w6b2m3). Goc 18/11: bo thuc te cho LoRA doan 8 s (_w8) qua harness v18.tt_bang (bao_kv, tau vi bo VSS, nen vft4v, ban FBGE_FTBE).
  chay --ten goc18          : (env KHONG co FT_TAG) moc FBGE_FTBE nhu ung vien -> cache/n1118_vong/tt_rows_goc18.json + --md
  chay --ten w8 --w8        : (env FT_CD=.../ft8 FT_TAG=_w8 + FT8_*) cot xoa = FT ft8_tt (diem day _w8) + OOF natvi h6w6b2m3_vft4v
  cong --md M               : so tt_rows_w8 vs tt_rows_goc18 (cong dat truoc 18/11, CONTEXT #348) -> M (noi them), cache/n1118_vong/CONG_tt_w6b2m3.json"""
from __future__ import annotations

import argparse
import json
import os
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong")
NGOAI = ("p4_that_ngoai_", "p4_tepdai_dev_")


def chay(a) -> None:
    import bao_kv as B
    if a.w8:
        import ft8_tt
        B.FT = ft8_tt
        goc = B.tt.oof
        B.tt.oof = lambda n: goc("h6w6b2m3_vft4v" if n == "h6ftbe_vft4v" else n)
    import v18
    v18.tt_bang(argparse.Namespace(md=a.md, ban=["FBGE_FTBE"], bo=a.bo, tag="_" + a.ten, cong=[]))


def cong(a) -> None:
    import ge as GE
    O_ = GE.O_
    R0 = json.load(open(os.path.join(CD, "tt_rows_goc18.json"))); R1 = json.load(open(os.path.join(CD, "tt_rows_w6b2m3.json")))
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
    L = ["", "**Cổng thực tế CŨ (tham khảo) W6B2: FBGE_FTBE với cột xoá _w6b2m3 (TB 3 seed LoRA) − FBGE_FTBE ứng viên** (nền vft4v, harness bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
        [f"- (ngoài cổng) ô tăng > 2 điểm % và > 1 tệp: {len(tot)}" + "".join(f"\n  - {x}" for x in tot), "", f"⇒ **W6B2M3 thực tế (cổng cũ, tham khảo): {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    p = os.path.join(CD, "CONG_tt_w6b2m3.json"); json.dump({"qua": qua, "tut": tut, "ngoai": ngoai, "tot": tot}, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["chay", "cong"]); ap.add_argument("--ten", default="w8")
    ap.add_argument("--w8", action="store_true"); ap.add_argument("--md", required=True); ap.add_argument("--bo", nargs="+", default=[])
    a = ap.parse_args(); {"chay": chay, "cong": cong}[a.cmd](a)
