# -*- coding: utf-8 -*-
"""don_bay_1118: BO THUC TE (harness bao_kv, tau vi bo VSS) cho dau nho db.py, chong len ban FBGE_FTBE cua vong_1118/v18.py
(= FBGME3_FTBE3 phia harness: nen vft4v, bg seed 0 cot 0 en, khong MEPD). Ban DB<x> = FBGE_FTBE + db.ap(dang x) voi dau hd_vft4v.pkl (fold cua tep);
dac trung TR3 (cot 2, 3) = bao_kv.bo_diem("TR3") tren bo / oof h32tr3 + h6i8f tren natvi.
Cong (dat truoc, BRIEF don_bay_1118): khong o nao tut > 2 diem % VA > 1 tep (vu oan: tang); vu oan tep that ngoai + tep dai (vi + en) tang <= 1 tep.
  python experts/P4/n1116/don_bay_1118/tt_db.py --dang D A --md experts/P4/dem/N1118_DB_THUC_TE.md --bo ..."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118"))
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "nen_cuc_bo"))
import db  # noqa: E402

REF = "FBGE_FTBE"
COT = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
NGOAI = ("p4_that_ngoai_", "p4_tepdai_dev_")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--dang", nargs="+", required=True); ap.add_argument("--md", required=True)
    ap.add_argument("--bo", nargs="+", required=True); ap.add_argument("--s", default="vft4v"); a = ap.parse_args()
    import bao_kv as B
    import tt
    import v18
    v18.CD = db.CD                                                        # tt_rows*.json ghi vao cache cua minh, khong vao n1118_vong
    diem0, main0 = B.bo_diem, B.main
    MD = pickle.load(open(os.path.join(db.CD, f"hd_{a.s}.pkl"), "rb"))
    items = db.C.items_nat(sets=db.C.NAT); info = db.thong_tin(items); N4 = db.nap(a.s)
    bans = {f"DB{x}": x for x in a.dang}

    def main_db():
        nat1, bo1 = B.nat, B.bo_diem                                       # da la ban va cua v18 (FBGE_FTBE)

        @__import__("functools").lru_cache(maxsize=None)
        def tau():
            return db.tau_of(nat1(REF), info)

        def nat_(ban):
            if ban not in bans:
                return nat1(ban)
            base, T = nat1(REF), tau(); out = {}
            for i, sc in base.items():
                v = info.get(i)
                if v is None or i not in N4:
                    out[i] = sc; continue
                m = min(len(sc), len(N4[i])); p = np.c_[sc[:m, :2], N4[i][:m, 2:4]]
                out[i] = db.ap(p, MD[v["fold"]], T[(v["lg"], v["fold"])], v["lg"], bans[ban])
            return out

        def bo_(ban, bo):
            if ban not in bans:
                return bo1(ban, bo)
            P, R3, tb, T = bo1(REF, bo), diem0("TR3", bo), tt.tep_bo(bo), tau(); out = {}
            for i, sc in P.items():
                lg, f = str(tb[i][1].get("lang", ""))[:2], int(tb[i][2])
                if i not in R3 or lg not in ("vi", "en"):
                    out[i] = sc; continue
                m = min(len(sc), len(R3[i])); p = np.c_[sc[:m, :2], R3[i][:m, :2]]
                out[i] = db.ap(p, MD[f], T[(lg, f)], lg, bans[ban])
            return out
        B.nat, B.bo_diem = nat_, bo_
        return main0()
    B.main = main_db
    md = os.path.join(KHO, a.md)
    v18.tt_bang(argparse.Namespace(md=a.md, bo=a.bo, ban=[REF, *bans], cong=[], tag="_db"))
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and (c[1] == REF or c[1] in bans):
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    L, kq = [], {}
    for ban in bans:
        tut, vu = [], [0, 0]
        for (bo, b_), v in rows.items():
            if b_ != ban or (bo, REF) not in rows:
                continue
            r0 = rows[(bo, REF)]
            for j, nm in enumerate(COT):
                if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                    continue
                d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
                if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                    tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
                if "vu oan" in nm and bo.startswith(NGOAI):
                    vu[0] += r0[j][0]; vu[1] += v[j][0]
        ok = [("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
              ("vu oan tệp thật ngoài + tệp dài (vi + en) tăng ≤ 1 tệp", vu[1] - vu[0] <= 1, f"{vu[0]} → {vu[1]}")]
        qua = all(o for _, o, _ in ok); kq[ban] = {"qua": qua, "tut": tut, "vu": vu}
        L += ["", f"**Cổng thực tế (đặt trước, BRIEF don_bay_1118): {ban} − {REF}** (seed {a.s}, harness bao_kv, không MEPD)", ""] + \
             [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ban} thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    p = os.path.join(db.CD, "CONG_tt.json"); json.dump(kq, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main()
