# -*- coding: utf-8 -*-
"""nen_cuc_bo: gop bang bo thuc te tau moi (bao_kv.py, vi bo VSS) cua cac ban -> dem/N1118_THUC_TE_KHONGVSS.md
+ dinh gia lai cac cap quyet dinh bang MOT luat chung (= cong G-tt ket_hop): o tut > 2 diem % va > 1 tep; vu oan tep that ngoai / tep dai tang;
so voi cung luat tren bang tau cu (cac md cu).  python experts/P4/n1116/nen_cuc_bo/gop.py"""
from __future__ import annotations

import os
import re

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
CD = os.path.join(KHO, "experts", "P4", "cache", "n1118_nen_cuc_bo")
DEM = os.path.join(KHO, "experts", "P4", "dem")
MOI = {b: os.path.join(CD, f"kv_{b}.md") for b in ("main", "dd", "ng", "fbbe")}
CU = [os.path.join(DEM, f) for f in ("N1117_THUC_TE_KH.md", "N1116_DD_THUC_TE.md", "N1116_NG_THUC_TE.md", "N1116_THUC_TE_FBBE.md")]
BAN = ("TR3", "FTBE", "FBG_FTBE", "DD", "NG", "FBBE")
CAP = (("FTBE", "TR3"), ("FBG_FTBE", "FTBE"), ("DD", "FTBE"), ("NG", "FTBE"), ("FBBE", "FTBE"))
O_ = ("vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan")


def doc(p: str) -> tuple:
    """({(bo, ban): [8 o (k, n) | None]}, {(bo, ban): dong md}, cac doan con lai) cua bang chinh (11 cot, cot 3 la so tep)."""
    R, D = {}, {}
    for ln in open(p, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in BAN and c[0].startswith("p4_") and not c[2] in ("0", "1-4"):
            R[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
            D[(c[0], c[1])] = ln.rstrip("\n")
    return R, D


def cong(R: dict, moi: str, ref: str) -> tuple:
    tut, vu, len_ = [], [], []
    for (bo, ban), v in R.items():
        if ban != moi or (bo, ref) not in R:
            continue
        r0 = R[(bo, ref)]
        for j, nm in enumerate(O_):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            s = f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}"
            if "vu oan" in nm:
                if (bo.startswith("p4_that_ngoai_") or bo.startswith("p4_tepdai_dev_")) and v[j][0] > r0[j][0]:
                    vu.append(s)
            elif r0[j][0] / r0[j][1] - v[j][0] / v[j][1] > 0.02 and r0[j][0] - v[j][0] > 1:
                tut.append(s)
            elif v[j][0] / v[j][1] - r0[j][0] / r0[j][1] > 0.02 and v[j][0] - r0[j][0] > 1:
                len_.append(s)
    return tut, vu, len_


def main() -> None:
    Rn, Dn, Rc = {}, {}, {}
    for p in MOI.values():
        if os.path.exists(p):
            r, d = doc(p); Rn.update(r); Dn.update(d)
    for p in CU:
        Rc.update(doc(p)[0])
    bos = sorted({k[0] for k in Dn}, key=lambda b: [k[0] for k in Dn].index(b))
    L = ["# N1118 — bộ thực tế với τ vi BỎ tệp thật VSS (khớp thước cuối P0 vi «(b) không VSS»)", "",
         "Harness: `experts/P4/n1116/nen_cuc_bo/bao_kv.py` (bản sao `thuc_te/bao.py`; chỉ đổi τ vi = phân vị 0,995 max tệp thật natvi gốc fold khác, "
         "KHÔNG VSS; en giữ nguyên). Điểm dày có sẵn, không chấm lại GPU. Mức gốc natvi và hệ số × tính lại theo τ mới. "
         "Bằng chứng tạo tác τ cũ: `lanes/P4/moi_1116/BAO_nen_cuc_bo.md` §1–3.", "",
         "| bo | ban | tep | vi thay | vi chen | vi xoa | vi vu oan | en thay | en chen | en xoa | en vu oan |", "|---" * 11 + "|"]
    for bo in bos:
        L += [Dn[(bo, b)] for b in BAN if (bo, b) in Dn]
    for nm, p in MOI.items():                                              # muc goc + tach fold cua tung tep
        if os.path.exists(p):
            t = open(p, encoding="utf-8").read(); k = t.find("\nMuc goc")
            L += ["", f"### {nm}: mức gốc natvi + tách fold", t[k:].strip()]
    L += ["", "## Định giá lại quyết định (một luật chung = cổng G-tt ket_hop: ô tụt > 2 điểm % và > 1 tệp; vu oan tệp thật ngoài / tệp dài tăng)", ""]
    for moi, ref in CAP:
        if not any(k[1] == moi for k in Rn):
            L.append(f"- {moi} vs {ref}: chưa có điểm"); continue
        kq = {}
        for nm, R in (("τ cũ", Rc), ("τ mới", Rn)):
            tut, vu, len_ = cong(R, moi, ref); kq[nm] = not tut and not vu
            L += [f"**{moi} vs {ref} — {nm}: {'QUA' if kq[nm] else 'TRƯỢT'}** (tụt {len(tut)}, vu oan tăng {len(vu)}, tăng rõ {len(len_)})"]
            L += [f"  - tụt: {x}" for x in tut] + [f"  - vu oan: {x}" for x in vu] + [f"  - tăng: {x}" for x in len_]
        L += [f"⇒ {'**LẬT**' if kq['τ cũ'] != kq['τ mới'] else 'không lật'} (theo luật chung)", ""]
    s = "\n".join(L) + "\n"; out = os.path.join(DEM, "N1118_THUC_TE_KHONGVSS.md")
    open(out + ".tmp", "w", encoding="utf-8").write(s); os.replace(out + ".tmp", out); print(s); print("->", out)


if __name__ == "__main__":
    main()
