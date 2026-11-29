# -*- coding: utf-8 -*-
"""mep_ghep: luat dung 2a TRONG job. Doc orc2_vft4v.log: tran 11g vi cua bien the d24 (dinh phu <= 24 khung, doan < 0,5 s) - TR3.
>= +0,02 -> ghi QUYET = chay; nguoc lai QUYET = dung + ghi ly do vao experts/P4/dem/N1116_MEP.md."""
import os
import re
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1116_mep_ghep")
L = open(os.path.join(CD, "orc2_vft4v.log"), encoding="utf-8").read()
g = lambda nm: float(re.search(rf"^{re.escape(nm)} vi: .*?11g ([0-9.]+)", L, re.M).group(1))  # noqa: E731
d = g("OR 0.5:0.5:24") - g("TR3")
ok = d >= 0.02
open(os.path.join(CD, "QUYET"), "w").write("chay\n" if ok else "dung\n")
print(f"tran d24 11g vi {d:+.4f} -> {'chay' if ok else 'dung'}")
if not ok:
    open(os.path.join(KHO, "experts", "P4", "dem", "N1116_MEP.md"), "w", encoding="utf-8").write(
        "# N1116 MEP — mep_ghep: DỪNG ở 2a\n\n"
        f"Trần (oracle, seed vft4v) của biến thể đỉnh phụ ≤ 24 khung / đoạn < 0,5 s: 11g vi {d:+.4f} < +0,02 (luật 2a đặt trước, BAO_mep_ghep §1) ⇒ không học bộ đoán, không ghep_thu.\n"
        "Trần biến thể ≤ 14 khung / < 0,3 s: +0,0191 (cũng < +0,02). Log: experts/P4/cache/n1116_mep_ghep/orc_vft4v.log, orc2_vft4v.log.\n")
sys.exit(0)
