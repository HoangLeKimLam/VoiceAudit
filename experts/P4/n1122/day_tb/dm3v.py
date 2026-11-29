# -*- coding: utf-8 -*-
"""DM3V (BAO_DAY_TB.md, khai sau khi xem DM3): cot xoa tep vi = oof/dm3.pkl, tep en = oof/h6w6b2m3_<s>.pkl -> oof/dm3v_<s>.pkl"""
import os, pickle, shutil, sys
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
O = os.path.join(C.P4, "oof"); items = C.items_nat(); D = pickle.load(open(os.path.join(O, "dm3.pkl"), "rb"))
for s in ("vft4v", "vft4vs1", "vft4vs2"):
    U = pickle.load(open(os.path.join(O, f"h6w6b2m3_{s}.pkl"), "rb"))
    out = {i: (D[i] if items[i]["meta"]["lang"] == "vi" else U[i]) for i in U}
    p = os.path.join(O, f"dm3v_{s}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(s, "vi", sum(items[i]["meta"]["lang"] == "vi" for i in out), "en", sum(items[i]["meta"]["lang"] == "en" for i in out))
shutil.copy(os.path.join(O, "dm3_q75.json"), os.path.join(O, "dm3v_q75.json"))
