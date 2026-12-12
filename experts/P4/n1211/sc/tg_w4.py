# -*- coding: utf-8 -*-
"""SC W45: nguong ghep vi bo_ghep cua MULCQG tren cot 0 W4 (oof/wgfbg0_vft4v cay DU) = dung cong thuc hang_so.py (do_dieu_kien.nguong, q 0,005;
5 = moi fold). Harness bo thuc te w45 (tt_wg + tt_cur_wg th_nat) doc fbg_vft4v -> wgfbg0_vft4v. CHAY TRONG CAY VA_i8du. In JSON."""
import json, os, pickle, sys
import numpy as np
K = os.getcwd(); sys.path.insert(0, K)
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402
it = C.items_nat()
real = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]
        and not (v["meta"]["lang"] == "vi" and v["meta"].get("source") == "vss")}
R = {}
for ten in ("fbg_vft4v", "wgfbg0_vft4v"):
    g, x = (pickle.load(open(os.path.join(K, "experts/P4/oof", f"{n}.pkl"), "rb")) for n in (ten, "h6w6b2m3mulcqg_vft4v"))
    sc = {}
    for i in g:
        p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); sc[i] = np.c_[p[:m], q[:m]]
    th = DK.nguong(sc, real); v5 = np.array([sc[i][:, :2].max(0) for i, (lg, _) in real.items() if i in sc and lg == "vi"])
    tg = {str(f): float(th[("vi", f)][0]) for f in range(5)}; tg["5"] = float(np.quantile(v5[:, 0], 1 - DK.Q)); R[ten] = tg
print(json.dumps(R))
