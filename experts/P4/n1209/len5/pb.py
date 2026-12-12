# -*- coding: utf-8 -*-
"""09/12 LEN5 (CONTEXT #555) buoc A — CHAY TRONG CAY VA_i8du: do vuot nguong cot bien 0 (ghep) / 1 (xoa) cua fuse9, nguong = Ctx9.th q 0,005
(tep THAT cung ngon ngu, fold khac; = rows03). -> cache/n1209_len5/pb_<s>.pkl {id: f16 (n, 2)} chi tep vi."""
import os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))); sys.path.insert(0, KHO)
from v6.boundary import fuse9 as F9, fusion as F  # noqa: E402
CD = os.path.join(KHO, "experts", "P4", "cache", "n1209_len5"); os.makedirs(CD, exist_ok=True)
for s in ("vft4v", "vft4vs1", "vft4vs2"):
    b = f"gt_p4_w6b2m3mulcqg_{s}_ns005"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
    t = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005) for c in (0, 1)]
    out = {i: np.stack([ctx.PB[i][:, c] - ctx.t(t[c], i) for c in (0, 1)], 1).astype(np.float16) for i in ctx.ids if ctx.lang[i] == "vi"}
    pickle.dump(out, open(os.path.join(CD, f"pb_{s}.pkl"), "wb")); print(s, len(out), {k: round(v, 3) for k, v in t[0].items() if k[0] == "vi"}, flush=True)
