# -*- coding: utf-8 -*-
"""11/12 SC (CONTEXT #589a): hang so theo fold cho luoi MULCQG + LEN trong goi p4_ghep_xoa_v1 (fold 0-4 = OOF, 5 = ban cuoi = cung luat, moi fold).
KHONG dat moi: Z0 = cuc_bo.z0_fold (p99 higher, z luoi 4 gia thuyet tai ung vien tep that); nguong ghep bo_ghep = do_dieu_kien.nguong (1 - f03 cua max
cot ghep FBG tep that vi khong VSS) nhu harness bo thuc te (tt_cur.th_nat); theta LEN = phan vi lam* tep that (vi 1,0 = max; en 0,995 higher) nhu ttq.py.
CHAY TRONG CAY VA_i8du (cwd = cay; ung.pkl / OOF fbg cua nen DU). In JSON ra stdout (job ghi vao goi bang bash).
  python hang_so.py [--cu]   (--cu: tu kiem nguong ghep tren OOF CU cua kho goc, phai = 0,9947 / 0,9873 / 0,9947 / 0,9881 / 0,9764 #462)"""
import json, os, pickle, sys
import numpy as np
K = os.getcwd(); sys.path.insert(0, K); sys.path.insert(0, os.path.join(K, "experts/P4/n1205/luoi_codec"))
import cuc_bo as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
it = C.items_nat(); out = {"nguon": {}}

# ---- Z0
CB.MU = True; S, U = CB.nap_luoi(), CB.ung(); Z = CB.z0_fold(S, U, 0.99); allz = []
for i, r in S.items():
    if i in U and it[i]["real"]:
        allz += [CB.zloc(r, t * C.DT - 0.5, t * C.DT + 0.5) for t in set(U[i])]
Z[5] = float(np.quantile(allz, 0.99, method="higher")); out["Z0"] = {str(k): float(v) for k, v in sorted(Z.items())}
out["nguon"]["Z0"] = f"cuc_bo.z0_fold(q 0,99) tren cache/n1205_luoimu + {K}/experts/P4/cache/n1113_h6i8/ung.pkl; 5 = moi fold ({len(allz)} ung vien tep that)"

# ---- nguong ghep vi (bo_ghep)
real = {i: (v["meta"]["lang"], v["fold"]) for i, v in it.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v["real"]
        and not (v["meta"]["lang"] == "vi" and v["meta"].get("source") == "vss")}
for ten, d in (("cu", GOC), ("du", K)) if "--cu" in sys.argv else (("du", K),):
    g, x = (pickle.load(open(os.path.join(d, "experts/P4/oof", f"{n}.pkl"), "rb")) for n in ("fbg_vft4v", "h6w6b2m3mulcqg_vft4v"))
    sc = {}
    for i in g:                                                         # = bao_kv.nat("FBG_FTBE") (cat theo do dai chung)
        p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); sc[i] = np.c_[p[:m], q[:m]]
    th = DK.nguong(sc, real)
    v5 = np.array([sc[i][:, :2].max(0) for i, (lg, _) in real.items() if i in sc and lg == "vi"])
    tg = {str(f): float(th[("vi", f)][0]) for f in range(5)}; tg["5"] = float(np.quantile(v5[:, 0], 1 - DK.Q))
    print(ten, "nguong ghep vi", {k: round(v, 4) for k, v in tg.items()}, file=sys.stderr)
out["tg_ghep_vi"] = tg
out["nguon"]["tg_ghep_vi"] = f"do_dieu_kien.nguong (q {DK.Q}) tren cot 0 oof/fbg_vft4v (cay DU), tep that vi khong VSS; 5 = moi fold"

# ---- theta LEN
th_len = {}
for lg, ten, qth in (("vi", "len7v", 1.0), ("en", "len2", 0.995)):
    ls = json.load(open(os.path.join(GOC, f"experts/P4/n1209/len2/out/{ten}_mulcqg.json")))["lam_that"]
    ev = pickle.load(open(os.path.join(GOC, f"experts/P4/cache/n1210_ttcur/ev_{lg}.pkl"), "rb"))["theta"]
    t = {k: float(np.quantile([v for i, v in ls.items() if it[i]["fold"] != k], qth, method="higher")) for k in range(6)}
    assert all(t[k] == ev[k] for k in range(5)), (lg, t, ev)
    th_len[lg] = {str(k): v for k, v in t.items()}
out["theta_len"] = th_len
out["nguon"]["theta_len"] = "phan vi lam* tep that (n1209/len2/out/{len7v,len2}_mulcqg.json lam_that; vi q 1,0, en q 0,995 higher); 0-4 trung ev_<lg>.pkl TTCUR; 5 = moi fold"
print(json.dumps(out, ensure_ascii=False, indent=1))
