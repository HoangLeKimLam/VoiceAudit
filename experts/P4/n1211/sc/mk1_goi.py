# -*- coding: utf-8 -*-
"""SC W45 cong MK1: chay lai harness bo thuc te W45 (n1211/wg/tt_wg.py --ung w45, y nhu job 9i_w_30_tt_w45) nhung moi tep vi goi CA mk1 cua
tt_wg (G6 fold k) LAN luoi.mk1 cua goi p4_ghep_xoa_v1 ((W, m) = HS["mk1"][fold]); dong ra phai TRUNG tung dong; harness dung ket qua cua GOI.
CHAY TRONG CAY (cwd = VA_i8du, TT_CAY=$PWD); doi so nhu tt_wg (--ung w45 --za1 Z --ten T --md M)."""
import collections, importlib.util, os, sys
G = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(os.getcwd(), "experts/P4/n1205/luoi_codec"))
import tt_wg  # noqa: E402
sp = importlib.util.spec_from_file_location("goi_luoi", os.path.join(G, "experts/P4/p4_ghep_xoa_v1/luoi.py")); LU = importlib.util.module_from_spec(sp); sp.loader.exec_module(LU)
assert all(tuple(LU.HS["mk1"][str(f)]) == tt_wg.MK[f] for f in range(5)), (LU.HS["mk1"], tt_wg.MK)
mk0 = tt_wg.mk1; MK0 = dict(tt_wg.MK); K = collections.Counter()


def mk1(rows, d, lang, f, n):
    a = mk0(list(rows), d, *MK0[f], collections.Counter()); m = {}; b = LU.mk1(list(rows), d, lang, f, m)
    K["tep"] += 1; K["dong_ghep_goi"] += m.get("ghep", 0); K["doi_goi"] += m.get("doi", 0); K["tep_khac"] += a != b
    n["ghep"] += m.get("ghep", 0); n["doi"] += m.get("doi", 0)
    return b


tt_wg.MK = {f: ("vi", f) for f in range(5)}; tt_wg.mk1 = mk1
try:
    tt_wg.main()
finally:
    print(f"mk1_goi: {dict(K)} -> {'TRUNG' if K['tep'] and K['tep_khac'] == 0 else 'KHAC'}", flush=True)
