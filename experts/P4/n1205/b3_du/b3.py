# -*- coding: utf-8 -*-
"""05/12 (thu P0 05/12 §5): so tieng Viet 3 dong (bao_3_dong, P0) + en (bao_3_dong_en) tren diem INT8 DU TEP, giai ma A2X + (A1 cu | A1R).
Chay voi cwd = cay VA_i8du (. experts/P4/n1205/i8du/mt.sh). Chi doc OOF; in JSON ra stdout.
  b3.py <s> <GOC|A1R> <cuoi|mac>   (cuoi = phan vi higher + tach xoa nhu thuoc cuoi; mac = mac dinh cua cong cu P0)"""
import json, os, sys
sys.path.insert(0, os.getcwd())
from v6.boundary import fuse9 as F9  # noqa: E402
from v6.boundary import fusion as F  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD  # noqa: E402
from experts.P4.n1111.q02_req10_en import wx  # noqa: E402

s, nh, th = sys.argv[1], sys.argv[2], sys.argv[3]
b = f"gt_p4_w6b2m3_{s}_ns005"
wx.BAND = ()
if th == "cuoi":
    F9.PHAN_VI, F.TACH_XOA = "higher", True
if nh == "A1R":
    KCD.ZA1_PKL = os.path.join(C.P4, "cache", f"giai_ma_hoc_{b.replace('gt_p4_', '')}.pkl")
    assert os.path.exists(KCD.ZA1_PKL), KCD.ZA1_PKL
out, so = wx.ba_dong(b, "A2X", 0.005)
print("JSON " + json.dumps({"s": s, "nh": nh, "th": th, "za1": KCD.ZA1_PKL, "rows": out, "so": so}, ensure_ascii=False), flush=True)
