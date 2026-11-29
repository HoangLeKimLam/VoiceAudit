"""q02 wx smoke: ba_dong (A2X, en) tren bound STACK seed 0 + tep_dai_x; in 2 dong dau moi bang."""
from experts.P4.n1111.q02_req10_en import wx
rows, so = wx.ba_dong("gt_p4_m01_nen_vi_vft4v_ns005", "A2X", 0.005, ("en",))
print("\n".join(rows["en"][:6])); print(so)
print("\n".join(wx.tep_dai_x("vft4v", 0.005)))
print("SMOKE_OK")
