# -*- coding: utf-8 -*-
"""G6 (22/11, lanes/P4/moi_1116/BAO_G6.md): bang hoc LoRA doan 6 s cho COT GHEP (cau hinh W6 cua cot xoa) cho ssl_ft8.hoc (FT8_BANG).
  = ssl_ghep/tam.pkl (a: ung vien cot 0, y = cach moc ghep <= 0,1 s; b: moc ghep that)  [31 641]
  + tam_b2 nhom b, y 0 (tam ngau nhien, nhu bg)                                          [22 624]
  + tam_b2 nhom d (am kho B2: rut lang lanh tinh + dinh hoi thoai, tep that duoc hoc)    [5 386]
Bo hang am cach moc GHEP that < 1 s (tranh nhan sai). Fold theo nguoi (da co trong hai bang).
  python experts/P4/n1122/g6/bang.py -> cache/n1122_g6/tam_g6.pkl"""
import os, pickle, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

if __name__ == "__main__":
    G = pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ghep", "tam.pkl"), "rb")); B = pickle.load(open(os.path.join(C.P4, "cache", "n1120_b2", "tam_b2.pkl"), "rb"))
    items = C.items_nat(); gh = {}
    def xa_ghep(i, t):
        if i not in gh:
            gh[i] = C.joints2(items[i]["meta"])[0] if i in items else []
        return all(abs(t - g) >= 1.0 for g in gh[i])
    m = (((B["nhom"] == "b") & (B["y"] == 0)) | (B["nhom"] == "d"))
    m &= np.array([xa_ghep(i, t) for i, t in zip(B["id"], B["tc"])])
    K = ("id", "tc", "nhom", "y", "fold", "vi", "real", "vss")
    T = {k: np.r_[G[k], B[k][m]] for k in K}; T["y"][len(G["y"]):] = 0; T["nhom"][len(G["y"]):] = np.where(B["nhom"][m] == "d", "d", "r")
    T["wav"] = {**B["wav"], **G["wav"]}; T["x1"] = np.full(len(T["y"]), np.nan)
    thieu = [i for i in set(T["id"].tolist()) if i not in T["wav"] or not os.path.exists(T["wav"][i])]; assert not thieu, thieu[:5]
    print("hang", len(T["y"]), "duong", int(T["y"].sum()), "them tu b2", int(m.sum()), "bo vi gan moc ghep", int((((B["nhom"] == "b") & (B["y"] == 0)) | (B["nhom"] == "d")).sum() - m.sum()),
          "fold", np.bincount(T["fold"]).tolist(), "tep", len(set(T["id"].tolist())))
    p = os.path.join(C.P4, "cache", "n1122_g6", "tam_g6.pkl"); pickle.dump(T, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
