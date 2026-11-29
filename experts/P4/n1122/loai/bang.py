# -*- coding: utf-8 -*-
"""LOAI (22/11, lanes/P4/moi_1116/BAO_LOAI.md): bang hoc dau PHAN LOAI «moi xoa (y 1) <-> mep ghep (y 0)» cho ssl_ft8.hoc (FT8_BANG).
Hang = MOI moc sua that (C.joints2) cua tep goc natvi / naten co wav; khong co hang tep that. Fold theo nguoi (items).
  python experts/P4/n1122/loai/bang.py -> cache/n1122_loai/tam_loai.pkl"""
import collections, os, pickle, sys
import numpy as np
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

if __name__ == "__main__":
    items = C.items_nat(); R = collections.defaultdict(list); wav = {}
    for i, v in sorted(items.items()):
        if v["set"] not in C.NAT or v["cfg"] != "goc" or not v.get("wav") or v["meta"].get("lang") not in ("vi", "en") or v["real"]:
            continue
        g, x = C.joints2(v["meta"])
        for t, y in [(t, 0) for t in g] + [(t, 1) for t in x]:
            R["id"].append(i); R["tc"].append(float(t)); R["y"].append(y); R["fold"].append(int(v["fold"])); R["vi"].append(v["meta"]["lang"] == "vi")
            R["vss"].append(str(v["meta"].get("source")) == "vss"); R["kind"].append(str(v["meta"].get("kind") or i.split("_", 1)[1].rsplit("_", 1)[0]))
        if g or x:
            wav[i] = v["wav"]
    n = len(R["id"])
    T = {k: np.array(v) for k, v in R.items()}; T["nhom"] = np.array(["a"] * n); T["real"] = np.zeros(n, bool); T["x1"] = np.full(n, np.nan); T["wav"] = wav
    for lg, m in (("vi", T["vi"]), ("en", ~T["vi"])):
        print(lg, "hang", m.sum(), "xoa", (T["y"][m] == 1).sum(), "ghep", (T["y"][m] == 0).sum(), "fold", np.bincount(T["fold"][m]).tolist(),
              collections.Counter(zip(T["kind"][m], T["y"][m])).most_common(8))
    print("tep", len(wav), "hang", n)
    p = os.path.join(KHO, "experts", "P4", "cache", "n1122_loai", "tam_loai.pkl"); pickle.dump(T, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
