# -*- coding: utf-8 -*-
"""P4 - CHAN DOAN tep dai (24/10): AUC diem moi noi (+-0,5 s) vs max tep that CUNG bo + ty le bat o vu oan 5 / 10 % (nguong dat tren chinh bo dev:
CHI de chan doan, KHONG chon nguong). Chay: PYTHONPATH=. python -X utf8 experts/P4/do_tach_dai.py"""
import json,pickle,numpy as np
from experts.P4 import common as C
from v6.natural import req_check as RC
for bo in ("p4_tepdai_dev_vi","p4_tepdai_dev_en","amilong"):
    recs=[r for r in json.load(open(f"data_labels/v6/{bo}/manifest.json",encoding="utf-8")) if not r["meta"].get("lockbox")]
    for arm in ("fuse1","fcombo"):
        sc=pickle.load(open(f"{C.OOF_DIR}/{arm}_{bo}.pkl","rb"))
        R={0:[],1:[]}; J={0:[],1:[]}
        for r in recs:
            P=sc.get(r["id"])
            if P is None: continue
            e03=[e for e in r["meta"].get("edits",[]) if str(e.get("level2","")).startswith("03")]
            if not e03:
                for c in (0,1): R[c].append(P[:,c].max())
            for e in e03:
                c=0 if RC.edit_type(e)=="ghep" else 1
                js=[e["start"],e["end"]] if c==0 else [e["start"]]
                J[c].append(max(P[max(0,int((j-0.5)/C.DT)):int((j+0.5)/C.DT)+1,c].max() for j in js))
        msg=[]
        for c,nm in ((0,"ghep"),(1,"xoa")):
            r,j=np.array(R[c]),np.array(J[c])
            auc=(j[:,None]>r[None,:]).mean()
            tp=[(j>np.quantile(r,1-q)).mean() for q in (0.05,0.10)]
            msg.append(f"{nm}: AUC {auc:.2f}, bat o vu oan 5 % {tp[0]:.0%} / 10 % {tp[1]:.0%} (n moi {len(j)}, that {len(r)})")
        print(f"{bo:18s} {arm:6s}", " | ".join(msg))
