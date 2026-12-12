# -*- coding: utf-8 -*-
"""06/12 VETOF — chan doan SAU dinh gia (khong chon gi, khong doi tham so): vi sao tep sua dang bat bi coi la lien mach.
Moi tep (hop 3 nen): bac, gia thuyet thang, zg / z max, khoang cach moc gan bien nhat so vung mu z_cat (m + canh = 27 khung), buoc tay (manifest meta.thu_thuat, tep ky).
-> in bang (dem/N1206_VETOF.md dan vao)."""
from __future__ import annotations

import json
import os
import pickle
import sys
from collections import Counter

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vetof as VF  # noqa: E402
from experts.P4 import common as C  # noqa: E402

IT = C.items_nat()
MAN = {}
for lg, p in (("vi", "data_labels/v6/natvi/manifest.json"), ("en", "data_labels/v6/naten/manifest.json")):
    fp = os.path.join(VF.KHO, p)
    if os.path.exists(fp):
        m = json.load(open(fp)); m = m.get("items", m) if isinstance(m, dict) else m
        for r in (m.values() if isinstance(m, dict) else m):
            if isinstance(r, dict) and r.get("id"):
                MAN[r["id"]] = r


def tay(i: str) -> str:
    tt = ((MAN.get(i) or {}).get("meta") or {}).get("thu_thuat") or []
    tt = tt if isinstance(tt, list) else [tt]
    return ",".join(sorted({str(x) for x in tt if str(x).startswith("tay_")})) or "-"


for lg in ("vi", "en"):
    Q = json.load(open(os.path.join(VF.CD, f"quyet_{lg}.json"))); TK = json.load(open(os.path.join(VF.CD, f"tk_{lg}.json")))
    H = pickle.load(open(os.path.join(VF.P4C, VF.MU[lg], "all.pkl"), "rb")); sai, bac_ = {}, {}
    for s in VF.S3:
        for r in pickle.load(open(os.path.join(VF.CAY, "experts/P4/cache/n1206_bac1", f"rec_nen_{s}.pkl"), "rb"))[lg]:
            if IT[r["id"]]["cfg"] != "goc":
                continue
            tt = VF.thao_tac(r)
            if tt and any(x[4] for x in tt) and Q.get(r["id"], 0):
                sai[r["id"]] = (r, tt)
    c = Counter(); rows = []
    for i, (r, tt) in sorted(sai.items()):
        zg, zm, w = TK[i]; rate, N, hop = H[i][w][0], H[i][w][1], H[i][w][2]; dur = sf.info(IT[i]["wav"]).duration
        canh = min(min(j, dur - j) for _, _, _, j, _ in tt); mu = 27 * hop
        ly = "ky (ma hoa lai SAU sua?)" if VF.bac(r) == "ky" else ("moc trong vung mu z_cat" if canh < mu else ("z max = 0: cung pha hai phia" if zm == 0 else "z max > 0 nhung < Zf"))
        c[(VF.bac(r), f"{rate}/{N}", ly, tay(i))] += 1
    print(f"\n### {lg}: {len(sai)} tệp sửa đang bắt bị coi liền mạch (hợp 3 nền)\n\n| bậc | giả thuyết thắng | lý do (xếp theo thứ tự) | bước tẩy (manifest) | tệp |\n|---|---|---|---|---|")
    for k, v in sorted(c.items(), key=lambda x: -x[1]):
        print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {v} |")
    if lg == "vi":                                                       # moi tep ky: ti le lien mach theo buoc tay
        k2 = Counter()
        for i, q in Q.items():
            if i.endswith(tuple()) or "_ky_" not in i:
                continue
            k2[(tay(i), q)] += 1
        print("\nMọi tệp kỹ vi (gốc) theo bước tẩy: liền mạch / tổng — " + "; ".join(f"{t}: {k2[(t, 1)]}/{k2[(t, 0)] + k2[(t, 1)]}" for t in sorted({t for t, _ in k2})))
