# -*- coding: utf-8 -*-
"""Duoi tep that vi (b) cua ban nop H6I8_DAYDU (seed 0): tang nao day diem len? CHI doc diem / dac trung mo hinh (khong phan tich am thanh —
P0: Claude khong phan tich am thanh cac doan trong bo nghe). Moi tep that vi (b): khung dinh cua cot ghep cuoi (h32f3b_vft4v[:,0]) ->
gia tri tai khung do o tung tang: fuse1 goc (cot 0), FT-2 / FT-4v (fu = fuse1'), verify (vft4vh), cuoi; hang cua tep trong tep that o moi tang."""
import os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from experts.P4 import common as C
O = C.OOF_DIR
L = lambda n: pickle.load(open(os.path.join(O, n + ".pkl"), "rb"))
cuoi, ver, fu = L("h32f3b_vft4v"), L("vft4vh"), L("fu_ft4vh"); f1 = C.fuse1()
items = C.items_nat()
that = [i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and it["real"] and it["meta"].get("source") != "vss" and i in cuoi]
def mx(d, i, t=None):
    v = np.asarray(d[i], np.float32)[:, 0]
    return float(v.max()) if t is None else float(v[max(0, t - 2):t + 3].max())
R = []
for i in that:
    c = np.asarray(cuoi[i], np.float32)[:, 0]; t = int(c.argmax())
    R.append(dict(id=i, src=items[i]["meta"].get("source"), person=items[i]["meta"].get("person"), cuoi=float(c[t]), t=t, dur=len(c) * 0.02,
                  ver=mx(ver, i, t), fu=mx(fu, i, t), f1=mx(f1, i, t), ver_max=mx(ver, i), fu_max=mx(fu, i), f1_max=mx(f1, i)))
R.sort(key=lambda r: -r["cuoi"])
def hang(k, v): return 1 + sum(r[k] > v for r in R)
print(f"{len(R)} tep that vi (b). Top 15 theo diem cuoi (seed 0); [hang trong tep that] o tung tang:")
print("| id | nguon | nguoi | dai s | t (s) | fuse1 goc | fuse1' (FT-4v) | verify | cuoi |")
for r in R[:15]:
    print(f"| {r['id']} | {r['src']} | {r['person']} | {r['dur']:.1f} | {r['t']*0.02:.2f} | {r['f1']:.3f} [{hang('f1_max', r['f1'])}] | {r['fu']:.3f} [{hang('fu_max', r['fu'])}] | {r['ver']:.3f} [{hang('ver_max', r['ver'])}] | {r['cuoi']:.3f} |")
pos = []
for i, it in items.items():
    if it["set"] == "v6natvi" and it["cfg"] == "goc" and not it["real"] and it["meta"].get("source") != "vss" and i in cuoi:
        g, _ = C.joints2(it["meta"])
        for j in g:
            t = int(round(j / C.DT)); pos.append((mx(f1, i, t), mx(fu, i, t), mx(ver, i, t), mx(cuoi, i, t)))
P = np.array(pos); print(f"\nMoc ghep that (vi b, n={len(P)}): trung vi fuse1 {np.median(P[:,0]):.3f}, fuse1' {np.median(P[:,1]):.3f}, verify {np.median(P[:,2]):.3f}, cuoi {np.median(P[:,3]):.3f}; "
      f"ty le moc co diem cuoi >= diem tep that hang 3 ({R[2]['cuoi']:.3f}): {np.mean(P[:,3] >= R[2]['cuoi']):.3f}")
