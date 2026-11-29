# -*- coding: utf-8 -*-
"""THAM DO (P2, 12/11): bang vu oan theo nguon x fold x nguoi noi tren OOF natvi / naten o ngan sach 3 %, bao ca hai cach khi bo VSS.
Luu ban ghi gon vao .tmp_v6/cache/p2_recs_ngansach3.pkl de phan tich tiep khong can nap lai Ctx9. KHONG phai ket qua nop.
So trong lanes/P2/BAO_CAO_1211.md muc 3 lay tu day.
Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/vu_oan_theo_nguon.py"""
import os
import pickle
import sys
import warnings
from collections import Counter, defaultdict

warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.boundary import fuse9 as F9  # noqa: E402
from v6.boundary import fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

OUT = os.path.join(".tmp_v6", "cache", "p2_recs_ngansach3.pkl")
OP = dict(f03=0.005, freg=0.005, fh=0.0025, ftts=0.0)

ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
recs = ctx.records(**OP)
it = ctx.items
rows = []
for r in recs:
    i = r["id"]
    m = it[i]["meta"]
    rows.append(dict(id=i, set=r["set"], expected=r["expected"], final=r["final"], lang=ctx.lang[i], fold=int(ctx.fold[i]),
                     dur=float(len(ctx.PB[i]) * D.DT), source=str(m.get("source")), person=str(m.get("person")),
                     chuyen=bool(m.get("edits_khong_tinh")), meta={k: v for k, v in m.items() if isinstance(v, (str, int, float, bool))},
                     lv={x["level2"] + ("|" + str(x.get("via")) if x.get("via") else "") for x in r["rows"]},
                     mx=ctx.PB[i].max(0).astype(np.float32), hp=np.asarray(ctx.HP[i], np.float32)))
pickle.dump(rows, open(OUT, "wb"))
print("da luu", OUT, len(rows))
print("meta mau (tep that vss):", next((x["meta"] for x in rows if x["source"] == "vss" and x["expected"] == "01"), None))

fa = lambda x: x["final"] in ("02", "03")  # noqa: E731
for lg in ("vi", "en"):
    real = [x for x in rows if x["lang"] == lg and x["expected"] == "01"]
    goc = [x for x in real if not x["chuyen"]]
    print(f"\n== {lg}: tep that {len(real)} · 01 goc {len(goc)} · vua chuyen {len(real) - len(goc)} ==")
    # nguon x fold
    tab = defaultdict(lambda: [0, 0])
    for x in goc:
        tab[(x["source"], x["fold"])][0] += fa(x); tab[(x["source"], x["fold"])][1] += 1
    srcs = sorted({s for s, _ in tab})
    print("  vu oan 01 goc theo nguon x fold (vu oan/tong):")
    for s in srcs:
        print(f"    {s:8s}", "  ".join(f"f{f}: {tab[(s, f)][0]:2d}/{tab[(s, f)][1]:3d}" for f in range(5)),
              "· so nguoi:", len({x["person"] for x in goc if x["source"] == s}))
    # tat ca tep (ca tep sua) theo nguon x fold -> nguon nao chi nam trong mot fold (mo hinh fold do chua tung thay nguon)
    allt = defaultdict(int)
    for x in rows:
        if x["lang"] == lg:
            allt[(x["source"], x["fold"])] += 1
    print("  moi tep (that + sua) theo nguon x fold:")
    for s in sorted({s for s, _ in allt}):
        n = [allt[(s, f)] for f in range(5)]
        print(f"    {s:8s}", n, f"· fold lon nhat chiem {max(n) / sum(n):.2f}")
    # nguon 'chua tung thay' = nguoi noi/nguon ma fold khac gan nhu khong co
    k_all, n_all = sum(map(fa, goc)), len(goc)
    for ten, g in (("bo VSS", [x for x in goc if x["source"] != "vss"]),):
        k = sum(map(fa, g))
        print(f"  01 goc: {k_all}/{n_all} = {k_all / n_all:.3f} · {ten}: {k}/{len(g)} = {k / len(g):.3f}")
    # do dai theo nguon
    print("  do dai trung vi (s) theo nguon:", {s: round(float(np.median([x["dur"] for x in goc if x["source"] == s])), 1) for s in srcs})
    # he thong khi bo VSS khoi ca tu va mau
    for ten, keep in (("tat ca", lambda x: True), ("bo VSS", lambda x: x["source"] != "vss")):
        ids = {x["id"] for x in rows if x["lang"] == lg and keep(x)}
        m = RC.metrics([r for r in recs if r["id"] in ids])
        print(f"  he thong [{ten:7s}] n={len(ids)}: Req1 {m['1']:.3f} Req2 {m['2']:.3f} Req3 {m['3']:.3f} Req4 {m['4']:.3f}")

# VSS: vu oan co tap trung theo tap (episode) khong
vss = [x for x in rows if x["source"] == "vss" and x["expected"] == "01" and not x["chuyen"]]
key = None
for k in ("host_file", "host", "video", "src_file", "file"):
    if vss and k in vss[0]["meta"]:
        key = k
        break
print("\n== VSS theo tap ==  khoa:", key)
if key:
    import re
    ep = lambda x: re.sub(r"_seg\d+.*$", "", str(x["meta"][key]))  # noqa: E731
    c_all = Counter(ep(x) for x in vss)
    c_fa = Counter(ep(x) for x in vss if fa(x))
    print(f"  so tap: {len(c_all)} · tap co vu oan: {len(c_fa)} · phan bo so vu oan/tap: {sorted(c_fa.values(), reverse=True)}")
    print("  tap vu oan nhieu nhat:", [(e[:60], c_fa[e], c_all[e]) for e, _ in c_fa.most_common(5)])
print("  kenh gay vu oan VSS:", dict(Counter(l for x in vss if fa(x) for l in x["lv"]).most_common()))

# tep vua chuyen sang 01 (WebRTC NS muc <= 2): kenh nao no, nhan cuoi la gi
print("\n== Tep vua chuyen 01 ==")
for lg in ("vi", "en"):
    g = [x for x in rows if x["lang"] == lg and x["expected"] == "01" and x["chuyen"]]
    print(f"  {lg}: {sum(map(fa, g))}/{len(g)} vu oan · kenh:", dict(Counter(l for x in g if fa(x) for l in x["lv"]).most_common()),
          "· nhan cuoi:", dict(Counter(x["final"] for x in g)))

# do dai: tep 01 goc, khong tinh VSS
print("\n== Vu oan 01 goc (bo VSS) theo do dai ==")
for lg in ("vi", "en"):
    g = [x for x in rows if x["lang"] == lg and x["expected"] == "01" and not x["chuyen"] and x["source"] != "vss"]
    out = []
    for lo, hi in ((0, 6), (6, 10), (10, 15), (15, 99)):
        h = [x for x in g if lo <= x["dur"] < hi]
        out.append(f"{lo}-{hi}s: {sum(map(fa, h))}/{len(h)}")
    print(f"  {lg}:", " · ".join(out))
