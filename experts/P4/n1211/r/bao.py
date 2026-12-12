# -*- coding: utf-8 -*-
"""11/12 luong R: bang RTF / RAM theo thanh phan (score.py qua do_rtf + luoi) -> experts/P4/cache/n1211_r/bang.md (chep vao dem/N1211_R.md)."""
import json
import os
import statistics as st
import sys

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/rtf"))
sys.argv = sys.argv[:1]
import do_rtf as DR  # noqa: E402
OD = os.path.join(KHO, "experts/P4/cache/n1211_r"); out = []
GOM = {"mulcqg": "P4 · lưới MULCQG (4 giả thuyết sin + đổi tần số + z_cat)", "len7v": "P4 · LEN7V vi thêm (KBD 44,1k/1024 + chuẩn hoá + Viterbi)",
       "len2": "P4 · LEN2 en thêm (KBD 16k/512 + chuẩn hoá + Viterbi)"}


def luoi(impl, k):
    p = os.path.join(OD, f"luoi_{impl}.json")
    if not os.path.exists(p):
        return None
    L = json.load(open(p)).get(k)
    if not L:
        return None
    am = L[0]["am_s"]; g = {}
    for lab in L[0]["tang"]:
        t = lab.split("_")[0]
        for f in ("s", "cpu_s"):
            g.setdefault(t, {}).setdefault(f, [0.0] * len(L))
            for j, l in enumerate(L):
                g[t][f][j] += l["tang"][lab][f]
        g[t]["ram"] = max(g[t].get("ram", 0.0), max(l["tang"][lab]["ram_them_gb"] for l in L))
    return {t: (st.median(v["s"]) / am, st.median(v["cpu_s"]) / am, v["ram"]) for t, v in g.items()}, [l["tai"]["nguoi_khac_nhan"] for l in L]


for lg, ten in (("vi", "tệp dài vi 302 s"), ("en", "tệp dài en 119 s")):
    p = os.path.join(OD, "rtf", f"tep_{lg}.json")
    out.append(f"### {ten}\n\n| thành phần | RTF tường | RTF CPU | RAM thêm GB |\n|---|---|---|---|")
    p0 = p4 = 0.0
    if os.path.exists(p):
        J = json.load(open(p)); rows, p0, p4 = DR.bang_tep(J)
        out += [f"| {DR.TEN[k]} | {r:.3f} | {rc:.3f} | {ram:.2f} |" for k, s_, r, rc, ram in rows]
        tai = [l["tai"]["nguoi_khac_nhan"] for l in J["lap"]]
    else:
        out.append("| score.py | CHƯA ĐO | | |"); tai = []
    for impl, nh in (("nb", "mã nhanh R3, 1 luồng"), ("torch4", "torch-CPU 4 luồng, mã sinh cache")):
        r = luoi(impl, lg)
        if r:
            for t, (w, c, ram) in r[0].items():
                out.append(f"| {GOM.get(t, t)} — {nh} | {w:.3f} | {c:.3f} | {ram:.2f} |")
    rn = luoi("nb", lg)
    lu = sum(v[0] for v in rn[0].values()) if rn else float("nan")
    out.append(f"| **lane P4 không lưới (P0 đưa hs0 / FT-2 / z)** | **{p4:.3f}** | | |")
    out.append(f"| **lane P4 + lưới (mã nhanh R3)** | **{p4 + lu:.3f}** | | |")
    if os.path.exists(p):
        out.append(f"| tự chạy cả thân + lưới | {p0 + p4 + lu:.3f} | | |")
        out.append(f"\nTải người khác trên 4 nhân đo (score.py, theo lần): {tai}; lưới nb: {rn[1] if rn else '—'}. RAM đỉnh tiến trình score.py {J['ru_maxrss_gb']:.2f} GB.\n")
open(os.path.join(OD, "bang.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
