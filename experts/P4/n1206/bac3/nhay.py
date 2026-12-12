# -*- coding: utf-8 -*-
"""BAC3 do nhay V5s / V6s (CONTEXT #535): V5 chi nhan dong ghep SAI (IoU = 0 voi moi thao tac ghep that) va dai <= 3,0 s."""
import collections, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bac2"))
import bac2  # noqa: E402
from bac2 import B1, RC, S3, CAY, TOL  # noqa: E402
import bac3  # noqa: E402
CD = os.path.join(CAY, "experts", "P4", "cache", "n1206_bac1"); DMAX = 3.0
dem = collections.defaultdict(list)


def nguoc_s(r: dict, key=None) -> dict:
    rows = RC.live_rows(r)
    if not rows:
        return r
    ge = [e for e in bac2.eds(r) if RC.edit_type(e) == "ghep"]; them = []
    for e in bac2.eds(r):
        if RC.edit_type(e) != "xoa" or bac2.bat(e, rows):
            continue
        ys = [y for y in rows if RC.row_type(y) == "ghep" and RC.is_segment(y) and RC.joint_dist(RC.joint_of(e), y) <= TOL + 1e-9]
        if not ys:
            continue
        sai = [y for y in ys if not any(RC.seg_match(q, y, "ghep") for q in ge)]
        ngan = [y for y in sai if float(y["end"]) - float(y["start"]) <= DMAX]
        if key is not None:
            y0 = (ngan or sai or ys)[0]
            dem[key].append(("sai_ngan" if ngan else "sai_dai" if sai else "dung", float(y0["end"]) - float(y0["start"]), B1.bac(r)))
        if ngan:
            them.append({**ngan[0], "via": "ranh_gioi_xoa"})
    return {**r, "rows": list(r.get("rows") or []) + them} if them else r


ten = [t for t in bac3.BT if all(os.path.exists(os.path.join(CD, f"rec_{t}_{s}.pkl")) for s in S3)]
D = {t: {s: pickle.load(open(os.path.join(CD, f"rec_{t}_{s}.pkl"), "rb")) for s in S3} for t in ten}
v = lambda x, d=4: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
L = ["# BAC3 độ nhạy — V5s / V6s: chỉ nhận dòng ghép SAI (IoU = 0 với mọi thao tác ghép thật) và dài ≤ 3,0 s", ""]
for lg in ("vi", "en"):
    X = {}
    for t in ten:
        for s in S3:
            for V, noky in (("V5s", False), ("V6s", True)):
                rv = [nguoc_s(bac2.bien(r, bac3.GH), (t, lg) if V == "V5s" else None) for r in D[t][s][lg] if not (noky and r["kind"].endswith("_ky"))]
                X[t, V, s] = B1.X_of(rv)
    L += [f"## 7b {lg}", "", "| biến thể | " + " | ".join(bac3.BT[t] for t in ten) + " |", "|---|" + "---|" * len(ten)]
    for V, noky in (("V5s", False), ("V6s", True)):
        real = np.array([r["expected"] == "01" for r in D[ten[0]][S3[0]][lg] if not (noky and r["kind"].endswith("_ky"))])
        bs = B1.boot({t: [X[t, V, s] for s in S3] for t in ten}, real, 500, keys=("7b",)); row = []
        for t in ten:
            d = [RC.finish(dict(zip(RC.FEATS, X[t, V, s].sum(0))))[0]["7b"] for s in S3]; hr = np.mean([X[t, V, s].sum(0)[RC.FEATS.index("hr_xoa")] for s in S3]); x = bs[t]["7b"]
            row.append(f"{v(np.mean(d))} [{v(np.quantile(x, .05), 3)}; {v(np.quantile(x, .95), 3)}] {v(np.mean(x >= 0.65), 2)} · bắt {hr:.1f}")
        L.append(f"| {V} | " + " | ".join(row) + " |")
    L += ["", "Mối xoá sót có dòng ghép phủ (TB / nền): loại dòng phủ · độ dài dòng p50 / p90 (s) · bậc", ""]
    for t in ten:
        z = dem[t, lg]; c = collections.Counter(k for k, _, _ in z); dl = np.array([d for _, d, _ in z]) if z else np.zeros(1); cb = collections.Counter(b for k, _, b in z if k == "sai_ngan")
        L.append(f"- {bac3.BT[t]}: tổng {len(z) / 3:.1f}; dòng ghép sai ≤ 3 s {c['sai_ngan'] / 3:.1f}, sai > 3 s {c['sai_dai'] / 3:.1f}, chỉ có dòng ghép ĐÚNG của thao tác khác {c['dung'] / 3:.1f}; độ dài p50 {np.median(dl):.2f} / p90 {np.percentile(dl, 90):.2f}; bậc của nhóm được nhận: " + ", ".join(f"{b} {n / 3:.1f}" for b, n in cb.most_common()))
    L.append("")
open(os.path.join(HERE, "out", "bac3_nhay.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
