# -*- coding: utf-8 -*-
"""TEP1: doc nhom.pkl + do.pkl + B1E kb.json -> bang (in ra stdout, va cache/n1206_tep1/bang.md). Luat xep lop dat truoc trong BAO_TEP1.md."""
import collections
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tep1 as T  # noqa: E402

LOP = {"A": ("a1", "a2", "a3"), "B": ("b1", "b2", "b3"), "C": ("c1", "c3"), "D": ("d1",), "E": ("e1",), "F": ("f1", "f2")}
TEN = {"A": "đường bao (nhảy mức / khe / bậc)", "B": "nền (sàn ồn / phổ nền / dải trầm)", "C": "lời (F0 / chồng tiếng)", "D": "đổi người / kênh (MFCC)",
       "E": "lưới codec", "F": "tiếng bật / cắt biên", "G": "biên tệp ≤ 0,3 s"}
MA = [m for v in LOP.values() for m in v]
N = pickle.load(open(os.path.join(T.CD, "nhom.pkl"), "rb")); D = pickle.load(open(os.path.join(T.CD, "do.pkl"), "rb"))
KB = json.load(open(os.path.join(T.C4, "n1206_b1e", "kb.json"))); K1, K2 = set(KB["K1"]), set(KB["K2"])
NUL = {lg: {m: np.array([d[m] for l, _, _, d in D["nen"] if l == lg and m in d and d[m] == d[m]]) for m in MA} for lg in ("vi", "en")}
P99 = {lg: {m: float(np.quantile(NUL[lg][m], .99)) for m in MA} for lg in ("vi", "en")}


def vuot(lg, d):
    return [m for m in MA if m in d and d[m] == d[m] and d[m] > P99[lg][m] and (m != "f2" or d[m] > 0)]


def lop(lg, d):
    v = vuot(lg, d); out = sorted({k for k, ms in LOP.items() if any(m in v for m in ms)})
    return out + (["G"] if d.get("g") else [])


def pv(lg, m, v):
    return 100.0 * np.mean(NUL[lg][m] <= v) if v == v else float("nan")


def ev_tep(i):
    return sorted((t, d) for (j, t), d in D["dinh"].items() if j == i)


out = []
P = out.append
P("## Nền ngẫu nhiên: p99 từng phép đo và mức báo động giả của luật\n")
P("| lg | vị trí nền | " + " | ".join(MA) + " | ≥ 1 lớp A–F |")
P("|---|---|" + "---|" * len(MA) + "---|")
for lg in ("vi", "en"):
    nn = [d for l, _, _, d in D["nen"] if l == lg]
    P(f"| {lg} | {len(nn)} | " + " | ".join(f"{P99[lg][m]:.3g}" for m in MA) + f" | {100 * np.mean([bool(set(lop(lg, d)) - {'G'}) for d in nn]):.1f} % |")
P("\nTỉ lệ bắn từng lớp tại vị trí ngẫu nhiên (%): " + "; ".join(
    f"{lg}: " + ", ".join(f"{k} {100 * np.mean([k in lop(lg, d) for l, _, _, d in D['nen'] if l == lg]):.1f}" for k in LOP) for lg in ("vi", "en")))

TAB = {}
for nen, cs in (("du", (1, 0)), ("mulcqg", (1,))):
    for c in cs:
        for lg in ("vi", "en"):
            ids = sorted(N["nhom"][(nen, c, lg)], key=lambda i: min(N["info"][(nen, s, c, i)]["hang"] for s in T.S3))
            nm = f"{'DU' if nen == 'du' else 'MULCQG_DU'} — {'xoá' if c else 'ghép'} — {lg}"
            P(f"\n## {nm} (top {T.TOP} mỗi nền, hợp 3 nền: {len(ids)} tệp)\n")
            P("| tệp | nguồn | dài | hạng 3 nền | ô ghim /15 | đỉnh (s) | điểm − ngưỡng (TB) | lớp | phép đo > p99 (giá trị, phân vị) | B1E |")
            P("|---|---|---|---|---|---|---|---|---|---|")
            for i in ids:
                inf = [N["info"][(nen, s, c, i)] for s in T.S3]; E = ev_tep(i); dur = 0
                # chi lay dinh cua chinh cot nay (dinh cua cot khac cua cung tep co the nam trong ev)
                ts = sorted({round(x["t"], 2) for x in inf}); EE = [(t, d) for t, d in E if any(abs(t - u) <= .21 for u in ts)]
                L = sorted({k for _, d in EE for k in lop(lg, d)}); V = []
                for t, d in EE:
                    V += [f"{m}={d[m]:.3g} ({pv(lg, m, d[m]):.1f}) @{t:.2f}" for m in vuot(lg, d)]
                b1e = ("K1" if i in K1 else "") + ("K2" if i in K2 else "")
                TAB[(nen, c, lg, i)] = {"lop": L, "ghim": sum(x["ghim"] for x in inf), "b1e": b1e, "hang": [x["hang"] for x in inf]}
                P(f"| `{i}` | {N['src'][i]} | {T.doc(N['wav'][i]).size / T.SR:.1f} | {'/'.join(str(x['hang']) for x in inf)} | {TAB[(nen, c, lg, i)]['ghim']} | "
                  f"{'/'.join(f'{x[chr(116)]:.2f}' for x in inf)} | {np.mean([x['du'] for x in inf]):+.4f} | {','.join(L) or 'chưa rõ'} | {'; '.join(V) or '—'} | {b1e or '—'} |")

P("\n## Tổng hợp lớp × (cột, ngôn ngữ) — nền DU\n")
P("Một tệp nhiều lớp thì đếm ở mọi lớp. «ô ghim» = tổng số ô (nền × fold) mà tệp ở hạng 1–3 của pool đặt ngưỡng. B1E = có K1 / K2 (vết cắt vật lý).\n")
P("| cột | lg | lớp | tệp | trong đó B1E K1/K2 | ô ghim (của các tệp đó) | tệp |")
P("|---|---|---|---|---|---|---|")
for c in (1, 0):
    for lg in ("vi", "en"):
        rows = {i: v for (n, cc, l, i), v in TAB.items() if n == "du" and cc == c and l == lg}
        for k in list(LOP) + ["G", "chưa rõ"]:
            f = [i for i, v in rows.items() if (k in v["lop"]) or (k == "chưa rõ" and not v["lop"])]
            if f:
                P(f"| {'xoá' if c else 'ghép'} | {lg} | {k} {TEN.get(k, '')} | {len(f)} | {sum(1 for i in f if rows[i]['b1e'])} | {sum(rows[i]['ghim'] for i in f)} | "
                  + ", ".join(f"{i.replace('v6nat_nguyen_ban_', '').replace('v6naten_nguyen_ban_', 'en_')}({rows[i]['ghim']})" for i in sorted(f, key=lambda i: -rows[i]["ghim"])) + " |")

P("\n## Rủi ro: tỉ lệ bắn từng lớp tại MỐI THẬT (mẫu) so với vị trí ngẫu nhiên\n")
P("| lg | loại mối | mối | " + " | ".join(LOP) + " | ≥ 1 lớp |")
P("|---|---|---|" + "---|" * len(LOP) + "---|")
for lg in ("vi", "en"):
    for typ in ("x", "g"):
        mm = [d for l, ty, _, _, d in D["moc"] if l == lg and ty == typ]
        P(f"| {lg} | {'xoá' if typ == 'x' else 'ghép'} | {len(mm)} | " + " | ".join(f"{100 * np.mean([k in lop(lg, d) for d in mm]):.0f} %" for k in LOP)
          + f" | {100 * np.mean([bool(set(lop(lg, d)) - {'G'}) for d in mm]):.0f} % |")
    nn = [d for l, _, _, d in D["nen"] if l == lg]
    P(f"| {lg} | ngẫu nhiên | {len(nn)} | " + " | ".join(f"{100 * np.mean([k in lop(lg, d) for d in nn]):.0f} %" for k in LOP)
      + f" | {100 * np.mean([bool(set(lop(lg, d)) - {'G'}) for d in nn]):.0f} % |")


# ---- duong tran (GIA DINH, proxy) ----
def bat(c, lg, bo, s, k_any=0):
    sc = N["diem"][("du", s, c)]; real = [i for i in N["real"] if N["lang"][i] == lg]
    if k_any:
        bo = set(sorted(real, key=lambda i: -sc[i])[:k_any])
    th = {k: float(np.quantile([sc[i] for i in real if N["fold"][i] != k and i not in bo], .995, method="higher")) for k in range(5)}
    v = [x >= th[m["fold"]] for i, m in N["sua"].items() if m["lg"] == lg for x in N["moc"][("du", s, c, i)]]
    return float(np.mean(v)), len(v)


P("\n## Đường trần GIẢ ĐỊNH (proxy: đỉnh cột trong ±0,5 s ≥ ngưỡng fold; không A2X; TB 3 nền DU; LẠC QUAN vì tệp chọn theo điểm)\n")
P("| cột | lg | mối | gốc | bỏ top 1 / 3 / 5 / 8 / 10 bất kể lớp | bỏ cả lớp (số tệp → tỉ lệ bắt) |")
P("|---|---|---|---|---|---|")
for c in (1, 0):
    for lg in ("vi", "en"):
        g0 = np.mean([bat(c, lg, set(), s)[0] for s in T.S3]); nmoc = bat(c, lg, set(), "vft4v")[1]
        ka = " / ".join(f"{np.mean([bat(c, lg, set(), s, k)[0] for s in T.S3]):.3f}" for k in (1, 3, 5, 8, 10))
        rows = {i: v for (n, cc, l, i), v in TAB.items() if n == "du" and cc == c and l == lg}; cl = []
        for k in list(LOP) + ["G", "chưa rõ"]:
            f = {i for i, v in rows.items() if (k in v["lop"]) or (k == "chưa rõ" and not v["lop"])}
            if f:
                cl.append(f"{k}: {len(f)} → {np.mean([bat(c, lg, f, s)[0] for s in T.S3]):.3f}")
        P(f"| {'xoá' if c else 'ghép'} | {lg} | {nmoc} | {g0:.3f} | {ka} | {'; '.join(cl)} |")

open(os.path.join(T.CD, "bang.md"), "w").write("\n".join(out) + "\n"); pickle.dump(TAB, open(os.path.join(T.CD, "tab.pkl"), "wb"))
print("\n".join(out))
