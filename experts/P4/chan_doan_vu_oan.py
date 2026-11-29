# -*- coding: utf-8 -*-
"""P4 - CHAN DOAN VU OAN cua kenh ghep / xoa tren tep THAT natvi / naten (OOF fuse1, ngan sach --f03).

Hoi: vi sao vu oan vi cua (ghep + xoa) ~ 4 % trong khi ngan sach 0,5 % moi kenh (CHUNG §1.4)?
Lam: dung dung Ctx9 nhu ghep_thu (nguong = phan vi tep that cung ngon ngu, fold KHAC), roi tach vu oan theo
ngon ngu x fold x nguon x kieu tep x kenh, va so nguong fold-khac voi nguong "trong fold" (phan vi cua chinh fold do).
  python -m experts.P4.chan_doan_vu_oan [--f03 0.005] [--bound fuse1]   -> .tmp_v6/results/p4_chan_doan_vu_oan.md
  python -m experts.P4.chan_doan_vu_oan selftest"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

RES = os.path.join(BASE, ".tmp_v6", "results")


def rate_table(keys: list, hit: list) -> dict:
    """{khoa: (so tep bi bao, so tep)} tu hai danh sach song song (ham thuan)."""
    out = defaultdict(lambda: [0, 0])
    for k, h in zip(keys, hit):
        out[k][0] += int(h)
        out[k][1] += 1
    return {k: tuple(v) for k, v in out.items()}


def md_table(title: str, cols: list, tab: dict, min_n: int = 1) -> list:
    L = ["", f"## {title}", "", "| " + " | ".join(cols) + " | bao / n | % |", "|" + "---|" * (len(cols) + 2)]
    for k in sorted(tab, key=lambda k: (k if isinstance(k, tuple) else (k,))):
        b, n = tab[k]
        if n >= min_n:
            kk = k if isinstance(k, tuple) else (k,)
            L.append("| " + " | ".join(str(x) for x in kk) + f" | {b} / {n} | {100 * b / n:.1f} |")
    return L


def main() -> None:
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound", default="fuse1")
    ap.add_argument("--f03", type=float, default=0.005)
    ap.add_argument("--out", default="p4_chan_doan_vu_oan")
    a = ap.parse_args()
    ctx = F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS)
    r3 = ctx.rows03(a.f03)                       # dong 03 cua rieng kenh ghep / xoa (truoc khi gop voi kenh khac)
    th = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, a.f03) for c in (0, 1)]
    real = [i for i in ctx.real]
    src = lambda i: str(ctx.items[i]["meta"].get("source"))                             # noqa: E731
    ch = lambda i: {("ghep" if r["via"] == "ranh_gioi_ghep" else "xoa") for r in r3[i]}  # noqa: E731
    hit_any = [bool(r3[i]) for i in real]
    L = [f"# P4 chan doan vu oan kenh ghep / xoa - OOF `{a.bound}`, f03 = {a.f03}", "",
         f"Tep that (goc, natvi + naten, dung lam nguong): {len(real)}. Vu oan = tep that co >= 1 dong 03 tu kenh ghep / xoa (decode_file)."]
    L += md_table("Theo ngon ngu x kenh", ["lang", "kenh"], {**rate_table([(ctx.lang[i], "ghep") for i in real], ["ghep" in ch(i) for i in real]),
                                                             **rate_table([(ctx.lang[i], "xoa") for i in real], ["xoa" in ch(i) for i in real]),
                                                             **rate_table([(ctx.lang[i], "hop") for i in real], hit_any)})
    L += md_table("Theo ngon ngu x fold (hop ghep + xoa)", ["lang", "fold"], rate_table([(ctx.lang[i], ctx.fold[i]) for i in real], hit_any))
    L += md_table("Theo ngon ngu x nguon", ["lang", "nguon"], rate_table([(ctx.lang[i], src(i)) for i in real], hit_any))
    L += md_table("Theo ngon ngu x kieu tep", ["lang", "kieu"], rate_table([(ctx.lang[i], ctx.items[i]["kind"]) for i in real], hit_any))
    L += md_table("Theo ngon ngu x fold x nguon", ["lang", "fold", "nguon"], rate_table([(ctx.lang[i], ctx.fold[i], src(i)) for i in real], hit_any), 5)
    # nguong fold-khac vs nguong neu dat trong chinh fold: lech lon = phan bo diem tep that khac nhau giua cac fold
    L += ["", "## Nguong fold-khac vs phan vi trong fold (ghep / xoa)", "", "| lang | fold | n | nguong ghep | trong fold | nguong xoa | trong fold |", "|---|---|---|---|---|---|---|"]
    for lg in sorted({ctx.lang[i] for i in real}):
        for f in range(5):
            ins = [i for i in real if ctx.lang[i] == lg and ctx.fold[i] == f]
            if not ins:
                continue
            q = [float(np.quantile([ctx.mb[i][c] for i in ins], 1 - a.f03)) for c in (0, 1)]
            L.append(f"| {lg} | {f} | {len(ins)} | {th[0][(lg, f)]:.3f} | {q[0]:.3f} | {th[1][(lg, f)]:.3f} | {q[1]:.3f} |")
    # tep that bi bao: dinh o dau, cao bao nhieu
    L += ["", "## Tep that bi bao (vi), sap theo bien vuot nguong", "", "| id | nguon | kieu | fold | kenh | moc (s) | dai (s) | bien |", "|---|---|---|---|---|---|---|---|"]
    bad = sorted(((r["margin"], i, r) for i in real if ctx.lang[i] == "vi" for r in r3[i]), key=lambda x: -x[0])
    for m, i, r in bad[:60]:
        L.append(f"| {i} | {src(i)} | {ctx.items[i]['kind']} | {ctx.fold[i]} | {'ghep' if r['via'] == 'ranh_gioi_ghep' else 'xoa'} | "
                 f"{(r['start'] + r['end']) / 2:.2f} | {len(ctx.PB[i]) * 0.02:.1f} | {m:.3f} |")
    # DU_LIEU §7: so tieng Viet bao ca khi co va khi bo VSS (bo ca khoi tap nguong lan tap cham)
    from v6.natural import req_check as RC
    L += ["", f"## Co / bo VSS (bo khoi ca nguong lan cham) - ngan sach {a.f03} moi kenh 03, kenh khac nhu ngansach3", "",
          "| bo | VSS | n tep | Req 1 | Req 2 | Req 4 | 7a | 7b | vu oan dong 03 tren tep that |", "|---|---|---|---|---|---|---|---|---|"]
    for lab, drop in (("co", ()), ("bo", ("vss",))):
        c2 = ctx if not drop else F9.Ctx9(a.bound, a.bound, "h2", F.NAT_SETS, drop_real_src=drop)
        ids = [i for i in c2.ids if src(i) not in drop]
        recs = c2.records(a.f03, 0.005, 0.0025, 0.0, ids=ids)
        for s in F.NAT_SETS:
            rs = [r for r in recs if r["set"] == s]
            m = RC.metrics(rs)
            re = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
            fa = sum(any(x["level2"] == "03_ghep_giong_that" for x in r["rows"]) for r in re)
            L.append(f"| {s} | {lab} | {len(rs)} | {m.get('1', float('nan')):.3f} | {m.get('2', float('nan')):.3f} | {m.get('4', float('nan')):.3f} | "
                     f"{m.get('7a', float('nan')):.3f} | {m.get('7b', float('nan')):.3f} | {fa} / {len(re)} = {fa / max(len(re), 1):.3f} |")
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, f"{a.out}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))
    print("->", p)


def selftest() -> None:
    t = rate_table([("vi", 0), ("vi", 0), ("en", 1)], [True, False, True])
    assert t == {("vi", 0): (1, 2), ("en", 1): (1, 1)}
    L = md_table("x", ["lang", "fold"], t)
    assert "| vi | 0 | 1 / 2 | 50.0 |" in L and len(L) == 7
    print("chan_doan_vu_oan selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
