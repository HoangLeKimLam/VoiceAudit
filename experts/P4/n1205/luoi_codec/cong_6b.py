# -*- coding: utf-8 -*-
"""Cong 6b MOI (CONTEXT #480, P4 tu dat, ap cho moi ung vien tu 05/12 18:45): so tt_rows ung vien voi tt_rows NEN cham cung manifest + cung duong cham.
  (i)  vu oan moi ngon ngu (gop cac o FBGE_FTBE co ca hai) tang <= 1 diem %;
  (ii) khong bo thuc te nao co >= 3 tep that bi bao THEM so nen (moi ngon ngu; tt_rows chi co SO DEM -> dung hieu so dem, = can duoi so tep them).
O = dong cuoi tt_bang ghi cho (bo, ban) = dong fold 1-4 (p4_dieukien_kenh: theo dieu kien), nhu dm_tt.py cong.
  python cong_6b.py --nen A.json --ra B.json [--md M]"""
import argparse
import collections
import json

O_ = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]


def cong(R0: dict, R1: dict) -> tuple:
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]; gop, bo3 = {}, []
    for j, lg in ((3, "vi"), (7, "en")):
        a0 = a1 = n = 0
        for k in keys:
            c0, c1 = R0[k][j], R1[k][j]
            if c0 and c1 and c0[1]:
                a0 += c0[0]; a1 += c1[0]; n += c0[1]
                if c1[0] - c0[0] >= 3:
                    bo3.append(f"{k.split('|')[0]} {lg}: {c0[0]}/{c0[1]} → {c1[0]}/{c1[1]}")
        gop[lg] = (a0, a1, n)
    ok1 = all(n == 0 or (a1 - a0) / n <= 0.01 for a0, a1, n in gop.values())
    return ok1, not bo3, gop, bo3


def them_tep(C0: dict, C1: dict) -> tuple:
    """bat_<T>.json (du.py tt): {bo|id: {bo, lang, fold, bao}} -> tep bao o C1 ma KHONG bao o C0, theo (bo, lang); cung luat dem tt_rows (fold >= 1 hoac bo dieu kien)."""
    tinh = lambda c: c["fold"] >= 1 or c["bo"].startswith("p4_dieukien_kenh")  # noqa: E731
    them = collections.Counter((c["bo"], c["lang"]) for k, c in C1.items() if tinh(c) and c["bao"] and not C0.get(k, {}).get("bao"))
    bot = collections.Counter((c["bo"], c["lang"]) for k, c in C0.items() if tinh(c) and c["bao"] and not C1.get(k, {}).get("bao"))
    return them, bot


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--nen", required=True); ap.add_argument("--ra", required=True); ap.add_argument("--md")
    ap.add_argument("--bat0"); ap.add_argument("--bat1")
    a = ap.parse_args(); ok1, ok2, gop, bo3 = cong(json.load(open(a.nen)), json.load(open(a.ra)))
    if a.bat0 and a.bat1:                                                  # co danh sach tep: (ii) dem dung so tep THEM (khong phai hieu so dem)
        them, bot = them_tep(json.load(open(a.bat0)), json.load(open(a.bat1)))
        bo3 = [f"{b} {lg}: +{n} tệp (bớt {bot.get((b, lg), 0)})" for (b, lg), n in sorted(them.items()) if n >= 3]; ok2 = not bo3
        info = ("tệp thật bị báo THÊM theo (bộ, ngôn ngữ), đếm từng tệp: " + (", ".join(f"{b} {lg} +{n}" for (b, lg), n in sorted(them.items())) or "không") + "; bớt: "
                + (", ".join(f"{b} {lg} −{n}" for (b, lg), n in sorted(bot.items())) or "không"))
    else:
        info = "(ii) theo hiệu số đếm tt_rows (không có danh sách tệp)"
    L = ["", f"**Cổng 6b MỚI (#480): {a.ra} so {a.nen}**", "", info, "",
         f"- 6b(i) vu oan mỗi ngôn ngữ tăng ≤ 1 điểm %: " + "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]} ({(v[1] - v[0]) / max(v[2], 1):+.2%})" for lg, v in gop.items()) + f" {'✅' if ok1 else '❌'}",
         f"- 6b(ii) không bộ nào ≥ 3 tệp thật bị báo thêm: {len(bo3)} bộ" + "".join(f"\n  - {x}" for x in bo3) + f" {'✅' if ok2 else '❌'}",
         "", f"⇒ **6b mới: {'ĐẠT' if ok1 and ok2 else 'TRƯỢT'}**", ""]
    print("\n".join(L))
    if a.md:
        open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n")
