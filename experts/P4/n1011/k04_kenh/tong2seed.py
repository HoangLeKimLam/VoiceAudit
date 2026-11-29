# -*- coding: utf-8 -*-
"""k04_kenh: bang TRUNG BINH 2 seed — (vft4v + vft4vs1) / 2 so voi (k04vk + k04vks1) / 2.
  python experts/P4/n1011/k04_kenh/tong2seed.py <thu_muc_bao>   (bao_<ban>_<f03>.txt = dong (b) / (b1) cua bao_3_dong[_en]) -> markdown ra stdout
  python experts/P4/n1011/k04_kenh/tong2seed.py selftest"""
from __future__ import annotations

import os
import re
import sys

DK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "dem")
CAP = {"nen": ("vft4v", "vft4vs1"), "k04": ("k04vk", "k04vks1")}
FR = ("0.002", "0.004", "0.01")


def hai_so_cuoi(line: str) -> tuple[float, float]:
    """(7a, 7b) = hai so cuoi cua dong bang (ham thuan)."""
    v = [float(x) for x in re.findall(r"(?<![\d/])\d+\.\d+(?![\d%])", line.split("|", 3)[-1])]
    return v[-2], v[-1]


def nhan(cell: str) -> float | None:
    m = re.search(r"×(\d+\.\d+)", cell)
    return float(m.group(1)) if m else None


def bang_dk(ban: str, bo: str) -> dict:
    p = os.path.join(DK, f"DIEU_KIEN_{ban}_{bo}.md")
    out = {}
    if os.path.exists(p):
        for l in open(p, encoding="utf-8"):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            if l.startswith("| ") and len(c) == 9 and c[0] not in ("cond", "---"):
                out.setdefault(c[0], [nhan(x) for x in c[1:]])
    return out


def tb(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def main(d: str) -> None:
    L = ["## Trung bình 2 seed — nền (vft4v + vft4vs1) vs k04 (k04vk + k04vks1)", "",
         "| f03 | dòng | 7a nền | 7a k04 | Δ | 7b nền | 7b k04 | Δ |", "|---|---|---|---|---|---|---|---|"]
    for fr in FR:
        for kind in ("(b)", "(b1)"):
            r = {}
            for arm, bans in CAP.items():
                v = []
                for b in bans:
                    p = os.path.join(d, f"bao_{b}_{fr}.txt")
                    ls = [l for l in open(p, encoding="utf-8")] if os.path.exists(p) else []
                    ls = [l for l in ls if l.startswith(f"| {kind}")]
                    if ls:
                        v.append(hai_so_cuoi(ls[0]))
                r[arm] = (tb([x[0] for x in v]), tb([x[1] for x in v]), len(v))
            n, k = r["nen"], r["k04"]
            f = lambda x: "—" if x is None else f"{x:.3f}"                       # noqa: E731
            dd = lambda a, b: "—" if a is None or b is None else f"{b - a:+.3f}"   # noqa: E731
            L.append(f"| {fr} | {kind} {'vi' if kind == '(b)' else 'en'} (n seed {n[2]}/{k[2]}) | {f(n[0])} | {f(k[0])} | {dd(n[0], k[0])} | {f(n[1])} | {f(k[1])} | {dd(n[1], k[1])} |")
    cols = ("vi thay", "vi chèn", "vi xoá", "en thay", "en chèn", "en xoá")
    for bo, conds in (("p4_dieukien_kenh", ("app_zalo_tin_nhan", "app_goi_ghi_lai", "app_volte_ghi_cuoc_goi", "app_whatsapp_telegram", "amrwb_12")),
                      ("p4_dieukien", ("vang03", "vang06", "on10", "mp3_32"))):
        B = {arm: [bang_dk(b, bo) for b in bans] for arm, bans in CAP.items()}
        L += ["", f"### T4.5 {bo} — × gốc, trung bình 2 seed (nền → k04)", "", "| cond | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for c in conds:
            cells = []
            for j in (0, 1, 2, 4, 5, 6):                                 # bo cot vu oan
                a = tb([t[c][j] for t in B["nen"] if c in t]); b = tb([t[c][j] for t in B["k04"] if c in t])
                cells.append("—" if a is None or b is None else f"{a:.2f} → **{b:.2f}**{'' if b >= 0.6 else '!'}")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
    print("\n".join(L))


def selftest() -> None:
    a, b = hai_so_cuoi("| (b) không VSS | 6/570 = 1.1 % | 3 | 3 | 0.547 | 0.462 | 0.974 | 0.054 | 0.698 | 0.347 |")
    assert (a, b) == (0.698, 0.347), (a, b)
    a, b = hai_so_cuoi("| (b1) giữ ngưỡng (a), tách vu oan | thô 0/53 = 0.0 % · đã xử lý 8/607 = 1.3 % | 0.651 | 0.593 | 0.988 | 0.032 | 0.853 | 0.368 |")
    assert (a, b) == (0.853, 0.368), (a, b)
    assert nhan("26/120=22% ×0.42!") == 0.42 and nhan("62/120=52%") is None
    t = bang_dk("vft4v", "p4_dieukien_kenh")
    assert t and t["app_zalo_tin_nhan"][0] == 0.42 and t["app_zalo_tin_nhan"][6] == 0.21, t.get("app_zalo_tin_nhan")
    print("tong2seed selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main(sys.argv[1])
