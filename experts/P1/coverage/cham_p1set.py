"""Chấm ứng viên K1 trên T1.x CỦA P1 (`data_labels/v6/k1axes/p1_v1`, 3 060 tệp từ 12 gốc vi + 12 gốc en) — thước thứ hai cho dev (NHAT_KY 2.43 bước 2).
Cùng bộ chạy / chấm `v6.coverage.k1_axes` (qua k1_axes_p1.install), cùng ONLY như cham_chung. Không sửa vaudit/k1.py.

  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/cham_p1set.py run <uv>      (K1_GPU=1: GPU như cham_chung)
  .venv/Scripts/python.exe experts/P1/coverage/cham_p1set.py tom <uv>             (so với goc trên cùng bộ)
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cham_chung as CC  # noqa: E402
import theo_hang as TH  # noqa: E402

RES = CC.RES


def run(uv: str) -> None:
    import k1_axes_p1 as P
    p = os.path.join(RES, f"k1_axes_p1set_{uv}.json")
    if os.path.exists(p):
        raise SystemExit(f"Đã có {p}; không ghi đè")
    P.install()
    CC.chuan_bi(uv)
    P.K.run(only=CC.ONLY, tag=f"p1set_{uv}")


def hang(ca: str) -> str:
    try:
        return TH.hang_cua(ca)
    except KeyError:
        return "khác: " + ca.split(".")[0]


def tom(uv: str) -> None:
    L = lambda t: {r["file"]: r for r in json.load(open(os.path.join(RES, f"k1_axes_p1set_{t}.json"), encoding="utf-8"))}  # noqa: E731
    a, b = L("goc"), L(uv)
    assert set(a) == set(b), (len(a), len(b))
    n, ka, kb = collections.Counter(), collections.Counter(), collections.Counter()
    for f in a:
        h = hang(a[f]["ca"])
        n[h] += 1
        ka[h] += a[f]["ok"]
        kb[h] += b[f]["ok"]
    out = [f"# T1.x của P1: {uv} so với goc ({len(a)} tệp)", "", f"| hàng | n | goc đúng | {uv} đúng |", "|---|---|---|---|"]
    out += [f"| {h} | {n[h]} | {ka[h]} | {kb[h]} |" for h in sorted(n)]
    out += [f"| **tổng** | {sum(n.values())} | {sum(ka.values())} | {sum(kb.values())} |", "",
            "Đúng → sai: " + ", ".join(sorted(f for f in a if a[f]["ok"] and not b[f]["ok"])),
            f"Sai → đúng: {sum(1 for f in a if not a[f]['ok'] and b[f]['ok'])}"]
    open(os.path.join(RES, f"CHAM_P1SET_{uv}.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "tom": tom}[sys.argv[1]](sys.argv[2])
