"""Ứng viên M12 (NHAT_KY 2.44) + chạy chấm chung / so khớp CPU (2.43 bước 4) mà KHÔNG sửa ung_vien_k1.py / cham_chung.py (đang được làn khác import).
M12: chỉ tệp nén, dropouts = đoạn K1 ∪ đoạn thu_matth.chay; đoạn chồng nhau lấy mốc của chay.

  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/ung_vien_m12.py t1 <uv>     (K1_GPU=1; uv có thể chứa «M12», ví dụ C12+V4+S1+B2+B3+M12)
  .venv/Scripts/python.exe experts/P1/coverage/ung_vien_m12.py cpu <uv>             (tệp thật dev trên CPU → .tmp_v6/results/cpu_2811/)
  .venv/Scripts/python.exe experts/P1/coverage/ung_vien_m12.py khop <uv>            (so quyết định CPU với GPU)
  .venv/Scripts/python.exe experts/P1/coverage/ung_vien_m12.py so <uv_a> <uv_b>     (T1.x chấm chung: b so với a theo hàng)
  .venv/Scripts/python.exe experts/P1/coverage/ung_vien_m12.py selftest
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [HERE, ROOT]
import cham_chung as CC  # noqa: E402
import thu_matth as T  # noqa: E402
import ung_vien_k1 as U  # noqa: E402

_AP = U.ap


def hop(a: list, b: list) -> list:
    out = list(a)
    for x in b:
        j = [i for i, y in enumerate(out) if x[0] < y[1] and y[0] < x[1]]
        if j:
            out[j[0]] = x
        else:
            out.append(x)
    return sorted(out)


def ap(ten: str, k1, dev: str = "cpu"):
    phan = ten.split("+")
    if "M12" not in phan:
        return _AP(ten, k1, dev)
    con = "+".join(p for p in phan if p != "M12") or "goc"
    go1 = _AP(con, k1, dev)
    goc = k1.dropouts

    def dropouts(y, sp, lossy, win=0.03):
        a = goc(y, sp, lossy, win)
        return hop(a, T.chay(y, sp, win)) if lossy else a
    k1.dropouts = dropouts

    def go():
        k1.dropouts = goc
        go1()
    return go


U.ap = ap                                             # cham_chung.chuan_bi gọi ung_vien_k1.ap lúc chạy → dùng bản bọc này


def cpu(uv: str) -> None:
    assert os.environ.get("K1_GPU") != "1", "lệnh cpu: bỏ K1_GPU"
    CC.RES = os.path.join(CC.RES, "cpu_2811")
    os.makedirs(CC.RES, exist_ok=True)
    CC.that(uv)


def khop(uv: str) -> None:
    L = lambda p: {json.loads(x)["file"]: json.loads(x) for x in open(p, encoding="utf-8")}  # noqa: E731
    g = L(os.path.join(CC.RES, f"p1chung_that_{uv}.jsonl"))
    c = L(os.path.join(CC.RES, "cpu_2811", f"p1chung_that_{uv}.jsonl"))
    chung = sorted(set(g) & set(c))
    lech = [f for f in chung if g[f]["decision"] != c[f]["decision"]]
    lech_ly_do = [f for f in chung if sorted(g[f]["reasons"]) != sorted(c[f]["reasons"])]
    print(f"{uv}: {len(chung)} tệp chung (GPU {len(g)}, CPU {len(c)}); quyết định khớp {len(chung) - len(lech)}/{len(chung)}"
          f" = {100 * (len(chung) - len(lech)) / max(1, len(chung)):.1f} %; lý do 04 khác ở {len(lech_ly_do)} tệp")
    for f in lech_ly_do:
        print("  ", f, "GPU", g[f]["decision"], g[f]["reasons"], "| CPU", c[f]["decision"], c[f]["reasons"])


def so(a: str, b: str) -> None:
    import theo_hang as TH
    A, B = ({r["file"]: r for r in json.load(open(os.path.join(CC.RES, f"k1_axes_p1chung_{t}.json"), encoding="utf-8"))} for t in (a, b))
    assert set(A) == set(B)
    n, ka, kb = collections.Counter(), collections.Counter(), collections.Counter()
    for f in A:
        h = TH.hang_cua(A[f]["ca"])
        n[h] += 1
        ka[h] += A[f]["ok"]
        kb[h] += B[f]["ok"]
    out = [f"# Chấm chung T1.x nhóm: {b} so với {a}", "", f"| hàng | n | {a} | {b} |", "|---|---|---|---|"]
    out += [f"| {h} | {n[h]} | {ka[h]} | {kb[h]} |" for h in sorted(n)]
    out += [f"| **tổng** | {sum(n.values())} | {sum(ka.values())} | {sum(kb.values())} |", "",
            "Đúng → sai: " + ", ".join(sorted(f for f in A if A[f]["ok"] and not B[f]["ok"])),
            "Sai → đúng: " + ", ".join(sorted(f for f in A if not A[f]["ok"] and B[f]["ok"]))]
    open(os.path.join(CC.RES, f"SO_{a}__{b}.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


def selftest() -> None:
    assert hop([(1.0, 1.3)], [(0.95, 1.3), (5.0, 5.4)]) == [(0.95, 1.3), (5.0, 5.4)]
    assert hop([], []) == [] and hop([(2.0, 2.5)], []) == [(2.0, 2.5)]
    from vaudit import k1
    import numpy as np
    goc = k1.dropouts
    go = ap("M12", k1)
    rng = np.random.default_rng(0)
    y = (0.1 * rng.standard_normal(8 * k1.SR)).astype(np.float32)
    a, b = int(3.0 * k1.SR), int(3.3 * k1.SR)
    y[a:b] = 1e-3 * np.exp(-np.arange(b - a) / 1500) * rng.standard_normal(b - a)   # giống opus: ngân giảm dần, không về −90 dBFS ngay
    sp = np.ones(len(y) // int(0.03 * k1.SR), bool)
    r = k1.dropouts(y, sp, True)
    assert len(r) == 1 and abs(r[0][0] - 3.0) <= 0.01 and abs(r[0][1] - 3.3) <= 0.01, r
    assert k1.dropouts(y, sp, False) == goc(y, sp, False)                           # tệp không nén: đường gốc
    go()
    assert k1.dropouts.__name__ == "dropouts" and k1.dropouts.__module__ == "vaudit.k1"
    print("ung_vien_m12 selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    c = sys.argv[1]
    if c == "t1":
        CC.t1(sys.argv[2])
    elif c == "selftest":
        selftest()
    elif c == "so":
        so(sys.argv[2], sys.argv[3])
    else:
        {"cpu": cpu, "khop": khop}[c](sys.argv[2])
