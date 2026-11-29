# -*- coding: utf-8 -*-
"""Kiem score.py tren 1 tep wav natvi ghep_thay goc + p6 tu fuse1 (khong pytest: assert thuan).
  .venv/bin/python -m experts.P4.verify_v1.tests.test_score"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
if BASE not in sys.path:
    sys.path.insert(0, BASE)


def main() -> None:
    from experts.P4 import common as C
    from experts.P4.verify_v1 import score as SC
    SC.selftest()
    items, f1 = C.items_nat(), C.fuse1()
    i = next(i for i in sorted(items) if items[i]["set"] == "v6natvi" and items[i]["kind"] == "ghep_thay" and items[i]["cfg"] == "goc" and items[i]["wav"] and i in f1)
    x, z, p6 = SC.load_wav(items[i]["wav"]), C.frames(i), f1[i].astype(np.float32)
    T = SC.n_frames(len(x))
    assert T == len(z), (T, len(z))                                    # cong thuc so khung khop khung XLS-R
    r = SC.score_file(items[i]["wav"], {"p6": p6, "z": z})
    assert set(r) == {"ghep", "xoa"} and all(v.shape == (T,) and v.dtype == np.float32 for v in r.values())
    assert all(((v >= 0) & (v <= 1)).all() for v in r.values())
    g, xj = C.joints2(items[i]["meta"])
    assert g and (r["ghep"] > 0).sum() <= 8 * 3 and (r["xoa"] > 0).sum() <= 8 * 3   # <= 8 dinh / kenh, moi dinh 3 khung
    tmax = (int(r["ghep"].argmax()) + 0.5) * C.DT
    dmin = min(abs(tmax - j) for j in g)
    print(f"tep {i}: T {T}, moc ghep that {g}, dinh ghep cao nhat {tmax:.2f} s (p {r['ghep'].max():.3f}, cach moc {dmin:.2f} s); xoa max {r['xoa'].max():.3f}")
    assert r["ghep"].max() > 0.5 and dmin <= 0.5                     # mo hinh cuoi da thay tep nay (in-sample): phai bat duoc
    # xac dinh: chay lai cho cung ket qua; ctx["x"] thay wav_path
    r2 = SC.score_file("khong_dung", {"x": x, "p6": p6, "z": z})
    assert all(np.array_equal(r[k], r2[k]) for k in r)
    # du phong khong p6: van ra dung dang
    r3 = SC.score_file(items[i]["wav"], {"z": z})
    assert all(r3[k].shape == (T,) for k in r3) and (r3["ghep"] > 0).any()
    print(f"  khong p6 (de cu tu z): ghep max {r3['ghep'].max():.3f}, xoa max {r3['xoa'].max():.3f}")
    # p6 ngan hon wav: tra du T, phan thua = 0
    r4 = SC.score_file("khong_dung", {"x": x, "p6": p6[:T // 2], "z": z})
    assert r4["ghep"].shape == (T,) and (r4["ghep"][T // 2:] == 0).all()
    # tep dai (> 30 s): cot xoa = p6 cot 1 qua anh xa phan vi, cot ghep van la kiem chung vien
    k = int(np.ceil(31 * SC.SR / len(x)))
    xl, zl, pl = np.tile(x, k), np.tile(z, (k, 1)), np.tile(p6, (k, 1))
    Tl = SC.n_frames(len(xl))
    r5 = SC.score_file("khong_dung", {"x": xl, "p6": pl, "z": zl, "lang": "vi"})
    xa, xb = SC.xoa_dai()["vi"][:2]
    n = min(Tl, len(pl))
    assert r5["xoa"].shape == (Tl,) and np.allclose(r5["xoa"][:n], np.interp(pl[:n, 1], xa, xb)) and (r5["ghep"] > 0).sum() <= 8 * 3
    print(f"  tep dai {Tl * C.DT:.0f} s: xoa = fuse1 anh xa (max {r5['xoa'].max():.3f}), ghep max {r5['ghep'].max():.3f}")
    print("test_score DAT")


if __name__ == "__main__":
    main()
