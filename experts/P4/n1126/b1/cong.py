# -*- coding: utf-8 -*-
"""B1 — cong DAT TRUOC (lanes/P4/moi_1116/BAO_B1.md, viet 26/11 truoc khi co so; ban sao cong B4V, S1 nang len +0,02).
  sang : sang loc seed 0 (W6B1BE vs W6B2BE, cung cau truc 1 seed LoRA cho ca 3 nen) -> cache/n1126_b1/{QUA_SANG|TRUOT_SANG}
  nat  : muc 1-4 (W6B1M3 vs W6B2M3 = ung vien, thuoc cuoi 3 nen) -> {QUA_NAT|TRUOT_NAT}
  tt   : muc 5-8 (bo thuc te nen vft4v, tt_rows_w6b1m3 vs tt_rows_w6b2m3) -> {QUA|TRUOT}"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1126_b1"); TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
VONG = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong"); S3 = ("vft4v", "vft4vs1", "vft4vs2")
O = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]


def ghi(md, L, qua, ten):
    os.makedirs(CD, exist_ok=True)
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    for f in (f"QUA{ten}", f"TRUOT{ten}"):
        p = os.path.join(CD, f)
        if os.path.exists(p):
            os.remove(p)
    open(os.path.join(CD, f"{'QUA' if qua else 'TRUOT'}{ten}"), "w").write("\n".join(L))


def R(nm):
    return {s: json.load(open(os.path.join(TC, f"cuoi_gt_{nm}_{s}_ns005.json"))) for s in S3}


def m(r, lg, k):
    return float(np.mean([r[s][lg][k] for s in S3]))


def vu(r, lg):
    return sum(r[s][lg]["vg"] + r[s][lg]["v03"] for s in S3)


def bao_them(a, b):
    return (f"- (báo thêm) Δ 7b en {m(b, 'en', '7b') - m(a, 'en', '7b'):+.4f}; 10x vi {m(b, 'vi', '10x') - m(a, 'vi', '10x'):+.4f} ({m(b, 'vi', '10x'):.4f}); "
            f"10x en {m(b, 'en', '10x') - m(a, 'en', '10x'):+.4f}; 10g vi {m(b, 'vi', '10g') - m(a, 'vi', '10g'):+.4f}; Req 4 vi " + " / ".join(f"{b[s]['vi']['4']}" for s in S3))


def sang(a) -> None:
    A, B = R("p4_w6b2be"), R("p4_w6b1be")
    ok = [("S1. 7b vi TB ≥ W6B2BE + 0,02 VÀ 7b en ≥ W6B2BE − 0,01", m(B, "vi", "7b") - m(A, "vi", "7b") >= 0.02 and m(B, "en", "7b") - m(A, "en", "7b") >= -0.01,
           f"{m(A, 'vi', '7b'):.4f} → {m(B, 'vi', '7b'):.4f}; theo nền " + " / ".join(f"{B[s]['vi']['7b'] - A[s]['vi']['7b']:+.3f}" for s in S3)),
          ("S2. 7a vi ≥ −0,005 VÀ vu oan vi (vg + v03, tổng 3 nền) ≤ +1", m(B, "vi", "7a") - m(A, "vi", "7a") >= -0.005 and vu(B, "vi") - vu(A, "vi") <= 1,
           f"7a vi {m(B, 'vi', '7a') - m(A, 'vi', '7a'):+.4f}; vu oan vi {vu(A, 'vi')} → {vu(B, 'vi')}")]
    qua = all(o for _, o, _ in ok)
    L = ["", "**Sàng lọc B1 seed 0 (đặt trước, BAO_B1.md): W6B1BE − W6B2BE** (cùng 1 seed LoRA cho cả 3 nền)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + [bao_them(A, B), "", f"⇒ **sàng lọc: {'QUA → học seed 1, 2' if qua else 'TRƯỢT → dừng'}**", ""]
    ghi(a.md, L, qua, "_SANG")


def nat(a) -> None:
    A, B = R("p4_w6b2m3"), R("p4_w6b1m3")
    d7 = [B[s]["vi"]["7b"] - A[s]["vi"]["7b"] for s in S3]
    ok = [("1. 7b vi TB ≥ ứng viên + 0,02 VÀ dương ≥ 2/3 nền", m(B, "vi", "7b") - m(A, "vi", "7b") >= 0.02 and sum(x > 0 for x in d7) >= 2,
           f"{m(A, 'vi', '7b'):.4f} → {m(B, 'vi', '7b'):.4f}; theo nền " + " / ".join(f"{x:+.3f}" for x in d7)),
          ("2. 7b en TB ≥ 0,65 VÀ ≥ ứng viên − 0,01", m(B, "en", "7b") >= 0.65 and m(B, "en", "7b") - m(A, "en", "7b") >= -0.01,
           f"{m(A, 'en', '7b'):.4f} → {m(B, 'en', '7b'):.4f}"),
          ("3. 7a vi / en, 10g vi, 11g vi / en ≥ −0,005", min(m(B, lg, k) - m(A, lg, k) for lg, k in (("vi", "7a"), ("en", "7a"), ("vi", "10g"), ("vi", "11g"), ("en", "11g"))) >= -0.005,
           ", ".join(f"{k} {lg} {m(B, lg, k) - m(A, lg, k):+.4f}" for lg, k in (("vi", "7a"), ("en", "7a"), ("vi", "10g"), ("vi", "11g"), ("en", "11g")))),
          ("4. vu oan vi / en (vg + v03, tổng 3 nền) ≤ +1", all(vu(B, lg) - vu(A, lg) <= 1 for lg in ("vi", "en")),
           ", ".join(f"{lg} {vu(A, lg)} → {vu(B, lg)}" for lg in ("vi", "en")))]
    qua = all(o for _, o, _ in ok)
    L = ["", "**Cổng natvi B1 (đặt trước, BAO_B1.md): W6B1M3 − W6B2M3 (ứng viên)**", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + [bao_them(A, B), "", f"⇒ **B1 natvi: {'QUA' if qua else 'TRƯỢT'}**", ""]
    ghi(a.md, L, qua, "_NAT")


def tt(a) -> None:
    R0 = json.load(open(os.path.join(VONG, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(VONG, "tt_rows_w6b1m3.json")))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]

    def cell(k, j):
        return (R1[k][j], R0[k][j]) if (R0[k][j] and R1[k][j] and R0[k][j][1]) else None
    ngoai_vi = [k for k in keys if (k.startswith("p4_that_ngoai_") or k.startswith("p4_tepdai_dev_vi")) and cell(k, 3)]
    tang_bo = [f"{k.split('|')[0]} {cell(k, 3)[1][0]} → {cell(k, 3)[0][0]}" for k in ngoai_vi if cell(k, 3)[0][0] - cell(k, 3)[1][0] > 1]
    s0 = sum(cell(k, 3)[1][0] for k in ngoai_vi); s1 = sum(cell(k, 3)[0][0] for k in ngoai_vi)
    cl, ic = cell("p4_catlang_B|FBGE_FTBE", 7), cell("p4_that_ngoai_icsi|FBGE_FTBE", 7)
    gop = {}
    for j, nm in enumerate(O):
        a0 = a1 = n = 0
        for k in keys:
            c = cell(k, j)
            if c:
                (x1, _), (x0, nn) = c; a0 += x0; a1 += x1; n += nn
        gop[nm] = (a0, a1, n)
    vu_ok = all(gop[f"{lg} vu oan"][2] and (gop[f"{lg} vu oan"][1] - gop[f"{lg} vu oan"][0]) / gop[f"{lg} vu oan"][2] <= 0.01 for lg in ("vi", "en"))
    tut = []
    for k in keys:
        for j, nm in enumerate(O):
            c = cell(k, j)
            if c and "vu oan" not in nm:
                (x1, n1), (x0, n0) = c
                if x1 / n1 - x0 / n0 < -0.02 and x1 - x0 < -1:
                    tut.append(f"{k.split('|')[0]} {nm}: {x0}/{n0} → {x1}/{n1}")
    ok = [("5. vu oan tệp thật vi ngoài miền (that_ngoai vi + tepdai_dev_vi): tổng không tăng VÀ không bộ nào tăng > 1 tệp", s1 <= s0 and not tang_bo,
           f"tổng {s0} → {s1}" + (f"; bộ tăng: {', '.join(tang_bo)}" if tang_bo else "")),
          ("6. catlang_B en, ICSI en vu oan ≤ mốc + 1", bool(cl and ic) and cl[0][0] - cl[1][0] <= 1 and ic[0][0] - ic[1][0] <= 1,
           f"catlang_B {cl[1][0]} → {cl[0][0]}; ICSI {ic[1][0]} → {ic[0][0]}" if cl and ic else "thiếu ô"),
          ("7. gộp: vu oan mỗi ngôn ngữ tăng ≤ 1 điểm % VÀ xoá vi gộp không giảm", vu_ok and gop["vi xoa"][1] >= gop["vi xoa"][0],
           "; ".join(f"{nm} {gop[nm][0]}/{gop[nm][2]} → {gop[nm][1]}/{gop[nm][2]}" for nm in ("vi vu oan", "en vu oan", "vi xoa", "en xoa"))),
          ("8. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut))]
    qua = all(o for _, o, _ in ok) and os.path.exists(os.path.join(CD, "QUA_NAT"))
    L = ["", "**Cổng thực tế B1 (đặt trước, BAO_B1.md): FBGE_FTBE cột xoá _w6b1m3 − _w6b2m3 (ứng viên)** (nền vft4v, bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **B1 (natvi + thực tế): {'QUA — đề nghị Long nhận' if qua else 'TRƯỢT'}**", ""]
    ghi(a.md, L, qua, "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sang", "nat", "tt"]); ap.add_argument("--md", required=True); a = ap.parse_args()
    {"sang": sang, "nat": nat, "tt": tt}[a.cmd](a)
