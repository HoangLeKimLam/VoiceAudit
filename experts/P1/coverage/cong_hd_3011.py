# -*- coding: utf-8 -*-
"""Cổng HĐ (NHAT_KY 2.73): mỗi hàng Constraint là một bộ dò; chấm BẮT trên tệp dương của nó và BÁO OAN trên mọi tệp âm của thước.
Lỗi tính cho hàng GÂY RA nó (như 2.27), không cho hàng của ca. Chỉ đọc RES/k1_axes_q3011p1set_<uv>.json.
  Đạt HĐ: mỗi ca dương bắt ≥ 90 % · gộp dương Wilson cận dưới ≥ 80 % · chặn oan ≤ 2 % · cảnh báo oan ≤ 5 %.
  python cong_hd_3011.py <uv> [uv ...]      → RES/CONG_HD_3011.md (báo kèm cổng T và cổng 100 % ở cong_thongke_3011.py)
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dem_lai12_3011 as D  # noqa: E402
from cham_chung import RES  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402

W2R = {"nén mạnh": "Tốc độ bit nén", "tiếng ồn cao": "SNR ≥ 10 dB", "cắt đỉnh": "Cắt đỉnh", "có đoạn mất tín hiệu": "Mất tín hiệu",
       "phòng vang": "Phòng RT60 ≤ 1,0 s", "kiểu nói ngoài phạm vi": "Kiểu nói", "ngôn ngữ khác": "Ngôn ngữ",
       "nhiều người nói": "Số người nói ≤ 4", "nói chồng": "Nói chồng ≤ 10 %"}
R2R = {"không đọc được tệp": "Định dạng / mã hoá", "độ sâu bit dưới 16": "Độ sâu bit ≥ 16", "tần số quá thấp": "Tần số lấy mẫu ≥ 16 kHz",
       "độ dài ngoài 3 giây – 10 phút": "Độ dài 3 s – 10 phút", "quá 2 kênh": "Số kênh / hai kênh",
       "hai kênh là hai nguồn riêng — gửi bản một kênh": "Số kênh / hai kênh", "băng hẹp": "Dải tần thực ≥ 6 kHz",
       "quá nhỏ": "Âm lượng ≥ −40 dBFS", "cắt đỉnh nặng": "Cắt đỉnh", "ồn quá": "SNR ≥ 10 dB", "nền che tiếng nói": "Nền ≤ 10 %",
       "quá ít tiếng nói": "Lượng tiếng nói ≥ 2 s và ≥ 30 %", "không phải ghi âm lời nói": "Loại âm thanh", "quá 4 người nói": "Số người nói ≤ 4"}
HANG = sorted(set(W2R.values()) | set(R2R.values()))


def _ly_do(r: dict) -> set:
    """Các hàng có lý do 04 trong kết quả K1 (lý do in trong ngoặc “…”)."""
    return {h for t, h in R2R.items() if any(f"“{t}”" in s for s in r.get("reasons", []))}


def _canh_bao(ws) -> set:
    return {W2R[w] for w in ws if w in W2R}


def _ly_do_mong(exp: dict) -> set:
    x = exp.get("reason")
    return {R2R[t] for t in ((x,) if isinstance(x, str) else tuple(x or ())) if t in R2R}


def vai(r: dict, h: str) -> tuple:
    """(dương, âm cho chặn oan, âm cho cảnh báo oan) của tệp r với hàng h. Không thuộc cái nào = không chắc."""
    e = r["exp"]
    dec = set(e["dec"])
    lr = h in _ly_do_mong(e)
    duong = h in _canh_bao(e["must"]) or (lr and dec == {"04"})
    am04 = not duong and h in R2R.values() and not lr
    amcb = not duong and h in _canh_bao(e["must_not"])
    return duong, am04, amcb


def phat(r: dict, h: str) -> tuple:
    """(chặn 04 vì h, cảnh báo h)."""
    return r["decision"] == "04" and h in _ly_do(r), h in _canh_bao(r.get("warnings", []))


def bat(r: dict, h: str, p1: bool) -> bool | None:
    """Tệp dương: True / False; None nếu bị HÀNG KHÁC chặn 04 (không tính cho h)."""
    c04, cb = phat(r, h)
    if r["decision"] == "04" and not c04:
        return None
    if set(r["exp"]["dec"]) == {"04"}:
        return c04
    if not cb or c04:
        return False
    if h == "Mất tín hiệu" and r["exp"].get("drop"):
        t0, t1, tol = r["exp"]["drop"]
        s = tol + (D.khung(r["file"]) if p1 else 0.0) + 1e-9
        return any(abs(a - t0) <= s and abs(b - t1) <= s for a, b in D.moc(r))
    return True


def cham(rows: list, h: str) -> dict:
    ca_b, ca_n = collections.Counter(), collections.Counter()
    oan04 = oancb = n04 = ncb = kc = b_p1 = 0
    for r in rows:
        duong, am04, amcb = vai(r, h)
        c04, cb = phat(r, h)
        if duong:
            x = bat(r, h, False)
            if x is not None:
                ca_n[r["ca"]] += 1
                ca_b[r["ca"]] += x
                b_p1 += bool(bat(r, h, True))
            continue
        n04, oan04 = n04 + am04, oan04 + (am04 and c04)
        ncb, oancb = ncb + amcb, oancb + (amcb and cb)
        kc += not (am04 or amcb)
    k, n = sum(ca_b.values()), sum(ca_n.values())
    ty = {c: ca_b[c] / ca_n[c] for c in ca_n}
    dat = (bool(n) and all(v >= 0.9 for v in ty.values()) and wilson(k, n)[0] >= 0.8
           and oan04 <= 0.02 * max(n04, 1) and oancb <= 0.05 * max(ncb, 1))
    return {"k": k, "n": n, "k_p1": b_p1, "ca_min": min(ty, key=ty.get) if ty else "–", "ty_min": min(ty.values()) if ty else None,
            "oan04": oan04, "n04": n04, "oancb": oancb, "ncb": ncb, "khong_chac": kc, "dat": dat if n else None}


def bang(uvs: list) -> str:
    L = ["# Cổng HĐ trên T1.x P1 (NHAT_KY 2.73; đặt SAU khi đã thấy số cổng T và 100 % → luôn báo cả ba cổng)", ""]
    for uv in uvs:
        rows = json.load(open(os.path.join(RES, f"k1_axes_q3011p1set_{uv}.json"), encoding="utf-8"))
        L += [f"## {uv}", "", "| hàng | bắt k/n (P1 nếu khác) | Wilson cận dưới | ca bắt thấp nhất | chặn oan | cảnh báo oan | không chắc | HĐ |",
              "|---|---|---|---|---|---|---|---|"]
        for h in HANG:
            g = cham(rows, h)
            if not g["n"] and not g["oan04"] and not g["oancb"]:
                continue
            bk = f"{g['k']}/{g['n']}" + (f" ({g['k_p1']})" if g["k_p1"] != g["k"] else "")
            lo = f"{100 * wilson(g['k'], g['n'])[0]:.1f} %" if g["n"] else "–"
            mn = f"{g['ca_min']} {100 * g['ty_min']:.0f} %" if g["n"] else "–"
            hd = "–" if g["dat"] is None else ("ĐẠT" if g["dat"] else "trượt")
            o4 = f"{g['oan04']}/{g['n04']}" if g["n04"] else "–"
            oc = f"{g['oancb']}/{g['ncb']}" if g["ncb"] else "–"
            L.append(f"| {h} | {bk} | {lo} | {mn} | {o4} | {oc} | {g['khong_chac']} | {hd} |")
        L.append("")
    p = os.path.join(RES, "CONG_HD_3011.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


def selftest() -> None:
    e = {"dec": ["accept"], "reason": None, "must": ["nén mạnh"], "must_not": ["cắt đỉnh"]}
    r = {"ca": "bitrate.x", "file": "a.mp3", "decision": "canh_bao", "reasons": [], "warnings": ["nén mạnh"], "exp": e}
    assert vai(r, "Tốc độ bit nén")[0] and bat(r, "Tốc độ bit nén", False) is True
    assert vai(r, "Cắt đỉnh") == (False, True, True) and phat(r, "Cắt đỉnh") == (False, False)
    assert vai(r, "Nói chồng ≤ 10 %") == (False, False, False)          # cảnh báo không bị cấm → không chắc
    r2 = dict(r, decision="04", reasons=["04 vì “quá nhỏ”"], warnings=[])
    assert bat(r2, "Tốc độ bit nén", False) is None and phat(r2, "Âm lượng ≥ −40 dBFS") == (True, False)
    e3 = {"dec": ["04"], "reason": "quá nhỏ", "must": [], "must_not": []}
    assert vai(dict(r2, exp=e3), "Âm lượng ≥ −40 dBFS")[0] and bat(dict(r2, exp=e3), "Âm lượng ≥ −40 dBFS", False) is True
    assert cham([r2], "Âm lượng ≥ −40 dBFS")["oan04"] == 1
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        print(bang(sys.argv[1:]))
