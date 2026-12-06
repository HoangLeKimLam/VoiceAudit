# -*- coding: utf-8 -*-
"""Hàng 15 · T1.x mới CHƯA MỞ (luật chốt trước: NHAT_KY_P1 2.130). Y hệt k1_axes_p1, chỉ khác:
gốc = kênh fold 3–4 của p1_tunhien_v1 (0 kênh trùng p1_v1), seed 612, id p1k2, thư mục data_labels/v6/k1axes/p1_v2_15.

  .venv/Scripts/python.exe experts/P1/coverage/k1_axes_p1v2.py selftest   kiểm gốc, không ghi
  .venv/Scripts/python.exe experts/P1/coverage/k1_axes_p1v2.py build      dựng (k1_axes.build)
  .venv/Scripts/python.exe experts/P1/coverage/k1_axes_p1v2.py run        K1 thật đang cài (uv_3011 quet p1set k1moi15_p1v2)
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/k1_axes_p1v2.py m1   M1 (do15_doclap_0112.m1) trên tệp tinhieu.tiengnoi_*
  .venv/Scripts/python.exe experts/P1/coverage/k1_axes_p1v2.py cham       cổng HĐ mọi hàng + hàng 15 hai cách đếm → RES/CONG_HD_P1V2.md
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(ROOT, "data_labels", "v6", "k1axes", "p1_v2_15")
RES = os.path.join(ROOT, ".tmp_v6", "results")
KQ = lambda uv: os.path.join(RES, f"k1_axes_q3011p1v2_{uv}.json")      # noqa: E731
M1 = os.path.join(RES, "do15_p1v2_m1_0612.jsonl")
H15 = "Lượng tiếng nói ≥ 2 s và ≥ 30 %"


def _p():
    import k1_axes_p1 as P
    cu = P.GOC_JSON
    P.SEED, P.FOLD_TEST, P.ID_PREFIX = 612, True, "p1k2"
    P.OUT, P.GOC_JSON = OUT, os.path.join(OUT, "goc.json")
    return P, cu


def selftest() -> None:
    P, cu = _p()
    from cham_dieu_kien import fold                       # build_cond vào sys.path khi nạp k1_axes_p1
    b = P.pick()
    nguoi = {e["meta"]["person"] for e in b}
    assert len(b) == 24 and sum(e["meta"]["lang"] == "vi" for e in b) == 12, len(b)
    assert len(nguoi) == 24, "trùng kênh"
    assert all(fold(e["meta"]["person"]) >= 3 and e["meta"]["nen_a"] <= P.NEN_A_MAX for e in b)
    assert not nguoi & {e["meta"]["person"] for e in json.load(open(cu, encoding="utf-8"))}, "trùng kênh với p1_v1"
    assert all(e["id"].startswith("p1k2") and os.path.exists(e["wav"]) for e in b)
    assert P.pick() == b, "pick không tất định"
    print("selftest ĐẠT ·", len(b), "gốc fold 3–4:", ", ".join(f"{e['id']}={e['meta']['file']}" for e in b[:4]), "…")


def tiengnoi() -> list:
    """[(file, ca)] tệp tinhieu.tiengnoi_* của bộ (đọc cases.json, không cần kết quả K1)."""
    cj = json.load(open(os.path.join(OUT, "cases.json"), encoding="utf-8"))
    return sorted((m["file"], m["ca"]) for m in cj["files"] if m["ca"].startswith("tinhieu.tiengnoi_"))


def run(uvs: list) -> None:
    """Như uv_3011.quet p1set nhưng tag riêng q3011p1v2_<uv> (không trùng tag của p1_v1). k1moi = mã thật đang cài."""
    import uv_3011 as V
    import chay_ghep19_3011  # noqa: F401  đăng ký SPKgh2_* vào uv_3011._mot
    from v6.coverage import k1_axes as K
    k1 = V._chuan_bi()
    P, _ = _p()
    P.install()
    for uv in uvs:
        if os.path.exists(KQ(uv)):
            print("đã có", KQ(uv), "→ bỏ qua", flush=True)
            continue
        go = V.U.ap(uv, k1, V.DEV)
        try:
            K.run(only=V.CC.ONLY, tag=f"q3011p1v2_{uv}")
        finally:
            go()
        print("xong", uv, flush=True)


def cham(uv: str) -> None:
    import cong_hd_3011 as C
    import do15_doclap_0112 as D
    rows = json.load(open(KQ(uv), encoding="utf-8"))
    L = [f"# Cổng HĐ trên T1.x mới chưa mở `p1_v2_15` · K1 `{uv}` (luật NHAT_KY_P1 2.130)", "",
         "| hàng | bắt k/n | Wilson cận dưới | ca bắt thấp nhất | chặn oan | cảnh báo oan | không chắc | HĐ |", "|---|---|---|---|---|---|---|---|"]
    for h in C.HANG:
        g = C.cham(rows, h)
        if not g["n"] and not g["oan04"] and not g["oancb"]:
            continue
        lo = f"{100 * C.wilson(g['k'], g['n'])[0]:.1f} %" if g["n"] else "–"
        mn = f"{g['ca_min']} {100 * g['ty_min']:.0f} %" if g["n"] else "–"
        hd = "–" if g["dat"] is None else ("ĐẠT" if g["dat"] else "trượt")
        L.append(f"| {h} | {g['k']}/{g['n']} | {lo} | {mn} | {g['oan04']}/{g['n04']} | {g['oancb']}/{g['ncb']} | {g['khong_chac']} | {hd} |")
    if os.path.exists(M1):
        m = {r["file"]: r for r in map(json.loads, open(M1, encoding="utf-8"))}
        sai = {f for f, _ in tiengnoi() if f in m and C.vai(next(r for r in rows if r["file"] == f), H15)[0] and not D.it_loi(m[f])}
        thieu = [f for f, _ in tiengnoi() if f not in m]
        a, b = C.cham(rows, H15), C.cham([r for r in rows if r["file"] not in sai], H15)
        o = lambda x: f"{D.wilson(x['k'], x['n'])} · {x['ca_min']} {100 * x['ty_min']:.0f} % · chặn oan {x['oan04']}/{x['n04']} · **{'ĐẠT' if x['dat'] else 'TRƯỢT'}**"
        L += ["", f"## Hàng 15 hai cách đếm", "", f"- (i) nhãn dựng (chính): {o(a)}",
              f"- (ii′) chỉ dương M1 xác nhận «ít lời» ({len(sai)} dương dựng M1 không xác nhận bị bỏ): {o(b)}",
              f"- Tệp thiếu số đo M1: {len(thieu)}"]
    else:
        L += ["", "Chưa có số đo M1 → chỉ báo cách (i)."]
    p = os.path.join(RES, f"CONG_HD_P1V2_{uv}.md")
    open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def main(a: list) -> None:
    cmd = a[0] if a else "selftest"
    if cmd == "m1":                                       # chạy trong venv_gpu: không nạp k1_axes
        import do15_doclap_0112 as D
        return D.m1(tiengnoi(), M1, OUT)
    if cmd == "cham":
        return cham(a[1])
    if cmd == "selftest":
        return selftest()
    if cmd == "run":
        return run(a[1].split(","))
    if cmd == "build":
        if os.path.exists(os.path.join(OUT, "cases.json")):
            raise SystemExit(f"Đã có {OUT}/cases.json: không dựng đè")
        _p()[0].main(["build"])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1:])
