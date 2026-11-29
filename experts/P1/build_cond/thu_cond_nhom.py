"""E (NHAT_KY 2.34, luật chốt trước): so `vaudit/cond.py` của nhóm với cách đo đồng thuận trên CÙNG tệp của SO_BA_CACH_2611.md. CHỈ dev.
  E0 = cond.py một mình («ồn quá» của Product hiện tại) · E1 = E0 VÀ đồng thuận · đồng thuận (= E2) · mlp_F1 (đối chiếu).
  Điểm cond.py: vector gộp XLS-R của Product.encode (int8, như pipeline) trên tín hiệu k1.decode, bỏ lệch DC / chuẩn đỉnh như k1.check.
Ra <bộ>/_kiem/cond_nhom_2611.jsonl (ghi nối tiếp, chạy lại thì bỏ qua tệp đã có) và p1_dieukien_v4/_kiem/THU_COND_NHOM_2611.md.

  .venv/Scripts/python.exe experts/P1/build_cond/thu_cond_nhom.py run | tom | selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import so_ba_cach as S  # noqa: E402
from so_ba_cach import C, H, H2, X, NAT, V6, fold, jl, pct, cases_of  # noqa: E402

TEN = "cond_nhom_gpu_2611.jsonl"        # 2.36: GPU fp32 khớp CPU int8 1 808/1 825 = 99,07 % quyết định «ồn quá» (≥ 99 %) → dùng GPU cho mọi tệp
MD = os.path.join(V6, H.V4, "_kiem", "THU_COND_NHOM_2611.md")
ON_QUA = "ồn quá"


def bo_tep() -> dict:
    """{bộ: [tệp]}: đúng danh sách của so_ba_cach.run (v4 dev, v3 dev, tệp thật dev accept)."""
    M4g = C.gop(H.V4)
    f4 = sorted(f for f in S.doc_du(H2.DU)["S2"] if f in M4g)
    cs3 = cases_of(H.V3)
    prov3 = {p["file"].split(f"{H.V3}/", 1)[-1]: p for p in jl(os.path.join(V6, H.V3, "provenance.jsonl"))}
    da3, M3g, D3 = C.dap_an_v3(cs3, prov3), C.gop(H.V3), H2.gop(H2.nap(H.V3))
    f3 = sorted(f for f in da3 if f in M3g and f in D3)
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    dt, _ = X.du_that()
    AN = H.dac_trung(NAT)
    fa = sorted(f for f in acc if f in dt["S2"] and f in AN)
    assert (len(f4), len(f3), len(fa)) == (3758, 805, 656), (len(f4), len(f3), len(fa))
    return {H.V4: f4, H.V3: f3, NAT: fa}


def tin_hieu(path: str) -> np.ndarray:
    from vaudit import k1
    y = k1.decode(path, 1)[:, 0].astype(np.float32)
    pk = float(np.max(np.abs(y))) if y.size else 0.0
    if pk > 1.0:
        y = (y * (0.999 / pk)).astype(np.float32)
    dc = float(y.mean()) if y.size else 0.0
    return (y - dc).astype(np.float32) if abs(dc) > 1e-3 else y


def run() -> None:
    from v6.product.pipeline import Product
    from vaudit import cond
    P = Product(None, None, None, "thresholds_v9F.json", True, 4, fold=None, switchable=False, strict=False)
    for bo, files in bo_tep().items():
        out = os.path.join(V6, bo, "_kiem", TEN)
        da = {json.loads(x)["file"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
        with open(out, "a", encoding="utf-8") as fh:
            for i, f in enumerate(f for f in files if f not in da):
                _, pooled = P.encode(tin_hieu(os.path.join(V6, bo, f)))
                m, w, r = cond.assess(pooled)
                fh.write(json.dumps({"file": f, "diem": m["diem_dieu_kien"], "canh_bao": w, "ly_do": r}, ensure_ascii=False) + "\n")
                fh.flush()
                if i % 50 == 0:
                    print(bo, i, f, m["diem_dieu_kien"], r, flush=True)


def ket2(du: dict, e0: dict, files: list) -> dict:
    dt = {f: max(du["mlp_F1"][f], du["S2"][f]) < 10 for f in files}
    return {"mlp_F1": {f: du["mlp_F1"][f] < 10 for f in files}, "dong_thuan": dt,
            "E0": {f: e0[f] for f in files}, "E1": {f: e0[f] and dt[f] for f in files}}


def e0_of(bo: str) -> dict:
    return {r["file"]: any(ON_QUA in x for x in r["ly_do"]) for r in jl(os.path.join(V6, bo, "_kiem", TEN))}


def bat(res: dict, da: dict, files: list) -> dict:
    """Tỉ lệ bắt < 10 dB (SNR thật) của từng ứng viên: (k, n)."""
    lo = [f for f in files if da[f]["snr"] < 10]
    return {u: (sum(res[u][f] for f in lo), len(lo)) for u in res}


def tom() -> None:
    T = bo_tep()
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    L = ["# E: cond.py của nhóm và cách đo đồng thuận trên cùng thước (NHAT_KY 2.34) — chỉ dev, test chưa mở", "",
         "- E0 = `vaudit/cond.py` («ồn quá» của Product) · E1 = E0 VÀ đồng thuận · dong_thuan = mlp_F1 và S2 cùng < 10 dB (E2).", ""]
    da4, e4 = H.dap_an(H.V4), e0_of(H.V4)
    f4 = [f for f in T[H.V4] if f in e4]
    res4 = ket2(S.doc_du(H2.DU), e4, f4)
    L += [f"## 1. v4 dev ({len(f4)} tệp)", ""] + H.bang_snr(res4, {f: da4[f] for f in f4}, share)[0]
    cs3 = cases_of(H.V3)
    prov3 = {p["file"].split(f"{H.V3}/", 1)[-1]: p for p in jl(os.path.join(V6, H.V3, "provenance.jsonl"))}
    da3, e3 = C.dap_an_v3(cs3, prov3), e0_of(H.V3)
    f3 = [f for f in T[H.V3] if f in e3]
    res3 = ket2(S.du_v3(T[H.V3]), e3, f3)
    C.UV = tuple(res3)
    L += ["", f"## 2. v3 dev ({len(f3)} tệp)", ""] + C.bang(res3, da3, cs3, share)[0]
    dt, _ = X.du_that()
    AN, en = H.dac_trung(NAT), e0_of(NAT)
    fa = [f for f in T[NAT] if f in en]
    resn = ket2(dt, en, fa)
    L += ["", f"## 3. Tệp thật p1_tunhien_v1 dev accept ({len(fa)} tệp)", "",
          "| cách đo | bị chặn (cách đếm của nhóm) | vi | en | WADA < 10 dB xác nhận | chặn oan cách P1 |", "|---|---|---|---|---|---|"]
    for u in resn:
        b = [f for f in fa if resn[u][f]]
        xn = sum(AN[f]["wada_db"] < 10 for f in b)
        L.append(f"| {u} | {pct(len(b), len(fa))} | {sum(f[:2] == 'vi' for f in b)} | {sum(f[:2] == 'en' for f in b)} | {xn}/{len(b)} | {pct(len(b) - xn, len(fa))} |")
    b4 = bat(res4, da4, f4)
    r0 = b4["dong_thuan"][0] / b4["dong_thuan"][1]
    dat = [u for u in ("E0", "E1") if b4[u][0] / b4[u][1] >= r0 - 0.05]
    L += ["", "## Luật chọn (2.34)", "", f"- Bắt < 10 dB v4 dev: " + " · ".join(f"{u} {pct(*b4[u])}" for u in b4),
          f"- Ứng viên E0 / E1 đạt «không thấp hơn đồng thuận quá 5 điểm»: {dat or 'không có'}"]
    if dat:
        best = min(dat, key=lambda u: sum(resn[u].values()))
        L.append(f"- Chọn: **{best}** (chặn tệp thật dev ít nhất trong các ứng viên đạt).")
    else:
        L.append("- Không chọn: báo đánh đổi (bảng trên).")
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    du = {"mlp_F1": {"a": 5, "b": 5, "c": 20}, "S2": {"a": 6, "b": 15, "c": 5}}
    r = ket2(du, {"a": True, "b": True, "c": False}, ["a", "b", "c"])
    assert r["dong_thuan"] == {"a": True, "b": False, "c": False}, r
    assert r["E1"] == {"a": True, "b": False, "c": False} and r["E0"]["b"], r
    assert bat(r, {"a": {"snr": 3}, "b": {"snr": 8}, "c": {"snr": 30}}, ["a", "b", "c"])["E0"] == (2, 2)
    print("thu_cond_nhom selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "tom": tom, "selftest": selftest}[sys.argv[1]]()
