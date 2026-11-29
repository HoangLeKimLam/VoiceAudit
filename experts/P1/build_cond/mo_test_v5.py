"""MỞ TEST hàng ồn trên p1_dieukien_v5 (Huấn duyệt 27/11 «test cả 3 cấu hình»; luật chốt NHAT_KY 2.41). Chạy MỘT lần.
Cấu hình đóng băng: E0 = vaudit/cond.py («ồn quá») · E2 = đồng thuận (mlp_F1 và S2 cùng < 10 dB) · E1 = E0 VÀ E2 · mlp_F1 (đối chiếu).
mlp_F1 / S2 khớp trên v4 + v4b fold 0–2 (đúng như du_v3 / du_that), không dùng tệp v5 để khớp hay chọn.

  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v5.py ds          (danh sách tệp cho xlsr_gpu)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v5.py du          (khớp trên train cũ → dự đoán v5; ghi _kiem/du_doan_test.jsonl)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v5.py tom         (bảng → _kiem/MO_TEST_V5.md; không ghi đè)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import cham_v3 as C  # noqa: E402
import huan_luyen as H  # noqa: E402
import huan_luyen2 as H2  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl  # noqa: E402
from cham_tram import cases_of  # noqa: E402

BO = "p1_dieukien_v5"
K = os.path.join(V6, BO, "_kiem")
DS, DU, MD = os.path.join(K, "e_ds_tep_v5.json"), os.path.join(K, "du_doan_test.jsonl"), os.path.join(K, "MO_TEST_V5.md")


def ds() -> None:
    json.dump({BO: sorted(cases_of(BO))}, open(DS, "w", encoding="utf-8"))


def dap_an() -> dict:
    """Như huan_luyen.dap_an nhưng KHÔNG lọc fold (cả bộ v5 là test)."""
    cs = cases_of(BO)
    prov = {p["file"].split(f"{BO}/", 1)[-1]: p for p in jl(os.path.join(V6, BO, "provenance.jsonl"))}
    out = {}
    for f, c in cs.items():
        d, t = prov[f]["do_lai"], prov[f]["tham_so"]
        if c["ca"] == "goc" or c["ca"].startswith("vang."):
            s = t["san_a_db"]
        elif "snr_that_A_db" in d:
            s = d["snr_that_A_db"]
        else:
            s = 10 * np.log10((100 - d["nen_A_pct"]) / d["nen_A_pct"])
        dm = any("DEMAND" in str(n.get("nguon", "")) for n in prov[f]["nguon_tron"] if isinstance(n, dict))
        out[f] = {"snr": float(s), "is04": c["mong_doi"] == "04", "bien": bool(c["ca_bien"]), "ca": c["ca"], "demand": dm}
    return out


def du() -> None:
    if os.path.exists(DU):
        raise SystemExit(f"Đã có {DU}; không ghi đè")
    da = {**H.dap_an(H.V4), **H.dap_an(H.V4B)}
    D = H2.gop(H2.nap(H.V4), H2.nap(H.V4B))
    tr = sorted(f for f in da if f in D)
    assert max(fold(da[f]["base"]) for f in tr) <= 2
    y = np.array([float(np.clip(da[f]["snr"], -10, 40)) for f in tr])
    base = {f: da[f]["base"] for f in tr}
    D5 = H2.gop(H2.nap(BO))
    f5 = sorted(D5)
    assert len(f5) == len(cases_of(BO)), (len(f5), len(cases_of(BO)))
    p = {u: dict(zip(f5, H2.khop(u, tr, y, D, base)(f5, D5).tolist())) for u in ("mlp_F1", "S2")}
    with open(DU, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"uv": u, "file": f, "du": round(v, 3)}) + "\n" for u in p for f, v in p[u].items())


def tom() -> None:
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè (test chỉ mở một lần)")
    du_: dict = {}
    for r in jl(DU):
        du_.setdefault(r["uv"], {})[r["file"]] = r["du"]
    e0 = {r["file"]: any("ồn quá" in x for x in r["ly_do"]) for r in jl(os.path.join(K, "cond_nhom_gpu_2611.jsonl"))}
    da = dap_an()
    files = sorted(f for f in da if f in e0 and f in du_["mlp_F1"])
    assert len(files) == len(da), (len(files), len(da))
    e2 = {f: max(du_["mlp_F1"][f], du_["S2"][f]) < 10 for f in files}
    res = {"E0": {f: e0[f] for f in files}, "E1": {f: e0[f] and e2[f] for f in files}, "E2": e2,
           "mlp_F1": {f: du_["mlp_F1"][f] < 10 for f in files}}
    cn, MN = cases_of(NAT), C.gop(NAT)
    share = C.share_that(MN, [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2])
    sub = lambda keep: {f: v for f, v in da.items() if keep(f)}  # noqa: E731
    L = [f"# Mở test hàng ồn trên `{BO}` (NHAT_KY 2.41; chạy một lần)", "",
         f"- {len(files)} tệp. E0 = `vaudit/cond.py` («ồn quá», XLS-R GPU fp32) · E2 = đồng thuận (mlp_F1 và S2 cùng < 10 dB) · E1 = E0 VÀ E2 · mlp_F1 đối chiếu.",
         "- Đáp án: SNR / nền đo lại trên tệp đầu ra (`dung_bo_v5.py kiem`, 3/820 lệch > 0,3 dB, đều xa ngưỡng) → cách đếm P1 (chặn đúng khi phép đo độc lập xác nhận) "
         "trùng cách đếm của nhóm trên bộ này; báo một bảng cho cả hai.",
         "- Cột: (a) chặn oan trên tệp ≥ 10 dB không phải 04 (bỏ ca biên) · theo dải · (a*) quy theo phân bố SNR tệp thật v1 dev · (b) bắt tệp 04 · bắt rõ ≤ 5 dB · (a) theo ngôn ngữ.", ""]
    for ten, d in (("Cả bộ", da), ("Bỏ tệp nền DEMAND (nền đã thấy ở bộ học)", sub(lambda f: not da[f]["demand"]))):
        rr = {u: {f: v for f, v in r.items() if f in d} for u, r in res.items()}
        L += [f"## {ten} ({len(d)} tệp)", ""] + H.bang_snr(rr, {f: v for f, v in d.items()}, share)[0] + [""]
    L += ["## Theo loại nền: chặn oan ≥ 10 dB / bắt tệp 04", "", "| loại | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
    for lo in sorted({v["ca"].split(".")[0] for v in da.values()}):
        hl = [f for f in files if da[f]["ca"].split(".")[0] == lo and not da[f]["bien"] and da[f]["snr"] >= 10 and not da[f]["is04"]]
        vp = [f for f in files if da[f]["ca"].split(".")[0] == lo and da[f]["is04"]]
        L.append(f"| {lo} | " + " | ".join(f"{sum(r[f] for f in hl)}/{len(hl)} · {sum(r[f] for f in vp)}/{len(vp)}" for r in res.values()) + " |")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": ds, "du": du, "tom": tom}[sys.argv[1]]()
