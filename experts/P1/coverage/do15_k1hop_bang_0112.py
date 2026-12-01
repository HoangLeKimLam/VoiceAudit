# -*- coding: utf-8 -*-
"""Hàng 15: chấm các ứng viên sửa bước hợp K1 (luật NHAT_KY_P1 2.115) từ số đo của do15_k1hop_0112.py (tệp riêng vì script đo đang chạy).

  .venv/Scripts/python.exe experts/P1/coverage/do15_k1hop_bang_0112.py bang      → .tmp_v6/results/DO15_K1HOP_0112.md (+ k1hop15/can_do.json)
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do15_k1hop_bang_0112.py m1 | m2   → do15_k1hop_m{1,2}_0112.jsonl (tệp mới bị chặn)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do15_doclap_0112 as D  # noqa: E402

QI, DAU_CUOI, H = "quá ít tiếng nói", "0,3 s đầu và cuối không được soi", "Lượng tiếng nói ≥ 2 s và ≥ 30 %"
UV = ("goc", "san65", "san60", "noi05")
KHO = os.path.join(D.ROOT, ".tmp_v6", "k1hop15")
MOI = {k: os.path.join(D.R, f"do15_k1hop_{k}_0112.jsonl") for k in ("m1", "m2")}
CAN = os.path.join(KHO, "can_do.json")


def jl(p: str) -> list:
    return [json.loads(s) for s in open(p, encoding="utf-8")] if os.path.exists(p) else []


def qi_cac_uv(rec: dict) -> dict:
    """{uv: True/False} «quá ít» theo từng ứng viên; None khi K1 trả 04 sớm (dòng không được xét)."""
    import do15_k1hop_0112 as K
    if not rec["xet"]:
        return {uv: None for uv in UV}
    kenh = [(c, dict(np.load(os.path.join(KHO, c["mang"]))) if "mang" in c else None) for c in rec["kenh"]]
    return {uv: K.qua_it(rec["dur"], kenh, uv) for uv in UV}


def ap(r: dict, qi) -> dict:
    """Dòng K1 với lý do «quá ít» theo ứng viên; quyết định tính lại như k1.py:638."""
    if qi is None:
        return r
    reasons = [s for s in r["reasons"] if QI not in s] + ([f"04 · “{QI}” — mô phỏng 2.115"] if qi else [])
    dec = "04" if reasons else ("canh_bao" if any(w != DAU_CUOI for w in r.get("warnings", [])) else "nhan")
    return {**r, "reasons": reasons, "decision": dec}


def mo_phong(bo: str, rows: dict) -> tuple:
    """({uv: {file: dòng mới}}, số tệp goc lệch k1moi đã lưu)."""
    idx = {r["file"]: r for r in jl(os.path.join(KHO, f"{bo}.jsonl"))}
    assert set(idx) == set(rows), f"{bo}: thiếu số đo {len(set(rows) - set(idx))} tệp"
    out, lech = {uv: {} for uv in UV}, []
    for f, r in rows.items():
        q = qi_cac_uv(idx[f])
        co = any(QI in s for s in r["reasons"])
        if (q["goc"] if q["goc"] is not None else False) != co:
            lech.append(f)
        for uv in UV:
            out[uv][f] = ap(r, q[uv])
    return out, lech


def nhan_moi(rows: list, M1: dict, bien: bool) -> list:
    """Cách đếm (ii) / (ii′): tệp tinhieu.tiengnoi_* gán lại nhãn theo M1; ca biên (chỉ khi bien) bỏ khỏi mẫu."""
    mau = {c: next(r["exp"] for r in rows if r["ca"] == c) for c in ("tinhieu.tiengnoi_15pct", "tinhieu.tiengnoi_40pct")}
    out = []
    for r in rows:
        if r["ca"].startswith("tinhieu.tiengnoi_"):
            s, p = M1[r["file"]]["loi_s"], M1[r["file"]]["loi_pct"]
            duong = (s < 1.8 or p < 28) if bien else (s < 2 or p < 30)
            am = (s > 2.2 and p > 32) if bien else not duong
            if not (duong or am):
                continue
            r = {**r, "exp": mau["tinhieu.tiengnoi_15pct" if duong else "tinhieu.tiengnoi_40pct"]}
        out.append(r)
    return out


def do_that() -> dict:
    """file → {"m1": ..., "m2": ...}: số đo 2.99 A + số đo thêm cho tệp mới bị chặn."""
    out: dict = {}
    for k in ("m1", "m2"):
        for r in jl(D.OUT[k]) + jl(MOI[k]):
            out.setdefault(r["file"], {})[k] = r
    return out


def dem_that(rows: dict, M: dict) -> dict:
    """Tệp thật accept: chặn «quá ít»; xác nhận ít lời theo M1 ∧ M2 (2.99 A) và M1 riêng; tệp chưa đo tính là chưa xác nhận."""
    acc = [f for f, r in rows.items() if r["mong_doi"] == "accept"]
    chan = [f for f in acc if rows[f]["decision"] == "04" and any(QI in s for s in rows[f]["reasons"])]
    xn = [f for f in chan if all(k in M.get(f, {}) and D.it_loi(M[f][k]) for k in ("m1", "m2"))]
    xn1 = [f for f in chan if "m1" in M.get(f, {}) and D.it_loi(M[f]["m1"])]
    return {"n": len(acc), "chan": len(chan), "xn": len(xn), "oan_p1": len(chan) - len(xn), "oan_m1": len(chan) - len(xn1),
            "chua_do": [f for f in chan if not all(k in M.get(f, {}) for k in ("m1", "m2"))],
            "chan04": sum(rows[f]["decision"] == "04" for f in acc)}


def o(x: dict) -> str:
    return (f"{D.wilson(x['k'], x['n'])} · {x['ca_min']} {round(100 * x['ty_min'], 1)} % · chặn oan {x['oan04']}/{x['n04']} · "
            f"**{'ĐẠT' if x['dat'] else 'TRƯỢT'}**")


def bang() -> None:
    import do15_t1x_0112 as T
    import mo_phong15A_0112 as A
    from cong_hd_3011 import cham
    St, lt = mo_phong("t1x", A.t1x("k1moi"))
    Sr, lr = mo_phong("that", D.doc("k1moi"))
    M1, M = {r["file"]: r for r in jl(T.OUT["m1"])}, do_that()
    R = {uv: dem_that(Sr[uv], M) for uv in UV}
    can = sorted({f for uv in UV for f in R[uv]["chua_do"]})
    json.dump(can, open(CAN, "w", encoding="utf-8"), ensure_ascii=False)
    L = ["# Hàng 15: sửa bước hợp «năng lượng ∩ AST» của K1 — mô phỏng trên dev (luật NHAT_KY_P1 2.115; T1.x đã mở → lạc quan)", "",
         f"- Kiểm mô phỏng: `goc` lệch «quá ít» đã lưu của k1moi: T1.x {len(lt)}/{len(St['goc'])}, tệp thật {len(lr)}/{len(Sr['goc'])}"
         + (f" (ví dụ {', '.join(lt[:3] + lr[:3])})" if lt or lr else ""),
         f"- Tệp thật bị chặn mà chưa có M1 / M2: {len(can)} → `{os.path.relpath(CAN, D.ROOT)}`", "",
         "## T1.x hàng «Lượng tiếng nói»", "",
         "| ứng viên | (i) nhãn dựng | (ii) cách P1: M1, ca biên 28–32 % / 1,8–2,2 s | (ii′) M1 không ca biên |", "|---|---|---|---|"]
    G = {}
    for uv in UV:
        rows = list(St[uv].values())
        a, b, c = cham(rows, H), cham(nhan_moi(rows, M1, True), H), cham(nhan_moi(rows, M1, False), H)
        G[uv] = b["dat"]
        L.append(f"| {uv} | {o(a)} | {o(b)} | {o(c)} |")
    L += ["", "## Tệp thật dev (accept)", "",
          "| ứng viên | chặn «quá ít» | xác nhận M1 ∧ M2 | oan15 cách P1 (2.99 A) | oan15 theo M1 | chưa đo | chặn 04 mọi lý do (cách nhóm) | cổng dev |",
          "|---|---|---|---|---|---|---|---|"]
    for uv in UV:
        d = R[uv]
        ok = G[uv] and not d["chua_do"] and d["oan_p1"] <= min(R["goc"]["oan_p1"], 0.02 * d["n"])
        L.append(f"| {uv} | {d['chan']} | {d['xn']} | {D.wilson(d['oan_p1'], d['n'])} | {d['oan_m1']} | {len(d['chua_do'])} | "
                 f"{D.wilson(d['chan04'], d['n'])} | {'**qua**' if ok else ('chờ đo' if d['chua_do'] else 'trượt')} |")
    out = os.path.join(D.R, "DO15_K1HOP_0112.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def do_them(k: str) -> None:
    """Đo M1 / M2 (đúng mã do15_doclap) cho tệp thật mới bị chặn (can_do.json)."""
    da_co = do_that()
    items = [(f, "k1hop") for f in json.load(open(CAN, encoding="utf-8")) if k not in da_co.get(f, {})]
    print(k, len(items), "tệp", flush=True)
    getattr(D, k)(items, MOI[k], D.SRC)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1]
    bang() if a == "bang" else do_them(a)
