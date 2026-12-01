# -*- coding: utf-8 -*-
"""Hàng 15, phương án A (luật chốt trước: NHAT_KY_P1 2.104). Chỉ đọc kết quả có sẵn, không chạy K1.

A_t = k1moi, nhưng lý do 04 «quá ít tiếng nói» chỉ giữ khi SILa_t cũng chặn «quá ít» trên cùng tệp.
Bỏ lý do → quyết định tính lại như vaudit/k1.py:638 (04 nếu còn lý do; canh_bao nếu có cảnh báo khác «0,3 s đầu và cuối»; nhan).

  .venv/Scripts/python.exe experts/P1/coverage/mo_phong15A_0112.py          → .tmp_v6/results/MO_PHONG15A_0112.md
  .venv/Scripts/python.exe experts/P1/coverage/mo_phong15A_0112.py selftest
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do15_doclap_0112 as D  # noqa: E402
from cong_hd_3011 import cham  # noqa: E402

QI, DAU_CUOI, H = "quá ít tiếng nói", "0,3 s đầu và cuối không được soi", "Lượng tiếng nói ≥ 2 s và ≥ 30 %"
TS = ("0.3", "0.5")


def co_qi(r: dict) -> bool:
    return r["decision"] == "04" and any(QI in s for s in r["reasons"])


def ap_A(r: dict, sil: dict) -> dict:
    """Bản mới của dòng k1moi r; sil = dòng SILa_t cùng tệp."""
    if not co_qi(r) or co_qi(sil):
        return r
    reasons = [s for s in r["reasons"] if QI not in s]
    dec = "04" if reasons else ("canh_bao" if any(w != DAU_CUOI for w in r.get("warnings", [])) else "nhan")
    return {**r, "reasons": reasons, "decision": dec}


def t1x(ch: str) -> dict:
    rows = json.load(open(os.path.join(D.R, f"k1_axes_q3011p1set_{ch}.json"), encoding="utf-8"))
    out = {r["file"]: r for r in rows}
    assert len(out) == len(rows), f"{ch}: trùng tên tệp"
    return out


def dong(ten: str, c: dict) -> str:
    return (f"| {ten} | {D.wilson(c['k'], c['n'])} | {c['ca_min']} {c['ty_min'] if c['ty_min'] is None else round(100 * c['ty_min'], 1)} % "
            f"| {c['oan04']}/{c['n04']} | {c['oancb']}/{c['ncb']} | **{'ĐẠT' if c['dat'] else 'TRƯỢT'}** |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    K = t1x("k1moi")
    L = ["# Hàng 15, phương án A (luật 2.104; mô phỏng từ kết quả có sẵn)", "",
         "## T1.x P1 (hàng «Lượng tiếng nói»)", "",
         "| cấu hình | bắt dương gộp (Wilson) | ca thấp nhất | chặn oan | cảnh báo oan | cổng HĐ |", "|---|---|---|---|---|---|",
         dong("k1moi", cham(list(K.values()), H))]
    for t in TS:
        S = t1x(f"SILa_{t}")
        assert sorted(S) == sorted(K), f"SILa_{t}: khác tập tệp"
        A = [ap_A(r, S[f]) for f, r in K.items()]
        L.append(dong(f"A_{t} (bỏ {sum(a is not r for a, r in zip(A, K.values()))} lý do)", cham(A, H)))
        L.append(dong(f"SILa_{t} (tham chiếu)", cham(list(S.values()), H)))
    M = {k: {r["file"]: r for r in map(json.loads, open(D.OUT[k], encoding="utf-8"))} for k in ("m1", "m2")}
    T = {c: D.doc(c) for c in ("k1moi", *(f"SILa_{t}" for t in TS))}
    L += ["", "## Tệp thật dev (p1_tunhien_v1 fold 0–2), cách đếm 2.99 A (M1 ∧ M2)", "",
          "| cấu hình | chặn «quá ít» (tệp accept) | xác nhận ít lời | **oan15** | chặn 04 tệp accept (cách nhóm) | cổng oan15 ≤ k1moi |",
          "|---|---|---|---|---|---|"]
    n_acc = sum(r["mong_doi"] == "accept" for r in T["k1moi"].values())
    oan0 = None
    for ten in ("k1moi", *(f"A_{t}" for t in TS)):
        rows = T["k1moi"] if ten == "k1moi" else {f: ap_A(r, T["SILa_" + ten[2:]][f]) for f, r in T["k1moi"].items()}
        bi = [f for f, r in rows.items() if r["mong_doi"] == "accept" and co_qi(r)]
        thieu = [f for f in bi if f not in M["m1"] or f not in M["m2"]]
        assert not thieu, f"{ten}: {len(thieu)} tệp chưa đo M1/M2"
        oan = sum(not (D.it_loi(M["m1"][f]) and D.it_loi(M["m2"][f])) for f in bi)
        oan0 = oan if oan0 is None else oan0
        n04 = sum(r["mong_doi"] == "accept" and r["decision"] == "04" for r in rows.values())
        L.append(f"| {ten} | {len(bi)} | {len(bi) - oan} | {oan} | {D.wilson(n04, n_acc)} | {'–' if ten == 'k1moi' else ('đạt' if oan <= oan0 else 'trượt')} |")
    out = os.path.join(D.R, "MO_PHONG15A_0112.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    r = {"decision": "04", "reasons": ["04 · “quá ít tiếng nói” — x"], "warnings": [DAU_CUOI]}
    assert ap_A(r, {"decision": "nhan", "reasons": []})["decision"] == "nhan"
    assert ap_A({**r, "warnings": [DAU_CUOI, "cắt đỉnh"]}, {"decision": "nhan", "reasons": []})["decision"] == "canh_bao"
    assert ap_A(r, r) is r
    two = {**r, "reasons": r["reasons"] + ["04 · “ồn quá” — y"]}
    assert ap_A(two, {"decision": "nhan", "reasons": []}) == {**two, "reasons": ["04 · “ồn quá” — y"]}
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else main()
