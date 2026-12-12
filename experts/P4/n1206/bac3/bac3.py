# -*- coding: utf-8 -*-
"""BAC3 06/12 (CONTEXT #532, #534): bien the V0-V4 cua BAC2 + V5 / V6 («7b theo level2», ca hai chieu) cho moi bound da co records BAC1.
Luong DO, so GIA DINH, khong chon ban. Dung ham cua bac1 / bac2 / req_check (khong sua).
  .venv/bin/python -X utf8 -B -W ignore experts/P4/n1206/bac3/bac3.py [--B 500]"""
import argparse, json, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "bac2"))
import bac2  # noqa: E402
from bac2 import B1, RC, S3, CAY, TOL  # noqa: E402

BT = {"nen": "DU", "mulcqg": "MULCQG_DU", "mulcqk": "MULCQK_DU", "luc": "LUC_DU"}
GH = ("ghep_thay", "ghep_chen")
VAR = {"V0": (None, False, False), "V1": (("ghep_thay",), False, False), "V2": (GH, False, False), "V5": (GH, True, False),
       "V0k": (None, False, True), "V3": (("ghep_thay",), False, True), "V4": (GH, False, True), "V6": (GH, True, True)}


def nguoc(r: dict) -> dict:
    """V5: moi xoa that chua co dong xoa trung ma co dong GHEP dang doan cach vung khoanh <= 0,5 s -> them ban sao dong do mang loai xoa."""
    rows = RC.live_rows(r)
    if not rows:
        return r
    them = []
    for e in bac2.eds(r):
        if RC.edit_type(e) != "xoa" or bac2.bat(e, rows):
            continue
        y = next((y for y in rows if RC.row_type(y) == "ghep" and RC.is_segment(y) and RC.joint_dist(RC.joint_of(e), y) <= TOL + 1e-9), None)
        if y is not None:
            c = {**y, "via": "ranh_gioi_xoa"}; assert RC.row_type(c) == "xoa"; them.append(c)
    return {**r, "rows": list(r.get("rows") or []) + them} if them else r


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cd", default=os.path.join(CAY, "experts", "P4", "cache", "n1206_bac1")); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    ten = [t for t in BT if all(os.path.exists(os.path.join(a.cd, f"rec_{t}_{s}.pkl")) for s in S3)]
    D = {t: {s: pickle.load(open(os.path.join(a.cd, f"rec_{t}_{s}.pkl"), "rb")) for s in S3} for t in ten}
    J, L = {}, ["# BAC3 — V0–V6 cho mọi bound có records (TB 3 nền). V1–V6 là số GIẢ ĐỊNH; thước P0 không đổi; không dùng để chọn bản", "",
                "V1 / V2: bỏ dòng xoá sai sát mép thay / mọi mép ghép thật. V5 = V2 + mối xoá có dòng GHÉP phủ (≤ 0,5 s) được tính là bắt. V0k / V3 / V4 / V6: như V0 / V1 / V2 / V5 trên tập bỏ tệp kỹ.", ""]
    v = lambda x, d=4: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    for lg in ("vi", "en"):
        X = {}
        for t in ten:
            for s in S3:
                for V, (ops, ng, noky) in VAR.items():
                    rv = [bac2.bien(r, ops) for r in D[t][s][lg] if not (noky and r["kind"].endswith("_ky"))]
                    if ng:
                        rv = [nguoc(r) for r in rv]
                    X[t, V, s] = B1.X_of(rv); S = dict(zip(RC.FEATS, X[t, V, s].sum(0))); d = RC.finish(S)[0]
                    J[f"{t}|{lg}|{V}|{s}"] = {"7b": float(d["7b"]), "7a": float(d["7a"]), "tp": S["tp_xoa"], "fp": S["fp_xoa"], "hr": S["hr_xoa"], "nr": S["nr_xoa"]}
        for Vs, noky in ((("V0", "V1", "V2", "V5"), False), (("V0k", "V3", "V4", "V6"), True)):
            real = np.array([r["expected"] == "01" for r in D[ten[0]][S3[0]][lg] if not (noky and r["kind"].endswith("_ky"))])
            bs = B1.boot({f"{t}|{V}": [X[t, V, s] for s in S3] for t in ten for V in Vs}, real, a.B, keys=("7b",))
            for k, x in bs.items():
                J[f"boot|{k}|{lg}"] = {"q05": float(np.quantile(x["7b"], .05)), "q95": float(np.quantile(x["7b"], .95)), "p065": float(np.mean(x["7b"] >= 0.65))}
        L += [f"## 7b {lg} — mỗi ô: 7b [KTC 90 %] P(≥ 0,65) · mối bắt / dòng xoá sai (TB / nền)", "", "| biến thể | " + " | ".join(BT[t] for t in ten) + " |", "|---|" + "---|" * len(ten)]
        for V in VAR:
            row = []
            for t in ten:
                d = [J[f"{t}|{lg}|{V}|{s}"] for s in S3]; b = J[f"boot|{t}|{V}|{lg}"]
                row.append(f"{v(np.mean([x['7b'] for x in d]))} [{v(b['q05'], 3)}; {v(b['q95'], 3)}] {v(b['p065'], 2)} · {np.mean([x['hr'] for x in d]):.1f} / {np.mean([x['fp'] for x in d]):.1f}")
            L.append(f"| {V} | " + " | ".join(row) + " |")
        L += ["", f"7a {lg} (V0, không đổi theo biến thể): " + "; ".join(f"{BT[t]} {v(np.mean([J[f'{t}|{lg}|V0|{s}']['7a'] for s in S3]))}" for t in ten), ""]
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    json.dump(J, open(os.path.join(HERE, "out", "bac3.json"), "w"), indent=1); open(os.path.join(HERE, "out", "bac3.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
