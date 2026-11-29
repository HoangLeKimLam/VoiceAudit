"""MỞ TEST hàng vang (RT60) trên p1_dieukien_v5 (NHAT_KY 2.48; chạy MỘT lần).
Cấu hình đóng băng: gbm_F1 (huan_luyen.mo_hinh("gbm") trên số đo F1), khớp trên p1_dieukien_v4 fold 0–2 (tệp vang + goc), cảnh báo khi đoán > 1,0 s.

  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v5_vang.py tom        (→ _kiem/MO_TEST_V5_VANG.md; không ghi đè)
  .venv/Scripts/python.exe experts/P1/build_cond/mo_test_v5_vang.py selftest
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import huan_luyen as H  # noqa: E402
from cham_dieu_kien import V6, jl  # noqa: E402
from cham_tram import cases_of  # noqa: E402

BO, NGUONG = "p1_dieukien_v5", 1.0
MD = os.path.join(V6, BO, "_kiem", "MO_TEST_V5_VANG.md")


def dap_an() -> dict:
    """file → {rt60 (None cho goc), mong_doi, bien, lang} cho tệp vang + goc của v5."""
    cs = cases_of(BO)
    prov = {p["file"].split(f"{BO}/", 1)[-1]: p for p in jl(os.path.join(V6, BO, "provenance.jsonl"))}
    out = {}
    for f, c in cs.items():
        if c["ca"] == "goc" or c["ca"].startswith("vang."):
            out[f] = {"rt60": prov[f]["do_lai"].get("rt60_rir_schroeder_s") if c["ca"] != "goc" else None, "mong_doi": c["mong_doi"],
                      "bien": bool(c["ca_bien"]), "lang": "vi" if "_vi_" in f else "en", "ca": c["ca"]}
    return out


def khop_du(files5: list, M5: dict) -> np.ndarray:
    da4, M4 = H.dap_an(H.V4), H.so_do(H.V4)
    fr = sorted(f for f in da4 if da4[f]["rt60"] is not None and f in M4)
    X, cols = H.ma_tran(fr, M4, {}, "F1")
    mo = H.mo_hinh("gbm", cols).fit(X, np.array([da4[f]["rt60"] for f in fr]))
    print(f"khớp gbm_F1 trên {len(fr)} tệp v4 dev (vang + goc)", flush=True)
    return mo.predict(H.ma_tran(files5, M5, {}, "F1", cols)[0])


def bang(da: dict, p: dict) -> list:
    """Dòng Markdown: bắt (canh_bao không biên), cảnh báo oan (vang accept không biên; goc), ca biên, MAE — gộp và theo ngôn ngữ."""
    L = ["| nhóm | bắt RT60 > 1,0 s | cảnh báo oan: vang ≤ 1,0 s | cảnh báo oan: goc | ca biên: có cảnh báo | MAE vang (s) |", "|---|---|---|---|---|---|"]
    for lg in ("gộp", "vi", "en"):
        s = {f: v for f, v in da.items() if lg == "gộp" or v["lang"] == lg}
        bat = [f for f, v in s.items() if v["mong_doi"] == "canh_bao" and not v["bien"]]
        oan = [f for f, v in s.items() if v["ca"] != "goc" and v["mong_doi"] == "accept" and not v["bien"]]
        goc = [f for f, v in s.items() if v["ca"] == "goc"]
        bien = [f for f, v in s.items() if v["bien"]]
        vg = [f for f, v in s.items() if v["rt60"] is not None]
        w = lambda fs: sum(p[f] > NGUONG for f in fs)  # noqa: E731
        mae = float(np.mean([abs(p[f] - s[f]["rt60"]) for f in vg])) if vg else float("nan")
        L.append(f"| {lg} | {H.pct(w(bat), len(bat))} | {H.pct(w(oan), len(oan))} | {H.pct(w(goc), len(goc))} | {w(bien)}/{len(bien)} | {mae:.3f} |")
    return L


def tom() -> None:
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè (test chỉ mở một lần)")
    da = dap_an()
    M5 = H.so_do(BO)
    files = sorted(f for f in da if f in M5)
    assert len(files) == len(da), (len(files), len(da))
    p = dict(zip(files, khop_du(files, M5).tolist()))
    L = [f"# Mở test hàng vang (RT60) trên `{BO}` (NHAT_KY 2.48; chạy một lần)", "",
         f"- {len(files)} tệp ({sum(v['ca'] != 'goc' for v in da.values())} vang RIR thật BUT ReverbDB + {sum(v['ca'] == 'goc' for v in da.values())} goc).",
         "- Cấu hình đóng băng gbm_F1, khớp trên v4 dev; cảnh báo khi đoán > 1,0 s. Đáp án = T20 Schroeder trên RIR (đo độc lập với bộ đoán) → "
         "cách đếm P1 trùng cách đếm nhóm.", ""] + bang(da, p)
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(MD.replace(".md", ".jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps({"file": f, "du_rt60": round(p[f], 3), **da[f]}, ensure_ascii=False) + "\n" for f in files)
    print("\n".join(L))


def selftest() -> None:
    da = {"a": {"rt60": 1.4, "mong_doi": "canh_bao", "bien": False, "lang": "vi", "ca": "vang.x"},
          "b": {"rt60": 0.5, "mong_doi": "accept", "bien": False, "lang": "en", "ca": "vang.x"},
          "c": {"rt60": None, "mong_doi": "accept", "bien": False, "lang": "en", "ca": "goc"},
          "d": {"rt60": 1.05, "mong_doi": "canh_bao", "bien": True, "lang": "vi", "ca": "vang.x"}}
    L = bang(da, {"a": 1.2, "b": 1.1, "c": 0.3, "d": 0.9})
    assert "1/1" in L[2] and L[2].count("1/1") == 2 and "0/1" in L[2] and "| 0/1 |" in L[2], L[2]
    print("mo_test_v5_vang selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"tom": tom, "selftest": selftest}[sys.argv[1]]()
