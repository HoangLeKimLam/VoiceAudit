# -*- coding: utf-8 -*-
"""P2 (17/12) — HOC LAI hai dau ca tep `cap_3t` (lanes/P2/dau_ca_tep/hoc_cap.py: hoc cap doi chung, vector XLS-R ba tang) va cham cac bo
chua co luc dau duoc hoc: p2x_caoen, p2x_caoensua (47 nhom en KHONG co trong du lieu cap -> chua thay) va bo lanh tinh p2xlanhvi / p2xlanhen.

KHAC ban 30/11 (hoc_cap chay truoc hai quyet dinh 01/12 cua P0), nen diem doi so voi p2_hoc_cap.pkl:
  - bo cac nhom kenh en GIU RIENG khoi du lieu cap (luat giu rieng cho en);
  - dau khu on hoc theo nhan da sua o cau 7 (khu on mot doan = 02, nhung KHONG phai khu on ca tep -> mau am cua dau nay).
--kiem: dung lai du lieu va nhan 30/11 roi doi chieu diem da luu, khong ghi gi.
Tep fold k cham bang mo hinh khong hoc fold k. Ra: .tmp_v6/cache/p2_dau_cap3t.pkl = {"diem": {dau: {id: diem}}, "tu_nhien": {dau: {id: diem OOF}}}.

Chay: bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/he_de_nghi/dau_moi.py"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "dau_ca_tep"))
import numpy as np  # noqa: E402

import hoc_cap as HC  # noqa: E402

sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
import giu_rieng as GR  # noqa: E402

OUT = os.path.join(HC.H.CACHE, "p2_dau_cap3t.pkl")
BO = ("p2x_caoen", "p2x_caoensua", "p2xlanhvi", "p2xlanhen")
BIEN, THEM, DT = "cap_3t", "cap", "3T"
SAI_SO = 0.02


def nap_bo(bo: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    from v6.boundary import detect as D
    z = np.load(os.path.join(HC.H.CACHE, f"p2_gop_{bo}.npz"))
    with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
        fold = {e["id"]: D.person_fold(e["meta"]) for e in json.load(fh)}
    ids = [str(i) for i in z["ids"]]
    return ids, z["X"], np.array([fold[i] for i in ids])


def app_truoc_0112() -> set[str]:
    """Id tu nhien mang nhan «khu on ung dung» truoc lan sua nhan 01/12 (ban manifest cu trong _quarantine)."""
    out = set()
    for bo in ("natvi", "naten"):
        with open(os.path.join(BASE, "data_labels", "v6", "_quarantine", f"{bo}_manifest_truoc_0112.json"), encoding="utf-8") as fh:
            out |= {e["id"] for e in json.load(fh) if e["meta"].get("edits_khong_tinh")}
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.boundary import heads2 as H2
    t0, kiem = time.time(), sys.argv[1:] == ["--kiem"]
    N, C, S, B = HC.nap_tu_nhien(), HC.nap_cap(), HC.nap_cao_cu(), HC.nap_bo_moi()
    moi = {bo: nap_bo(bo) for bo in BO}
    nhom_cap = set(C["nhom"])
    if kiem:
        N["app_ns"] = np.isin(N["ids"], sorted(app_truoc_0112()))
    else:
        C["giu"] = C["giu"] | np.array([s == "en_cu" and GR.la_giu_rieng(g) for s, g in zip(C["nguon"], C["nhom"])])
    print("nhom cap bi bo (giu rieng):", {s: len(set(C["nhom"][C["giu"] & (C["nguon"] == s)])) for s in sorted(set(C["nguon"]))}, flush=True)
    with open(os.path.join(BASE, "data_labels", "v6", "p2x_caoen", "manifest.json"), encoding="utf-8") as fh:
        if nhom_cap & {str(e["meta"].get("person")) for e in json.load(fh)}:
            raise SystemExit("nhom p2x_caoen co trong du lieu cap: khong con la nguon chua thay")
    with open(HC.PKL, "rb") as fh:
        cu = pickle.load(fh)
    cot, n_pca = HC.DAC_TRUNG[DT]
    diem, tn = {}, {}
    for dau in HC.DAU:
        diem[dau], lech, p_tn = {}, [], np.zeros(len(N["ids"]))
        for k in range(5):
            mn, yn, mc, yc = HC.tap_hoc(N, C, dau, THEM, k)
            m = H2.fit_final(np.concatenate([N["X"][mn][:, cot], C["X"][mc][:, cot]]), np.concatenate([yn[mn], yc[mc]]), n_pca)
            te = np.flatnonzero(N["fold"] == k)
            p_tn[te] = H2.predict_final(m, N["X"][te][:, cot])
            lech.append(np.abs(p_tn[te] - cu[dau][BIEN]["n"][te]))
            for ten, D_ in (("s", S), ("m", B)):
                te = np.flatnonzero(D_["fold"] == k)
                if len(te):
                    p = H2.predict_final(m, D_["X"][te][:, cot])
                    lech.append(np.abs(p - cu[dau][BIEN][ten][te]))
                    diem[dau].update({str(D_["ids"][i]): float(x) for i, x in zip(te, p)})
            for ids, X, fold in moi.values():
                te = np.flatnonzero(fold == k)
                if len(te):
                    diem[dau].update({ids[i]: float(x) for i, x in zip(te, H2.predict_final(m, X[te][:, cot]))})
            print(f"{dau} fold {k} xong ({time.time() - t0:.0f} s)", flush=True)
        v = np.concatenate(lech)
        print(f"{dau}: lech so voi diem da luu: trung vi {np.median(v):.4f}, p99 {np.quantile(v, 0.99):.4f}, max {v.max():.4f}", flush=True)
        if kiem and np.quantile(v, 0.99) > SAI_SO:
            raise SystemExit("hoc lai khong tai tao duoc diem da luu")
        tn[dau] = {str(i): float(x) for i, x in zip(N["ids"], p_tn)}
    if kiem:
        return 0
    with open(OUT + ".tmp", "wb") as fh:
        pickle.dump({"diem": diem, "tu_nhien": tn}, fh)
    os.replace(OUT + ".tmp", OUT)
    print("->", OUT, {d: len(v) for d, v in diem.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
