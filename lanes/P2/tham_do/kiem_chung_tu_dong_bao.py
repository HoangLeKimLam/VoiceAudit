# -*- coding: utf-8 -*-
"""THAM DO (P2, 26/11): dac diem cua DONG BAO (so dong, bien vuot nguong, do dai, co dong ca tep, do dai tep) co tach duoc tep THAT bi vu oan
khoi tep DA SUA bi bat dung khong? Doc ho so cua luot e2e tren scrapevi / scrapeen (ca tep that lan tep sua). Logistic, chia theo fold nhom kenh.
scrape* la tap kiem thu: day chi la phep do «tran» cua huong «kiem chung canh bao bang dac diem dong», KHONG phai ket qua nop.

  python lanes/P2/tham_do/kiem_chung_tu_dong_bao.py [--tag _p2_scrape_all_gpu]"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402

FA = ("02", "03")
TEN = ("so dong", "bien vuot nguong lon nhat", "log tong do dai dong doan", "so dong ca tep", "log do dai tep", "bien vuot nguong trung binh")


def dac_trung(ops: list[dict], dur: float) -> list[float]:
    mg = [(t.get("diem") or {}).get("bien_vuot_nguong") or 0.0 for t in ops]
    du = [t["ket_thuc_s"] - t["bat_dau_s"] for t in ops if t.get("pham_vi") == "một đoạn"]
    return [len(ops), max(mg), float(np.log1p(sum(du))), sum(t.get("pham_vi") != "một đoạn" for t in ops), float(np.log(dur)), float(np.mean(mg))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="_p2_scrape_all_gpu")
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from v6.boundary import detect as D
    sys.stdout.reconfigure(encoding="utf-8")
    all_rows = json.load(open(os.path.join(BASE, ".tmp_v6", "results", f"e2e_v9F{a.tag}.json"), encoding="utf-8"))["rows"]
    rows = {r["id"]: r for r in all_rows}
    root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{a.tag}_s0of1")
    n_real = sum(r["exp"] == "01" and r["k1"] not in ("04", "tu_choi") for r in all_rows)
    n_sua = sum(r["exp"] != "01" and r["k1"] not in ("04", "tu_choi") for r in all_rows)
    X, y, g, lang = [], [], [], []
    for s in ("scrapevi", "scrapeen"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            r = rows.get(e["id"])
            if r is None or r["got"] not in FA:
                continue
            ops = json.load(open(os.path.join(root, e["id"], "ho_so.json"), encoding="utf-8"))["output_chinh"]["thao_tac"]
            X.append(dac_trung(ops, r["dur"]))
            y.append(int(r["exp"] != "01"))
            g.append(D.person_fold(e["meta"]))
            lang.append(s[-2:])
    X, y, g, lang = np.array(X), np.array(y), np.array(g), np.array(lang)
    print(f"tep bi gan 02 / 03: {len(y)} · that (vu oan) {int((y == 0).sum())} · da sua (dung) {int(y.sum())}")
    for j, n in enumerate(TEN):
        auc = roc_auc_score(y, X[:, j])
        print(f"  rieng «{n}»: AUC {max(auc, 1 - auc):.3f} · trung vi that {np.median(X[y == 0, j]):.2f} / sua {np.median(X[y == 1, j]):.2f}")
    p = np.zeros(len(y))
    for f in sorted(set(g)):
        tr, te = g != f, g == f
        p[te] = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    print(f"ket hop: AUC {roc_auc_score(y, p):.3f} · vi {roc_auc_score(y[lang == 'vi'], p[lang == 'vi']):.3f} · en {roc_auc_score(y[lang == 'en'], p[lang == 'en']):.3f}")
    for q in (0.05, 0.10, 0.20, 0.30):
        keep = p >= np.quantile(p[y == 1], q)
        print(f"  bac {q:.0%} tep sua diem thap nhat: vu oan {int((y == 0).sum())} -> {int(((y == 0) & keep).sum())}/{n_real} = {((y == 0) & keep).sum() / n_real:.3f}"
              f" · tep sua bi bat {int(y.sum())} -> {int(((y == 1) & keep).sum())}/{n_sua} = {((y == 1) & keep).sum() / n_sua:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
