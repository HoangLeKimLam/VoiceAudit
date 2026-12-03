# -*- coding: utf-8 -*-
"""Ap quyet dinh P0 01/12 (sua quyet dinh 18): khu on MOT DOAN (du nhe, WebRTC N7) la 02_nen_cuc_bo, khong con la 01.

Doc danh sach P0 gui (doi_lai_02_khu_on_mot_doan_0112.tsv: cot bo, id), sua manifest natvi / naten trong may:
  level1 -> ['02_ai_hau_ky'], level2 -> ['02_nen_cuc_bo'], edits <- edits_khong_tinh (bo truong ly_do), xoa edits_khong_tinh,
  ghi meta.doi_nhan = {ngay, ly_do}. Ban cu chep nguyen vao data_labels/v6/_quarantine/<bo>_manifest_truoc_0112.json, nhat ky
  data_labels/v6/_quarantine/doi_nhan_0112.jsonl. Chi sua ban ghi CO trong danh sach va dang la 01 voi edits_khong_tinh nen_cuc_bo.
CLI: python lanes/P2/nguong_gop/doi_nhan_0112.py <tsv> [--chay]     (khong --chay: chi dem, khong ghi)
     python lanes/P2/nguong_gop/doi_nhan_0112.py selftest"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LAB = os.path.join(BASE, "data_labels", "v6")
QUAR = os.path.join(LAB, "_quarantine")
NGAY = "2026-12-01"
LY_DO = "P0 01/12 sua quyet dinh 18: khu on mot doan (du nhe) = 02_nen_cuc_bo; chi khu on CA TEP mac dinh cua ung dung moi la 01"


def doc_ds(tsv: str) -> dict[str, set[str]]:
    """{bo: {id}} tu tep TSV cua P0 (ham thuan tren noi dung tep)."""
    out: dict[str, set[str]] = {}
    with open(tsv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            out.setdefault(r["bo"], set()).add(r["id"])
    return out


def doi_mot(it: dict) -> dict | None:
    """Ban ghi moi (ban sao) neu can doi, None neu khong hop le de doi (ham thuan, khong sua dau vao)."""
    m = it.get("meta", {})
    ek = m.get("edits_khong_tinh") or []
    if not m.get("level1", [""])[0].startswith("01") or not ek or m.get("edits") or any(e.get("level2") != "02_nen_cuc_bo" for e in ek):
        return None
    edits = [{k: v for k, v in e.items() if k != "ly_do"} for e in ek]
    meta = {k: v for k, v in m.items() if k != "edits_khong_tinh"}
    meta.update(level1=["02_ai_hau_ky"], level2=["02_nen_cuc_bo"], edits=edits, doi_nhan={"ngay": NGAY, "ly_do": LY_DO})
    return {**it, "meta": meta}


def xu_ly(bo: str, ids: set[str], chay: bool) -> dict:
    p = os.path.join(LAB, bo, "manifest.json")
    with open(p, encoding="utf-8") as fh:
        items = json.load(fh)
    moi, doi, bo_qua = [], [], []
    for it in items:
        if it["id"] in ids:
            x = doi_mot(it)
            if x is None:
                bo_qua.append(it["id"])
                moi.append(it)
                continue
            doi.append(it["id"])
            moi.append(x)
        else:
            moi.append(it)
    thieu = sorted(ids - {it["id"] for it in items})
    if len(moi) != len(items):
        raise SystemExit(f"{bo}: so ban ghi doi {len(items)} -> {len(moi)}, khong ghi")
    if chay and doi:
        os.makedirs(QUAR, exist_ok=True)
        sao = os.path.join(QUAR, f"{bo}_manifest_truoc_0112.json")
        if os.path.exists(sao):
            raise SystemExit(f"da co ban sao {sao} - khong ghi de (da chay roi?)")
        shutil.copy2(p, sao)
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(moi, fh, ensure_ascii=False)
        os.replace(tmp, p)
        with open(os.path.join(QUAR, "doi_nhan_0112.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"bo": bo, "manifest": p, "ban_cu": sao, "n_doi": len(doi), "ngay": NGAY, "ly_do": LY_DO}, ensure_ascii=False) + "\n")
    return {"bo": bo, "doi": len(doi), "bo_qua": bo_qua, "thieu_trong_manifest": len(thieu)}


def selftest() -> None:
    it = {"id": "a", "meta": {"level1": ["01_nguyen_ban"], "level2": [], "edits": [],
                              "edits_khong_tinh": [{"level2": "02_nen_cuc_bo", "start": 1.0, "end": 2.0, "ly_do": "qd18"}]}}
    x = doi_mot(it)
    assert x["meta"]["level1"] == ["02_ai_hau_ky"] and x["meta"]["level2"] == ["02_nen_cuc_bo"]
    assert x["meta"]["edits"] == [{"level2": "02_nen_cuc_bo", "start": 1.0, "end": 2.0}] and "edits_khong_tinh" not in x["meta"]
    assert "edits_khong_tinh" in it["meta"] and it["meta"]["level1"] == ["01_nguyen_ban"]           # khong sua dau vao
    toan = {"id": "b", "meta": {"level1": ["01_nguyen_ban"], "edits_khong_tinh": [{"level2": "02_nen_toan_cuc"}]}}
    assert doi_mot(toan) is None                                                                    # khu on ca tep giu 01
    assert doi_mot({"id": "c", "meta": {"level1": ["02_ai_hau_ky"]}}) is None
    print("doi_nhan_0112 selftest dat")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("tsv")
    ap.add_argument("--chay", action="store_true")
    a = ap.parse_args()
    ds = doc_ds(a.tsv)
    for bo in ("natvi", "naten"):
        print(xu_ly(bo, ds.get(bo, set()), a.chay))
    print("bo khong co manifest trong may (aug / chain / cover - khong co trong goi P2):", {b: len(v) for b, v in ds.items() if b not in ("natvi", "naten")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
