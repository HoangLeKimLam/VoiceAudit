# -*- coding: utf-8 -*-
"""H4 v5a (CONTEXT #248): dung bo hoc data_labels/v6/p4_hoc_r4 tu 1 184 tep "giong sua tay" r4 da sinh (experts/P4/cache/n1112_r4_suatay/hoc/*.wav,
sinh.py: cat o thung nang luong giua hai tu trong loi lien, fade 10 ms p 0,5, donor khac tep cung nguoi p 0,7). Nhan lay tu chinh buoc sinh
(bang ung_r4.pkl: moc ghep y = 1 hai mep, moc xoa yx = 1), do phan giai 20 ms (khung). KHONG sao chep mau sua tay; tep chu = natvi / naten
nguyen_ban that khong VSS, da loai moi tep chu / donor cua p4_suatay_claude + p4_suatay_mophong. Chi de HOC (FT3_THEM), khong cham.
  python experts/P4/n1112/h4_v5a/dung_bo.py   -> data_labels/v6/p4_hoc_r4/{manifest.json, README.md, <kind>/*.wav}"""
from __future__ import annotations

import collections
import json
import os
import pickle
import shutil
import sys

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

SRC = os.path.join(C.P4, "cache", "n1112_r4_suatay")
BO = "p4_hoc_r4"
OUT = os.path.join(KHO, "data_labels", "v6", BO)
KIND = {"thay": "ghep_thay", "chen": "ghep_chen", "xoa": "xoa_loi"}


def main() -> None:
    tab = pickle.load(open(os.path.join(SRC, "ung_r4.pkl"), "rb"))
    items = C.items_nat(keep=("edits", "level2", "lang", "source", "person", "speaker"))
    by = collections.defaultdict(list)
    for k, i in enumerate(tab["id"]):
        by[str(i)].append(k)
    man, bad = [], 0
    for nid, ks in sorted(by.items()):
        host = nid[len("r4h_"):].rsplit("_", 2)[0]; op = str(tab["op"][ks[0]])
        h = items.get(host)
        g = sorted(float(tab["t"][k]) * C.DT for k in ks if tab["y"][k] == 1)
        x = sorted(float(tab["t"][k]) * C.DT for k in ks if tab["yx"][k] == 1)
        if h is None or (op in ("thay", "chen") and len(g) != 2) or (op == "xoa" and len(x) != 1):
            bad += 1; continue
        hm = h["meta"]; kind = KIND[op]
        if op == "xoa":
            e = {"level2": "03_ghep_giong_that", "kind": "segment", "op": "xoa_loi", "sub": "cat_bo", "start": round(x[0] - 0.25, 3), "end": round(x[0] + 0.25, 3),
                 "joint": round(x[0], 3), "deleted_s": round(float(tab["dlen"][ks[0]]), 3)}
        else:
            e = {"level2": "03_ghep_giong_that", "kind": "segment", "op": kind, "sub": "thay_that" if op == "thay" else "chen_that",
                 "start": round(g[0], 3), "end": round(g[1], 3), "donor_where": "cung_nguoi"}
        e.update({"tool": "p4_r4_sinh", "nguoi_sua": "MO_PHONG_may"})
        rel = os.path.join(kind, nid + ".wav"); os.makedirs(os.path.join(OUT, kind), exist_ok=True)
        dst = os.path.join(OUT, rel)
        if not os.path.exists(dst):
            shutil.copy2(os.path.join(SRC, "hoc", nid + ".wav"), dst)
        man.append({"id": nid, "kind": kind, "cfg": "goc", "wav": os.path.join("..", "v6", BO, rel),
                    "meta": {"lang": hm.get("lang"), "source": hm.get("source"), "person": hm.get("person"), "speaker": hm.get("speaker"),
                             "license": None, "url": None, "host_file": host, "vai_tro": "hoc_ft4v5a", "level1": ["03_ghep_chen"],
                             "level2": ["03_ghep_giong_that"], "source_edit": "mo_phong", "bien_the": "r4_giong_suatay",
                             "muc_che_giau": "ky" if bool(tab["muot"][ks[0]]) else None,
                             "thu_thuat": ["cat_o_thung_nang_luong"] + (["fade_10ms"] if bool(tab["muot"][ks[0]]) else []),
                             "edits": [e]}})
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    cnt = collections.Counter((m["kind"], m["meta"]["lang"]) for m in man)
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(
        f"# {BO} — bộ HỌC «giống sửa tay» (P4, 13/11/2026)\n\n"
        "- **Nguồn:** tệp chủ natvi / naten `nguyen_ban` thật (không VSS); giấy phép theo kho gốc của từng tệp chủ. Đã loại mọi tệp chủ / donor của `p4_suatay_claude` và `p4_suatay_mophong`.\n"
        "- **Cách làm:** `experts/P4/n1112/r4_suatay/sinh.py` (seed 1112): cắt ở thung năng lượng ≥ 4 dB giữa hai từ trong lời liền, 1–3 đơn vị; fade 10 ms (p 0,5); "
        "donor khác tệp cùng người (p 0,7); khớp âm lượng (p 0,2). Đặc điểm chọn theo **thống kê mô tả** của bộ sửa tay (không sao chép mẫu).\n"
        "- **Nhãn:** đến từ chính bước sinh (mốc ghép hai mép, mốc nối xoá); độ phân giải 20 ms. Xoá: start / end = joint ± 0,25 s.\n"
        "- **Dùng:** CHỈ để học (FT3_THEM), fold theo người nói của tệp chủ; không dùng chấm / chọn.\n"
        f"- **Số tệp:** {len(man)} ({', '.join(f'{k} {l}: {v}' for (k, l), v in sorted(cnt.items()))}); bỏ {bad} tệp thiếu nhãn.\n"
        "- **Nghe tay:** chưa.\n")
    print(f"{BO}: {len(man)} tep, bo {bad}; {dict(cnt)} -> {OUT}")


if __name__ == "__main__":
    main()
