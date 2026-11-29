# -*- coding: utf-8 -*-
"""sinh_o 15/11: dem lai cac o B1-B6, B9 (cach dem nhu PHU_DU_LIEU_P4_1211 §0) tren MOI manifest P4 + natvi / naten / amilong.
TRUOC = bo cac bo cua sinh_o; SAU = tinh ca bo cua sinh_o. Tep dem mot lan theo duong dan wav; bo ban ghi co tam_loai / chinh_sach /
ngoai_pham_vi / meta.lockbox; bo bo gop (p4_hoc_khop, p4_hoc_tepdai_vi, p4_dieukien_smoke). O DAT khi >= 10 tep va >= 5 nguoi.
  .venv/bin/python -X utf8 -B -m experts.P4.thay_nguoi.sinh_o.dem_o > lanes/P4/thay_nguoi_1115/dem_o_sinh_o.md"""
from __future__ import annotations

import collections
import glob
import json
import os

from experts.P4.thay_nguoi.sinh_o.loi import BASE

CUA_TOI = {"p4_haikenh", "p4_haimicro_vi_mophong", "p4_vitri_gan", "p4_sau_sua", "p4_trung_loi"}
BO_GOP = {"p4_hoc_khop", "p4_hoc_tepdai_vi", "p4_dieukien_smoke"}
SUB_OP = {"thay_that": "ghep_thay", "chen_that": "ghep_chen", "cat_bo": "xoa_loi"}
COT = [(op, lg) for op in ("ghep_thay", "ghep_chen", "xoa_loi") for lg in ("vi", "en")]


def o_cua(r: dict) -> set:
    """Tap (o) ma ban ghi thuoc ve (moi phan tu: (o, op))."""
    m = r["meta"]
    eds = [e for e in m.get("edits") or [] if e.get("level2") == "03_ghep_giong_that"]
    ops = {e.get("op") or SUB_OP.get(e.get("sub")) for e in eds} - {None}
    if not ops:
        return set()
    out = set()
    add = lambda o, opset=ops: out.update((o, op) for op in opset)  # noqa: E731
    hk = m.get("hai_kenh")
    if hk == "giong_het":
        add("B1 hai kênh giống hệt")
    if hk == "hai_micro":
        if any(e.get("ben") in ("trai", "phai") for e in eds):
            add("B1 hai micro — sửa một kênh")
        if any(e.get("ben") == "ca_hai" for e in eds):
            add("B1 hai micro — sửa cả hai kênh")
        if m.get("mo_phong"):
            add("B1 hai micro (trong đó MÔ PHỎNG)")
    iv = sorted(((e["joint"], e["joint"]) if (e.get("op") or SUB_OP.get(e.get("sub"))) == "xoa_loi" and "joint" in e else (e["start"], e["end"]), e) for e in eds)
    for (p, ep), (q, eq) in zip(iv, iv[1:]):
        if q[0] - p[1] < 1.0:
            add("B3 hai chỗ sát nhau < 1 s", {ep.get("op") or SUB_OP.get(ep.get("sub")), eq.get("op") or SUB_OP.get(eq.get("sub"))})
            if all((e.get("op") or SUB_OP.get(e.get("sub"))) == "xoa_loi" for e in (ep, eq)):
                add("B3 hai chỗ XOÁ cách < 1 s", {"xoa_loi"})
    tam = sorted(e.get("joint", (e["start"] + e["end"]) / 2) for e in eds)
    if any(tam[i + 2] <= 14 * int(tam[i] // 14) + 16 for i in range(len(tam) - 2)):
        add("B2 3 chỗ sửa trong 1 khúc 16 s")
    dk = (m.get("dieu_kien") or {}).get("loai")
    cond = m.get("cond") if isinstance(m.get("cond"), dict) else {}
    if dk in ("nen_nhac", "nen_tv") or cond.get("truc") in ("tv", "nhac"):
        add("B4 nhạc / TV nền 5–10 %")
    if dk == "muc_thap":
        add("B5 mức −40…−26 dBFS")
    if dk == "cat_dinh":
        add("B5 cắt đỉnh ≤ 1 %")
    if dk == "toc_do":
        add("B5 tốc độ ± 5 %")
    if any("dtx" in str(v).lower() for v in (r.get("cfg"), m.get("kenh"), m.get("kenh_tach"), dk)):
        add("B6 DTX")
    if any((e.get("op") or SUB_OP.get(e.get("sub"))) == "ghep_thay" and (e.get("loi_chen_trung_goc") or (e.get("removed") and e.get("removed") == e.get("inserted")))
           for e in eds):
        add("B9 lời chèn trùng lời gốc", {"ghep_thay"})
    return out


def dem() -> tuple[dict, dict]:
    T, S = collections.defaultdict(set), collections.defaultdict(set)    # (o, op, lang) -> {(wav, person)}
    seen = set()
    mfs = sorted(glob.glob(os.path.join(BASE, "data_labels/v6/p4_*/manifest.json"))) + [os.path.join(BASE, f"data_labels/v6/{s}/manifest.json") for s in ("natvi", "naten", "amilong")]
    for mf in mfs:
        bo = mf.split(os.sep)[-2]
        if bo in BO_GOP:
            continue
        for r in json.load(open(mf, encoding="utf-8")):
            m = r["meta"]
            if any(m.get(f) for f in ("tam_loai", "chinh_sach", "ngoai_pham_vi", "lockbox")) or r["wav"] in seen:
                continue
            seen.add(r["wav"])
            for o, op in o_cua(r):
                k = (o, op, m.get("lang"))
                S[k].add((r["wav"], m.get("person")))
                if bo not in CUA_TOI:
                    T[k].add((r["wav"], m.get("person")))
    return T, S


def o_str(v: set) -> str:
    n, p = len(v), len({x[1] for x in v})
    return f"{n} / {p} {'ĐẠT' if n >= 10 and p >= 5 else '**THIẾU**'}"


def main() -> None:
    T, S = dem()
    hang = sorted({k[0] for k in S}, key=lambda o: (o.split()[0], o))
    print("| ô | " + " | ".join(f"{op.replace('ghep_', '').replace('xoa_loi', 'xoá')} {lg}" for op, lg in COT) + " |")
    print("|---|" + "---|" * len(COT))
    for o in hang:
        for nhan, D in (("trước", T), ("sau", S)):
            print(f"| {o} — {nhan} | " + " | ".join(o_str(D.get((o, op, lg), set())) if not (o.startswith("B9") and op != "ghep_thay")
                                                    and not (o.startswith("B3 hai chỗ XOÁ") and op != "xoa_loi") else "—" for op, lg in COT) + " |")


if __name__ == "__main__":
    assert o_cua({"meta": {"edits": [{"level2": "03_ghep_giong_that", "op": "xoa_loi", "start": 1, "end": 1.5, "joint": 1.25},
                                     {"level2": "03_ghep_giong_that", "op": "xoa_loi", "start": 1.5, "end": 2.0, "joint": 1.75}]}, "cfg": "goc"}) >= {("B3 hai chỗ XOÁ cách < 1 s", "xoa_loi")}
    main()
