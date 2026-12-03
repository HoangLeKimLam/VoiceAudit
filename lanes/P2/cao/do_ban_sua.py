# -*- coding: utf-8 -*-
"""P2 — DO tren ban sua 02 / 03 dung tu host moi (p2x_caovisua) va BO DOI CHUNG cong cu 02 (p2x_doichung02). Chi doc ket qua e2e.

A. Doi chung cong cu: tung tep 02 ca tep cua scrapevi (cong cu cua nhom) so voi ban P2 lam lai (cung host, cung ho, cung tham so):
   diem dau ca tep cua san pham va nhan he thong co gan nhau khong? -> ban sua 02 cua bo moi co doc duoc nhu ban cua nhom khong.
B. Muc bat (Req 2) tren NHOM KENH MOI theo tung loai, canh so tren nhom kenh cu. Voi loai 02 co ba cot: nhom cu / cong cu nhom,
   nhom cu / cong cu P2 dung lai, nhom moi / cong cu P2 dung lai -> tach «khac cong cu» khoi «khac nhom kenh».
«Bat» = tep da sua bi gan 02 / 03 (nhu cac bao cao truoc); tep K1 tra 04 van nam trong mau so. Khoang 95 % lay mau lai theo nhom kenh.
Bo cao la tap kiem thu: so tham do.

  python lanes/P2/cao/do_ban_sua.py [--tag-moi _p2_caovisua2_gpu] [--tag-dc _p2_doichung02b_gpu] [--tag-cu _p2_scrape_all_gpu]
  python lanes/P2/cao/do_ban_sua.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Callable

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import vu_oan_caovi as V  # noqa: E402

BAT = ("02", "03")
DAU = {"giong_toan_cuc": "giong", "nen_toan_cuc": "nen"}
LOAI = ("giong_toan_cuc", "giong_cuc_bo", "nen_toan_cuc", "nen_cuc_bo", "xoa_loi", "ghep_thay", "ghep_chen")
LOAI_02 = LOAI[:4]
LOAI_GHEP = ("ghep_thay", "ghep_chen")
HO_KHAC_CACH_GOI = ("V3",)          # cung thu vien nhung song am ban P2 khac ban nhom (ra soat 29/11) -> bao rieng
NOI_CHO = {"cung_ban_ghi": "cùng bản ghi", "ban_ghi_khac": "bản ghi khác"}


def manifest(bo: str) -> list[dict]:
    with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def bat(r: dict) -> bool:
    return r["got"] in BAT


def o(rows: list[dict], dem: Callable[[dict], bool]) -> str:
    """«k/n = x % (khoang 95 % theo nhom kenh)»."""
    if not rows:
        return "—"
    k = sum(dem(r) for r in rows)
    lo, hi = V.ci_nhom(rows, lambda r: r["person"], dem)
    return f"{k}/{len(rows)} = {100 * k / len(rows):.1f} % ({100 * lo:.1f}–{100 * hi:.1f})"


def gan_thao_tac(rows: list[dict], man: list[dict]) -> list[dict]:
    """Them vao moi dong e2e: ho cong cu va noi lay doan cho (tu thao tac dau tien trong manifest). Dong khong co trong manifest giu None."""
    tt = {e["id"]: (e["meta"].get("edits") or [{}])[0] for e in man}
    return [{**r, "ho": tt.get(r["id"], {}).get("family"), "donor": tt.get(r["id"], {}).get("donor_where")} for r in rows]


def trung_binh_loai(rows: list[dict], loai: tuple[str, ...], dem: Callable[[dict], bool]) -> str:
    """Trung binh DEU theo loai cua ti le (khong gop tep: so tep moi loai o hai bo khac nhau)."""
    ti = [sum(dem(r) for r in rs) / len(rs) for rs in ([r for r in rows if r["kind"] == k] for k in loai) if rs]
    return f"{100 * sum(ti) / len(ti):.1f} % (trung bình {len(ti)} loại)" if ti else "—"


def ghep_cap(man_dc: list[dict], dc: dict[str, dict], cu: dict[str, dict]) -> list[dict]:
    """Cap (tep cua nhom, ban P2 lam lai) co ca hai dong e2e (ham thuan)."""
    out = []
    for e in man_dc:
        ed = e["meta"]["edits"][0]
        a, b = cu.get(ed.get("doi_chung_cua")), dc.get(e["id"])
        if a is None or b is None or not a.get("head") or not b.get("head"):   # K1 tra 04 -> khong co diem dau ca tep
            continue
        out.append({"loai": e["kind"], "ho": ed["family"], "nhom": a, "p2": b})
    return out


def tuong_quan(x: list[float], y: list[float]) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")


def dong_cap(ten: str, cap: list[dict], dau: str) -> str:
    if not cap:
        return f"| {ten} | 0 | — | — | — | — | — | — | — |"
    sa, sb = [c["nhom"]["head"][dau] for c in cap], [c["p2"]["head"][dau] for c in cap]
    ba, bb = np.array([bat(c["nhom"]) for c in cap]), np.array([bat(c["p2"]) for c in cap])
    d = np.array(sb) - np.array(sa)
    return (f"| {ten} | {len(cap)} | {np.mean(sa):.3f} | {np.mean(sb):.3f} | {d.mean():+.3f} | {np.abs(d).mean():.3f} | {tuong_quan(sa, sb):.2f} | "
            f"{int(ba.sum())} → {int(bb.sum())} ({100 * ba.mean():.0f} → {100 * bb.mean():.0f} %) | {int((ba & ~bb).sum())} / {int((~ba & bb).sum())} |")


def bang_doi_chung(cap: list[dict], bo_qua: dict) -> list[str]:
    L = ["## A. Đối chứng công cụ 02: bản của nhóm so với bản P2 làm lại (cùng host, cùng họ, cùng tham số)\n",
         "Điểm = điểm đầu cả tệp tương ứng của sản phẩm (đổi giọng / khử ồn). «Chỉ nhóm / chỉ P2»: số cặp mà chỉ một bản bị hệ thống gán 02 / 03.\n",
         "| Loại · họ | Cặp | Điểm TB bản nhóm | Điểm TB bản P2 | Lệch TB | Lệch tuyệt đối TB | Tương quan | Bị bắt: nhóm → P2 | Chỉ nhóm / chỉ P2 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for loai, dau in DAU.items():
        cl = [c for c in cap if c["loai"] == loai]
        L.append(dong_cap(f"**{loai}**", cl, dau))
        if any(c["ho"] in HO_KHAC_CACH_GOI for c in cl):
            L.append(dong_cap(f"**{loai}, không kể {', '.join(HO_KHAC_CACH_GOI)}**", [c for c in cl if c["ho"] not in HO_KHAC_CACH_GOI], dau))
        for ho in sorted({c["ho"] for c in cl}):
            L.append(dong_cap(f"{loai} · {ho}", [c for c in cl if c["ho"] == ho], dau))
    L.append(f"\nKhông làm lại được: {bo_qua or 'không'} (`khong_co_ho_*`: họ không có trên máy; `khong_ghi_thao_tac`: tệp khử ồn ứng dụng đã đổi nhãn 01; "
             "`khong_dat_qc_*`: bản làm lại không qua cổng QC của P2).")
    L.append(f"Họ {', '.join(HO_KHAC_CACH_GOI)}: cùng thư viện và cùng độ dịch cao độ đo được, nhưng sóng âm bản P2 khác bản nhóm (tương quan trung vị 0,19; "
             "các họ khác ≥ 0,999, N5 0,998 — số của lượt rà soát mã 29/11). Nhóm gọi thư viện theo cách P2 chưa lần ra; đọc riêng.")
    return L


def bang_bat(moi: list[dict], cu: list[dict], dc: list[dict], ho_p2: set[str]) -> list[str]:
    L = ["\n## B. Mức bắt (Req 2) theo loại: nhóm kênh cũ so với nhóm kênh MỚI\n",
         "Loại 03 dựng bằng đúng hàm của nhóm ở cả hai bộ. Loại 02 của bộ mới dùng công cụ P2 dựng lại; cột «nhóm cũ · công cụ nhóm» chỉ tính các họ công cụ "
         f"P2 cũng có ({', '.join(sorted(ho_p2))}; bỏ N4, N7) và chỉ tệp nhãn 02 / 03. Cột giữa (nhóm cũ, công cụ P2) là mốc so đúng nhất cho cột phải; "
         "bộ đối chứng chỉ có loại cả tệp. Ngoặc: khoảng 95 % theo nhóm kênh (bộ cũ chỉ 8 nhóm nên khoảng rộng).\n",
         "| Loại | Nhóm CŨ · công cụ nhóm (`scrapevi`) | Nhóm CŨ · công cụ P2 (đối chứng) | Nhóm MỚI (`p2x_caovisua`) | Nhóm mới: ra 04 | Nhóm mới: số nhóm |", "|---|---|---|---|---|---|"]

    def dong(ten: str, a: list[dict], b: list[dict] | None, c: list[dict]) -> str:
        return (f"| {ten} | {o(a, bat)} | {o(b, bat) if b is not None else '—'} | **{o(c, bat)}** | "
                f"{sum(r['got'] == '04' for r in c)}/{len(c)} | {len({r['person'] for r in c})} |")

    for loai in LOAI:
        a, b, c = ([r for r in rs if r["kind"] == loai] for rs in (cu, dc, moi))
        L.append(dong(loai, a, b if loai in DAU else None, c))
        if loai in LOAI_GHEP:
            for khoa, ten in NOI_CHO.items():
                L.append(dong(f"{loai} · đoạn chèn từ {ten}", [r for r in a if r["donor"] == khoa], None, [r for r in c if r["donor"] == khoa]))
    for ten, ks in (("Loại 03, trung bình đều theo loại", LOAI[4:]), ("Loại 02, trung bình đều theo loại", LOAI_02), ("**Tất cả, trung bình đều theo loại**", LOAI)):
        L.append(f"| {ten} | {trung_binh_loai(cu, ks, bat)} | — | **{trung_binh_loai(moi, ks, bat)}** | — | — |")
    return L


def selftest() -> None:
    row = lambda got, s: {"got": got, "head": {"giong": s}, "person": "p"}   # noqa: E731
    man = [{"id": "d0", "kind": "giong_toan_cuc", "meta": {"edits": [{"family": "V1", "doi_chung_cua": "c0"}]}},
           {"id": "d1", "kind": "giong_toan_cuc", "meta": {"edits": [{"family": "V2", "doi_chung_cua": "khong_co"}]}}]
    man.append({"id": "d2", "kind": "giong_toan_cuc", "meta": {"edits": [{"family": "V1", "doi_chung_cua": "c2"}]}})
    cap = ghep_cap(man, {"d0": row("02", 0.9), "d1": row("02", 0.9), "d2": {"got": "04", "head": None, "person": "p"}}, {"c0": row("02", 0.8), "c2": row("02", 0.7)})
    assert len(cap) == 1 and cap[0]["ho"] == "V1" and cap[0]["nhom"]["head"]["giong"] == 0.8
    assert "| 1 | 0.800 | 0.900 | +0.100 | 0.100 |" in dong_cap("x", cap, "giong") and dong_cap("x", [], "giong").startswith("| x | 0 |")
    assert np.isnan(tuong_quan([1.0], [2.0])) and abs(tuong_quan([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) - 1.0) < 1e-9
    assert o([], lambda r: True) == "—"
    rs = gan_thao_tac([{"id": "a", "kind": "ghep_thay", "got": "03"}, {"id": "b", "kind": "xoa_loi", "got": "01"}, {"id": "z", "kind": "xoa_loi", "got": "03"}],
                      [{"id": "a", "meta": {"edits": [{"donor_where": "cung_ban_ghi"}]}}, {"id": "b", "meta": {"edits": []}}])
    assert rs[0]["donor"] == "cung_ban_ghi" and rs[1]["ho"] is None and rs[2]["donor"] is None
    assert trung_binh_loai(rs, ("ghep_thay", "xoa_loi", "khong_co"), bat) == "75.0 % (trung bình 2 loại)"
    print("selftest dat")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["selftest"]:
        selftest()
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag-moi", default="_p2_caovisua2_gpu")
    ap.add_argument("--tag-dc", default="_p2_doichung02b_gpu")
    ap.add_argument("--tag-cu", default="_p2_scrape_all_gpu")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "cao", "KET_QUA_BAN_SUA.md"))
    a = ap.parse_args()
    import cong_cu_02 as C2
    ho_p2 = set(C2.HO_GIONG + C2.HO_NEN)
    man_dc = manifest("p2x_doichung02")
    moi, dc = gan_thao_tac(V.doc(a.tag_moi), manifest("p2x_caovisua")), gan_thao_tac(V.doc(a.tag_dc), man_dc)
    cu_tat = gan_thao_tac(V.doc(a.tag_cu), manifest("scrapevi"))
    # bo cu: chi tep tieng Viet da sua, nhan 02 / 03 (bo tep khu on ung dung da doi nhan 01), va voi loai 02 chi cac ho P2 cung co
    cu = [r for r in cu_tat if r["set"] == "scrapevi" and r["kind"] in LOAI and r["exp"] != "01" and (r["kind"] not in LOAI_02 or r["ho"] in ho_p2)]
    k1_04 = {ten: sum(r.get("k1") == "04" for r in rs) for ten, rs in (("moi", moi), ("doi_chung", dc), ("cu", cu))}
    with open(os.path.join(BASE, "data_labels", "v6", "p2x_doichung02", "thong_ke.json"), encoding="utf-8") as fh:
        bo_qua = json.load(fh)["bo_qua"].get("doi_chung", {})
    cap = ghep_cap(man_dc, {r["id"]: r for r in dc}, {r["id"]: r for r in cu_tat})
    L = ["# Bản sửa 02 / 03 trên nhóm kênh mới và đối chứng công cụ 02 — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/cao/do_ban_sua.py`. Lượt chấm: v9F, điểm F, ngưỡng theo độ dài, GPU fp32 (`{a.tag_moi}`, `{a.tag_dc}`, `{a.tag_cu}`). "
         f"Tệp tính: bộ mới {len(moi)}, đối chứng {len(dc)}, `scrapevi` đã sửa {len(cu)}. Tệp K1 trả 04 (vẫn nằm trong mẫu số, tính là không bắt): "
         f"mới {k1_04['moi']}, đối chứng {k1_04['doi_chung']}, cũ {k1_04['cu']}.\n"]
    n_cap = sum(1 for e in man_dc if e["meta"]["edits"][0].get("doi_chung_cua") in {r["id"] for r in cu_tat})
    L.append(f"Bảng A: {len(cap)} / {n_cap} cặp có điểm ở cả hai bản (bỏ cặp có một bản bị K1 trả 04).\n")
    L += bang_doi_chung(cap, bo_qua) + bang_bat(moi, cu, dc, ho_p2)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
