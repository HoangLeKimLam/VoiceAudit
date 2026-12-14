# -*- coding: utf-8 -*-
"""THAM DO (P2, 14/12): muc bat ban sua 02 / 03 tieng Anh tren 47 NHOM KENH MOI (p2x_caoensua, dung tu host p2x_caoen bang
lanes/P2/cao/dung_ban_sua.py) so voi ban sua scrapeen cu (12 nhom ngoai phan giu rieng), duoi ba cach dat nguong cua
lanes/P2/tham_do/diem_van_hanh.py (tu nhien, «max» 3 bo, «max» 4 bo) o ngan sach F va ns3.

Vi sao: thu de nghi P0 chot «max» o ns3 tinh «bat ban sua en» chi tren scrapeen (12 nhom, 251 tep, cong cu cua nhom). Bo moi cho
mot phep do Req 2 ngoai doi tren nhom kenh chua mo hinh nao thay, gap ~5 lan so tep (1 298 so voi 251).

Luat tinh (giong diem_van_hanh.la_sua): tep exp 02 / 03, khong K1 04, khong giu rieng; «bat» = nhan giai ma lai thuoc 02 / 03.
p2x_caoen chua co luat giu rieng cua P0 -> bao hai dong: moi nhom, va bo cac nhom ma luat crc32 cua giu_rieng.py se giu rieng.
Nhom cua p2x_caoensua cung la nhom cua p2x_caoen; o «max», 4 bo nguong fold k co tep goc cua cac nhom caoen khac fold (cung nguon),
nen so do lac quan hon mot nguon that su chua thay. Loai 02 cua bo moi dung cong cu P2 dung lai (khong co ho N4, N7), scrapeen dung
cong cu cua nhom -> so cot cu / moi lech mot phan do cong cu (doi chung tieng Viet: lanes/P2/cao/KET_QUA_BAN_SUA.md).
GPU fp32, tap kiem thu cua ca nhom -> so THAM DO.

Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/bat_sua_en.py
                   .venv/Scripts/python.exe lanes/P2/tham_do/bat_sua_en.py selftest"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diem_van_hanh as DV  # noqa: E402  (nap mo_phong, dat sys.path cho nguong_gop)

MP = DV.MP
TAG_SUA = "_p2_caoensua_gpu"
BO_SUA_MOI = "p2x_caoensua"
OUT_MD = os.path.join(HERE, "KET_QUA_BAT_SUA_EN.md")
LOAI = ("giong_toan_cuc", "giong_cuc_bo", "nen_toan_cuc", "nen_cuc_bo", "xoa_loi", "ghep_thay", "ghep_chen")


def la_sua_en(t, bo: str) -> bool:
    return t.bo == bo and t.exp in DV.ED and t.kind in LOAI and not t.giu and not t.k1_04


def o_bat(teps: list, nhan: dict) -> str:
    """«k/n = x % (khoang 95 % theo nhom kenh)»."""
    if not teps:
        return "—"
    rows = [{"nhom": t.nhom, "x": nhan[t.id][0] in DV.ED} for t in teps]
    k = sum(r["x"] for r in rows)
    return DV.phay(f"{k}/{len(rows)} = {100 * k / len(rows):.1f} %" + MP.ci_nhom(rows, lambda r: r["x"], DV.SEED))


def tb_loai(teps: list, nhan: dict) -> float | None:
    """Trung binh DEU theo loai (so tep moi loai khac nhau giua hai bo)."""
    ti = []
    for k in LOAI:
        xs = [t for t in teps if t.kind == k]
        if xs:
            ti.append(sum(nhan[t.id][0] in DV.ED for t in xs) / len(xs))
    return sum(ti) / len(ti) if ti else None


def tb(v: float | None) -> str:
    return "—" if v is None else DV.phay(f"{100 * v:.1f} %")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import json
    from giu_rieng import la_giu_rieng
    from v6.product import calib as CB
    MP.TAGS = {**MP.TAGS, DV.TAG_EN: (DV.BO_EN,), TAG_SUA: (BO_SUA_MOI,)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    cu = [t for t in teps if la_sua_en(t, "scrapeen") and t.lang == "en"]
    moi_het = [t for t in teps if la_sua_en(t, BO_SUA_MOI)]
    moi = [t for t in moi_het if t.lang == "en"]                       # nhu diem_van_hanh.la_sua: LID phai ra dung ngon ngu
    moi_ngoai = [t for t in moi if not la_giu_rieng(t.nhom)]
    k1 = {b: sum(t.k1_04 for t in teps if t.bo == b and t.exp in DV.ED and not t.giu) for b in ("scrapeen", BO_SUA_MOI)}
    k1["lid_lech"] = len(moi_het) - len(moi)
    k1["lid_lech_cu"] = sum(la_sua_en(t, "scrapeen") and t.lang != "en" for t in teps)
    if not moi:
        raise SystemExit("bo moi rong")
    can = cu + moi
    bo3 = MP.BO_THAT
    cach = {"tn": None, "max3": DV.quan_the(teps, lencal, bo3), "max4": DV.quan_the(teps, lencal, bo3 + (DV.BO_EN,))}
    ctx = MP.tao_ctx()
    KQ: dict = {}
    for ten_ns, ns in MP.NGAN_SACH.items():
        for c, q in cach.items():
            ctx.dat_ngoai(q, "max")
            T = MP.nguong_bang(ctx, ns)
            KQ[(ten_ns, c)] = MP.cham_het(can, lambda t, n: T[(t.lang, t.fold)], False, lencal, calib)
            print(ten_ns, c, "xong", flush=True)
    kiem = L0[0].strip().lstrip("#").strip().split(":", 1)[-1].strip().replace(".", ",")
    L = lap_bang(KQ, cu, moi, moi_ngoai, k1, kiem)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))
    return 0


def lap_bang(KQ: dict, cu: list, moi: list, moi_ngoai: list, k1: dict, kiem: str) -> list[str]:
    nh = lambda xs: len({t.nhom for t in xs})  # noqa: E731
    L = ["# Thăm dò: bắt bản sửa 02 / 03 tiếng Anh trên 47 nhóm kênh mới (`p2x_caoensua`)", "",
         f"Tạo bởi `lanes/P2/tham_do/bat_sua_en.py`. Điểm: e2e GPU fp32 (`_p2_scrape_all_gpu`, `{DV.TAG_EN}`, `{TAG_SUA}` và các lượt của "
         "`mo_phong.TAGS`), giải mã lại bằng `lanes/P2/nguong_gop` (luật điểm, cả 6 kênh) với ba cách đặt ngưỡng của `diem_van_hanh.py`. "
         "**Số thăm dò**: dữ liệu cào là tập kiểm thử của cả nhóm.", "",
         f"- Kiểm công cụ (giải mã ngưỡng sản phẩm): {kiem}.",
         f"- Bản sửa cũ `scrapeen` (công cụ của nhóm; phần còn lại sau khi bỏ nhóm giữ riêng): {len(cu)} tệp / {nh(cu)} nhóm. "
         f"Bản sửa mới `{BO_SUA_MOI}` (công cụ P2 dựng lại, 7 loại × 191): {len(moi)} tệp / {nh(moi)} nhóm; bỏ các nhóm mà luật crc32 "
         f"của `giu_rieng.py` sẽ giữ riêng: {len(moi_ngoai)} tệp / {nh(moi_ngoai)} nhóm. Tệp K1 trả 04 không tính: cũ {k1['scrapeen']}, mới {k1[BO_SUA_MOI]}. "
         f"Tệp LID nhận là tiếng Việt không tính (như `diem_van_hanh.la_sua`): cũ {k1['lid_lech_cu']}, mới {k1['lid_lech']}.",
         "- «Bắt» = nhãn 02 / 03. Ngoặc: khoảng 95 % bootstrap theo nhóm kênh. «TB loại» = trung bình đều của 7 loại.", "",
         "## Tổng", "",
         "| Ngân sách | Ngưỡng | `scrapeen` cũ | `p2x_caoensua` mọi nhóm | `p2x_caoensua` bỏ nhóm giữ riêng (crc32) | TB loại: cũ → mới |",
         "|---|---|---|---|---|---|"]
    for (ns, c), nhan in KQ.items():
        L.append(f"| {ns} | {DV.TEN_CACH[c]} | {o_bat(cu, nhan)} | {o_bat(moi, nhan)} | {o_bat(moi_ngoai, nhan)} | "
                 f"{tb(tb_loai(cu, nhan))} → {tb(tb_loai(moi, nhan))} |")
    for ns in MP.NGAN_SACH:
        L += ["", f"## Theo loại, {ns} (bộ mới: mọi nhóm)", "",
              "| Loại | " + " | ".join(f"cũ · {DV.TEN_CACH[c]} | mới · {DV.TEN_CACH[c]}" for c in ("tn", "max3", "max4")) + " |",
              "|---|" + "---|" * 6]
        for k in LOAI:
            a, b = [t for t in cu if t.kind == k], [t for t in moi if t.kind == k]
            L.append(f"| {k} | " + " | ".join(f"{o_bat(a, KQ[(ns, c)])} | {o_bat(b, KQ[(ns, c)])}" for c in ("tn", "max3", "max4")) + " |")
    L += ["", "Đọc bảng:",
          "- Cột `scrapeen` cũ ở «max» được chấm bằng ngưỡng có chính `scrapeen` (fold khác); bộ mới ở «max», 4 bộ được chấm bằng ngưỡng có "
          "`p2x_caoen` (cùng nguồn, fold khác). Phép so sạch nhất cho «nguồn chưa thấy» là bộ mới ở «tự nhiên» → «max», 3 bộ.",
          "- Cột «bỏ nhóm giữ riêng (crc32)» chỉ là tập giữ riêng thật ở «tự nhiên» và «max», 3 bộ: `p2x_caoen` chưa có luật giữ riêng, nên ở "
          "«max», 4 bộ tệp gốc của các nhóm đó vẫn vào quần thể đặt ngưỡng (chỉ cho fold khác, không cho fold của chính nhóm).",
          "- Loại 02 hai bộ khác công cụ (nhóm so với P2 dựng lại, thiếu họ N4, N7), nên chênh cột cũ / mới ở loại 02 không chỉ do nhóm kênh. "
          "Loại 03 dùng đúng hàm của nhóm ở cả hai bộ.",
          "- Tệp sửa của cùng một video / nhóm không độc lập: khoảng theo nhóm kênh mới là độ bất định đúng.", ""]
    return L


def selftest() -> None:
    T = MP.Tep
    a = T("a", "p2x_caoensua", "02", "giong_toan_cuc", "g1", 1, "en", "02", False, False)
    b = T("b", "p2x_caoensua", "03", "xoa_loi", "g2", 2, "en", "01", False, False)
    c = T("c", "p2x_caoensua", "03", "xoa_loi", "g2", 2, "en", "04", True, False)
    d = T("d", "scrapeen", "01", "nen_toan_cuc", "g3", 3, "en", "01", False, False)
    assert la_sua_en(a, "p2x_caoensua") and not la_sua_en(c, "p2x_caoensua") and not la_sua_en(d, "scrapeen")
    nhan = {"a": ("02", []), "b": ("01", [])}
    assert o_bat([a, b], nhan).startswith("1/2 = 50,0 %") and o_bat([], nhan) == "—"
    assert abs(tb_loai([a, b], nhan) - 0.5) < 1e-9 and tb(None) == "—" and tb(0.5) == "50,0 %"
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main())
