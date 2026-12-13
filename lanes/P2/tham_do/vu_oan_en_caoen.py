# -*- coding: utf-8 -*-
"""THAM DO (P2, 12/12): them bo ghi am that tieng Anh moi p2x_caoen vao quan the dat nguong 'max'
(lanes/P2/nguong_gop/mo_phong.py) co lam giam vu oan tren ghi am that tieng Anh ngoai doi khong, va co lam mat Req 2 / Req 4 naten khong.

So sanh hai quan the dat nguong ngoai doi cho tieng Anh:
  truoc = scrapeen (nhu bao cao 06/12)    ·    sau = scrapeen + p2x_caoen
Luat diem (che do 'max_diem': ca 6 kenh, ke ca dau ca tep, dung nguong 'max'); ngan sach F va ns3.
Tep do: tep that goc (exp 01, khong giu rieng, khong K1 04) cua scrapeen va p2x_caoen; tep sua cua scrapeen (Req 2 ngoai doi);
OOF naten (Req 4, Req 2) qua fuse9.Ctx9.records — cung thuoc voi req4_natvi_max.py.
Mot tep khong bao gio dat nguong cho chinh fold cua no (quan_the_cao bo fold cua tep). Nhom giu rieng khong vao quan the, khong vao bang.
GPU fp32, tap kiem thu cua ca nhom -> so THAM DO, khong phai so nop. Khong sua mo_phong.py: chi va danh sach bo trong tien trinh nay.

Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/vu_oan_en_caoen.py
                   .venv/Scripts/python.exe lanes/P2/tham_do/vu_oan_en_caoen.py selftest"""
from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from typing import Iterable

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
import mo_phong as MP  # noqa: E402

TAG_MOI = "_p2_caoen3_gpu"   # bo dung lai 13/12 sau lo 5 (379 tep); ban truoc: _quarantine/p2x_caoen_1312 (tag _p2_caoen2_gpu), _1212 (tag _p2_caoen_gpu)
BO_MOI = "p2x_caoen"
OUT_MD = os.path.join(HERE, "KET_QUA_VU_OAN_EN_CAOEN.md")
ED = ("02", "03")
N_BOOT = 1000
SEED = 0


def la_that(t) -> bool:
    return t.exp == "01" and not t.giu and not t.k1_04


def dem(teps: Iterable, nhan: dict) -> tuple[int, int]:
    xs = list(teps)
    return sum(nhan[t.id][0] in ED for t in xs), len(xs)


def ty(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.1f} %".replace(".", ",") if n else "—"


def dam_neu_dat(k: int, n: int, dich: float = 0.08) -> str:
    """In dam chi khi dat dich (ti le <= dich)."""
    s = ty(k, n)
    return f"**{s}**" if n and k / n <= dich else s


def ci_nhom(teps: list, nhan: dict) -> str:
    rows = [{"nhom": t.nhom, "x": nhan[t.id][0] in ED} for t in teps]
    return MP.ci_nhom(rows, lambda r: r["x"], SEED).replace(".", ",")


def lam_nguong(ctx, ngoai: dict, ns: dict) -> dict:
    ctx.dat_ngoai(ngoai, "max")
    return MP.nguong_bang(ctx, ns)


def cham(teps: list, T: dict, lencal: dict, calib: dict) -> dict:
    return MP.cham_het(teps, lambda t, n: T[(t.lang, t.fold)], False, lencal, calib)


def naten(ctx, ns: dict) -> dict[str, tuple[float, int, tuple[float, float]]]:
    from v6.natural import req_check as RC
    rs = [r for r in ctx.records(ns["f03"], ns["freg"], ns["fh"], 0.0) if r["set"] == "v6naten"]
    e = RC.evaluate(rs, clusters=[RC.person_of(r) for r in rs], n_boot=N_BOOT, seed=SEED)
    return {k: (float(e["v"][k]), int(e["n"][k]), tuple(map(float, e["ci"][k]))) for k in ("2", "4")}


def pt(v: float, ci: tuple[float, float]) -> str:
    return f"{100 * v:.1f} % ({100 * ci[0]:.1f}–{100 * ci[1]:.1f})".replace(".", ",")


def bang_fold(ten: str, teps: list, nh_t: dict, nh_s: dict) -> list[str]:
    L = [f"| {ten} — fold | tệp | vu oan trước | vu oan sau |", "|---|---|---|---|"]
    for f in sorted({t.fold for t in teps}):
        xs = [t for t in teps if t.fold == f]
        L.append(f"| {f} | {len(xs)} | {ty(*dem(xs, nh_t))} | {ty(*dem(xs, nh_s))} |")
    return L


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.product import calib as CB
    MP.TAGS = {**MP.TAGS, TAG_MOI: (BO_MOI,)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    moi = [t for t in teps if t.bo == BO_MOI]
    L0, khop = MP.kiem_tai_tao(moi, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham tren bo moi: dung")
    en = [t for t in teps if t.lang == "en"]
    cu_that = [t for t in en if t.bo == "scrapeen" and la_that(t)]
    moi_that = [t for t in moi if la_that(t)]
    sua = [t for t in en if t.bo == "scrapeen" and t.exp in ED and not t.giu and not t.k1_04]
    bo_lid = sum(t.bo == "scrapeen" and t.exp in ED and not t.giu and not t.k1_04 and t.lang != "en" for t in teps)
    moi_khac = [t.id for t in moi if not t.k1_04 and t.lang != "en"]
    if moi_khac:
        raise SystemExit(f"{len(moi_khac)} tep {BO_MOI} khong duoc nhan la tieng Anh: {moi_khac[:5]}")
    ctx = MP.tao_ctx()
    bo_goc = MP.BO_THAT
    q_truoc = MP.quan_the_cao(teps, lencal)
    MP.BO_THAT = bo_goc + (BO_MOI,)
    q_sau = MP.quan_the_cao(teps, lencal)
    MP.BO_THAT = bo_goc
    k0 = next(iter(q_truoc))                                         # moi khoa kenh co cung so tep (mot dong / tep)
    n_q = (sum(l_ == "en" for l_, _, _ in q_truoc[k0]), sum(l_ == "en" for l_, _, _ in q_sau[k0]))
    L = ["# Thăm dò: thêm `p2x_caoen` vào quần thể đặt ngưỡng «max» — vu oan ghi âm thật tiếng Anh", "",
         f"Tạo bởi `lanes/P2/tham_do/vu_oan_en_caoen.py`. Điểm: e2e GPU fp32 (`_p2_scrape_all_gpu`, `{TAG_MOI}`), giải mã lại bằng "
         "`lanes/P2/nguong_gop` (luật điểm, chế độ `max_diem`). **Số thăm dò** — dữ liệu cào là tập kiểm thử của cả nhóm; nhóm giữ riêng "
         "không vào quần thể, không vào bảng. Ngưỡng fold k chỉ dùng tệp ở fold ≠ k.",
         f"`{BO_MOI}` **chưa có luật giữ riêng** (`giu_rieng.BO_GIU` chỉ có `p2x_caovi`, `scrapeen`): mọi nhóm của bộ vào quần thể «sau». "
         "Nếu sau này định nhóm giữ riêng cho bộ này thì phải chọn trước khi dùng các ngưỡng ở đây.", "",
         f"- Kiểm công cụ trên bộ mới: {L0[0].strip().lstrip('#').strip()}",
         f"- Tệp thật tiếng Anh trong quần thể đặt ngưỡng ngoài đời: trước {n_q[0]} → sau {n_q[1]}.",
         f"- Tệp đo: `scrapeen` thật {len(cu_that)} tệp / {len({t.nhom for t in cu_that})} nhóm · `p2x_caoen` {len(moi_that)} tệp / "
         f"{len({t.nhom for t in moi_that})} nhóm · `scrapeen` bản sửa {len(sua)} tệp (bỏ {bo_lid} tệp sửa không được nhận là tiếng Anh). Khoảng 95 %: bootstrap theo nhóm kênh ({N_BOOT} lần).", ""]
    for ten_ns, ns in MP.NGAN_SACH.items():
        Tt, Ts = lam_nguong(ctx, q_truoc, ns), lam_nguong(ctx, q_sau, ns)
        ctx.dat_ngoai(q_truoc, "max")
        nat_t = naten(ctx, ns)
        ctx.dat_ngoai(q_sau, "max")
        nat_s = naten(ctx, ns)
        nh_t, nh_s = cham(en, Tt, lencal, calib), cham(en, Ts, lencal, calib)
        L += [f"## Ngân sách {ten_ns}", "",
              "| Chỉ số | trước (quần thể `scrapeen`) | sau (+ `p2x_caoen`) |", "|---|---|---|",
              f"| Vu oan `scrapeen` thật (đích ≤ 8 %) | {ty(*dem(cu_that, nh_t))}{ci_nhom(cu_that, nh_t)} | "
              f"{dam_neu_dat(*dem(cu_that, nh_s))}{ci_nhom(cu_that, nh_s)} |",
              f"| Vu oan `p2x_caoen` thật | {ty(*dem(moi_that, nh_t))}{ci_nhom(moi_that, nh_t)} | "
              f"{ty(*dem(moi_that, nh_s))}{ci_nhom(moi_that, nh_s)} ¹ |",
              f"| Bắt bản sửa `scrapeen` (Req 2 ngoài đời) | {ty(*dem(sua, nh_t))} | {ty(*dem(sua, nh_s))} |",
              f"| Req 4 naten OOF (đích ≤ 3 %) | {pt(nat_t['4'][0], nat_t['4'][2])} | {pt(nat_s['4'][0], nat_s['4'][2])} |",
              f"| Req 2 naten OOF | {pt(nat_t['2'][0], nat_t['2'][2])} | {pt(nat_s['2'][0], nat_s['2'][2])} |", "",
              *bang_fold("`scrapeen` thật", cu_that, nh_t, nh_s), "",
              f"| Fold | ngưỡng «max» trước → sau ({' · '.join(f'`{k}`' for k in sorted(Tt[('en', 1)]))}; tên kênh như "
              "`lanes/P2/nguong_gop/nguong.py` KHOA) |", "|---|---|"]
        for f in range(1, 5):
            a, b = Tt[("en", f)], Ts[("en", f)]
            L.append(f"| {f} | " + " · ".join(f"{a[k]:.3f} → {b[k]:.3f}" for k in sorted(a)) + " |")
        kenh = Counter(x for t in cu_that if nh_s[t.id][0] in ED for x in set(nh_s[t.id][1]))
        L += ["", f"Kênh gây vu oan `scrapeen` (sau): {dict(kenh.most_common())}.", ""]
        print(ten_ns, "xong", flush=True)
    L += ["¹ Cột «sau» của `p2x_caoen`: tệp được đặt ngưỡng bởi chính bộ của nó ở fold khác (ngoài fold của tệp nhưng cùng nguồn), "
          "còn cột «trước» là ngoài nguồn — hai cột không so trực tiếp được.", "",
          "Lưu ý: `scrapeen` cũng nằm trong quần thể ở cả hai cột (ngoài fold), chỉ có 12 nhóm và fold 3 chiếm 70 tệp, nên rất dao động; "
          "phương pháp lại được chọn để hạ đúng hàng này. In đậm chỉ khi đạt đích ≤ 8 %.", ""]
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)
    return 0


def selftest() -> None:
    t = MP.Tep("a", "scrapeen", "01", "nguyen_ban", "g1", 1, "en", "01", False, False)
    assert la_that(t) and ty(1, 4) == "1/4 = 25,0 %" and ty(0, 0) == "—"
    assert dem([t], {"a": ("02", [])}) == (1, 1) and dem([t], {"a": ("01", [])}) == (0, 1)
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main())
