# -*- coding: utf-8 -*-
"""THAM DO (P2, 12/12): mot bang cho DIEM VAN HANH P2 de nghi P0 — nguong 'max' (lanes/P2/nguong_gop/mo_phong.py, che do max_diem)
so voi nguong tu nhien, o ngan sach F va ns3, tren CA HAI ngon ngu va moi bo ghi am that ngoai doi P2 co.

Ba cach dat nguong:
  tn    nguong tu nhien (natvi / naten, fold khac) — nhu san pham hien tai giai ma lai
  max3  max(tu nhien, chi tep that ngoai doi) voi quan the scrapevi + scrapeen + p2x_caovi (nhu bao cao 02/12, 06/12)
  max4  nhu max3, them p2x_caoen (bao cao 12/12)
Chi so:
  ngoai doi  vu oan tep that goc (exp 01, khong giu rieng, khong K1 04) tung bo; bat ban sua (exp 02 / 03) scrapevi + p2x_caovisua (vi),
             scrapeen (en) — Req 2 ngoai doi
  tu nhien   Req 4 / Req 2 OOF natvi (ca bo va bo VSS) va naten, qua fuse9.Ctx9.records + req_check.evaluate (bootstrap theo nguoi noi)
Mot tep khong bao gio dat nguong cho chinh fold cua no. Tep cua bo nam trong quan the duoc cham bang nguong co ca bo do o fold khac
(cung nguon) — so cua bo do lac quan hon so cua bo ngoai quan the. Nhom giu rieng khong vao quan the, khong vao bang.
GPU fp32, tap kiem thu cua ca nhom -> so THAM DO. Khong sua mo_phong.py.

Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/diem_van_hanh.py
                   .venv/Scripts/python.exe lanes/P2/tham_do/diem_van_hanh.py selftest"""
from __future__ import annotations

import json
import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
import mo_phong as MP  # noqa: E402

TAG_EN = "_p2_caoen3_gpu"   # bo dung lai 13/12 sau lo 5 (379 tep); ban truoc: _quarantine/p2x_caoen_1312 (tag _p2_caoen2_gpu), _1212 (tag _p2_caoen_gpu)
BO_EN = "p2x_caoen"
OUT_MD = os.path.join(HERE, "KET_QUA_DIEM_VAN_HANH.md")
ED = ("02", "03")
N_BOOT = MP.N_BOOT
SEED = 0
BO_THAT_DO = ("scrapevi", "p2x_caovi", "scrapeen", "p2x_caoen")
BO_SUA = {"vi": ("scrapevi", "p2x_caovisua"), "en": ("scrapeen",)}
DICH_NGOAI = 0.08
DICH_REQ4 = 0.03


def la_that(t) -> bool:
    return t.exp == "01" and not t.giu and not t.k1_04


def la_sua(t, lang: str) -> bool:
    return t.bo in BO_SUA[lang] and t.exp in ED and not t.giu and not t.k1_04 and t.lang == lang


def dem(teps: list, nhan: dict) -> tuple[int, int]:
    return sum(nhan[t.id][0] in ED for t in teps), len(teps)


def phay(s: str) -> str:
    return s.replace(".", ",")


def ty(k: int, n: int) -> str:
    return phay(f"{100 * k / n:.1f} %") if n else "—"


def dam(s: str, v: float, dich: float) -> str:
    """In dam chi khi dat dich (ti le <= dich)."""
    return f"**{s}**" if v <= dich else s


def o_ngoai(teps: list, nhan: dict) -> str:
    k, n = dem(teps, nhan)
    if not n:
        return "—"
    rows = [{"nhom": t.nhom, "x": nhan[t.id][0] in ED} for t in teps]
    return dam(ty(k, n), k / n, DICH_NGOAI) + phay(MP.ci_nhom(rows, lambda r: r["x"], SEED))


def danh_gia(rs: list[dict]) -> dict[str, tuple[float, tuple[float, float]]]:
    from v6.natural import req_check as RC
    e = RC.evaluate(rs, clusters=[RC.person_of(r) for r in rs], n_boot=N_BOOT, seed=SEED)
    return {k: (float(e["v"][k]), tuple(map(float, e["ci"][k]))) for k in ("2", "4")}


def pt(x: tuple[float, tuple[float, float]], dich: float | None = None) -> str:
    v, (lo, hi) = x
    s = phay(f"{100 * v:.1f} % ({100 * lo:.1f}–{100 * hi:.1f})")
    return dam(s, v, dich) if dich is not None else s


def tu_nhien(ctx, ns: dict) -> dict[str, dict]:
    rs = ctx.records(ns["f03"], ns["freg"], ns["fh"], 0.0)
    vi = [r for r in rs if r["set"] == "v6natvi"]
    en = [r for r in rs if r["set"] == "v6naten"]
    if not vi or not en:
        raise SystemExit(f"thieu ban ghi tu nhien: natvi {len(vi)}, naten {len(en)}")
    bo_vss = [r for r in vi if str(r["_m"].get("source")) != "vss"]
    return {"vi": danh_gia(vi), "vi_bo_vss": danh_gia(bo_vss), "en": danh_gia(en)}


def quan_the(teps: list, lencal: dict, bo: tuple[str, ...]) -> dict:
    goc = MP.BO_THAT
    MP.BO_THAT = bo
    try:
        return MP.quan_the_cao(teps, lencal)
    finally:
        MP.BO_THAT = goc


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.product import calib as CB
    MP.TAGS = {**MP.TAGS, TAG_EN: (BO_EN,)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    that = {b: [t for t in teps if t.bo == b and la_that(t)] for b in BO_THAT_DO}
    sua = {lg: [t for t in teps if la_sua(t, lg)] for lg in BO_SUA}
    ids = {t.id for v in (*that.values(), *sua.values()) for t in v}
    can = [t for t in teps if t.id in ids]
    bo3 = MP.BO_THAT
    cach = {"tn": None, "max3": quan_the(teps, lencal, bo3), "max4": quan_the(teps, lencal, bo3 + (BO_EN,))}
    ctx = MP.tao_ctx()
    KQ: dict = {}
    for ten_ns, ns in MP.NGAN_SACH.items():
        for c, q in cach.items():
            ctx.dat_ngoai(q, "max")
            T = MP.nguong_bang(ctx, ns)
            nhan = MP.cham_het(can, lambda t, n: T[(t.lang, t.fold)], False, lencal, calib)
            KQ[(ten_ns, c)] = {"nhan": nhan, "tn": tu_nhien(ctx, ns)}
            print(ten_ns, c, "xong", flush=True)
    kiem = re.sub(r"(\d)\.(\d)", r"\1,\2", L0[0].strip().lstrip("#").strip().split(":", 1)[-1].strip())
    L = lap_bang(KQ, that, sua, kiem)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)
    return 0


TEN_CACH = {"tn": "tự nhiên", "max3": "«max», 3 bộ", "max4": "«max», 4 bộ"}


def lap_bang(KQ: dict, that: dict, sua: dict, kiem: str) -> list[str]:
    from giu_rieng import la_giu_rieng
    nhom_en = {str(t.nhom) for t in that[BO_EN]}
    n_giu = sum(la_giu_rieng(n) for n in nhom_en)
    L = ["# Thăm dò: điểm vận hành đề nghị — ngưỡng «max» so với tự nhiên, F và ns3, vi và en", "",
         "Tạo bởi `lanes/P2/tham_do/diem_van_hanh.py`. Điểm: e2e GPU fp32 (`_p2_scrape_all_gpu`, `_p2_caovi2_gpu`, `_p2_caovisua2_gpu`, "
         f"`{TAG_EN}`), giải mã lại bằng `lanes/P2/nguong_gop` (luật điểm, cả 6 kênh). **Số thăm dò**: dữ liệu cào là tập kiểm thử "
         "của cả nhóm; nhóm giữ riêng (`scrapeen`, `p2x_caovi`) không vào quần thể, không vào bảng. Ngưỡng fold k chỉ dùng tệp ở fold ≠ k.",
         f"`{BO_EN}` **chưa có luật giữ riêng** (`giu_rieng.BO_GIU`): mọi nhóm của bộ vào quần thể «max», 4 bộ; nếu áp luật crc32 của `giu_rieng.py` thì {n_giu} / {len(nhom_en)} nhóm "
         "của bộ sẽ bị giữ riêng. Phải chọn trước khi dùng các ngưỡng này cho sản phẩm.", "",
         f"- Kiểm công cụ (giải mã ngưỡng sản phẩm, luật xác suất đầu cả tệp): {kiem}. Các bảng dưới dùng luật điểm thô cho đầu cả tệp với ngưỡng mới.",
         "- Cách đặt ngưỡng: **tự nhiên** = chỉ natvi / naten · **«max», 3 bộ** = max(tự nhiên, chỉ tệp thật ngoài đời của `scrapevi`, "
         "`scrapeen`, `p2x_caovi`) · **«max», 4 bộ** = thêm `p2x_caoen`.",
         "- Tệp đo: " + " · ".join(f"`{b}` thật {len(v)} tệp / {len({t.nhom for t in v})} nhóm" for b, v in that.items())
         + " · bản sửa vi " + str(len(sua["vi"])) + " tệp, en " + str(len(sua["en"])) + " tệp.",
         f"- Khoảng 95 %: bootstrap theo nhóm kênh (ngoài đời) hoặc theo người nói (tự nhiên), {N_BOOT} lần. "
         f"In đậm khi **số điểm** đạt đích (ngoài đời ≤ {int(100 * DICH_NGOAI)} %, Req 4 ≤ {int(100 * DICH_REQ4)} %); không xét khoảng, nên in đậm chưa phải «ĐẠT» "
         "theo `req_check` (cần cả khoảng nằm dưới đích).", "",
         "## Vu oan trên ghi âm thật ngoài đời, theo nguồn (đích ≤ 8 % mỗi cơ chế; bảng này gộp mọi cơ chế của một nguồn)", "",
         "| Ngân sách | Ngưỡng | " + " | ".join(f"`{b}`" for b in that) + " | Bắt bản sửa vi | Bắt bản sửa en |",
         "|---|---|" + "---|" * (len(that) + 2)]
    for (ns, c), v in KQ.items():
        nh = v["nhan"]
        L.append(f"| {ns} | {TEN_CACH[c]} | " + " | ".join(o_ngoai(x, nh) for x in that.values())
                 + " | " + " | ".join(ty(*dem(sua[lg], nh)) for lg in ("vi", "en")) + " |")
    L += ["", "## Tập tự nhiên OOF (đích Req 4 ≤ 3 %)", "",
          "| Ngân sách | Ngưỡng | Req 4 natvi | Req 4 natvi bỏ VSS | Req 2 natvi | Req 4 naten | Req 2 naten |", "|---|---|---|---|---|---|---|"]
    for (ns, c), v in KQ.items():
        tn = v["tn"]
        L.append(f"| {ns} | {TEN_CACH[c]} | {pt(tn['vi']['4'], DICH_REQ4)} | {pt(tn['vi_bo_vss']['4'], DICH_REQ4)} | {pt(tn['vi']['2'])} "
                 f"| {pt(tn['en']['4'], DICH_REQ4)} | {pt(tn['en']['2'])} |")
    L += ["", "Đọc bảng:",
          "- **So «tự nhiên» với «max» bị nhiễu ở các bộ trong quần thể.** Ở hàng «tự nhiên» mọi bộ cào là nguồn chưa thấy; ở hàng «max» "
          "`scrapevi`, `scrapeen`, `p2x_caovi` (và `p2x_caoen` ở «max», 4 bộ) được chấm bằng ngưỡng có chính nguồn đó ở fold khác, nên mức giảm "
          "của chúng một phần là do cùng nguồn. Hai phép so sạch: cột `p2x_caoen` ở «tự nhiên» → «max», 3 bộ (nguồn chưa thấy ở cả hai), "
          "và bảng tập tự nhiên.",
          "- **Cái giá:** «max» hạ «bắt bản sửa» và Req 2 tự nhiên ở cả hai ngân sách; thêm `p2x_caoen` làm Req 4 naten ở F vượt 3 %. "
          "Req 4 natvi không đạt ở F, và ở ns3 khoảng của nó vẫn vượt 3 % (phần lớn do VSS).",
          "- `scrapevi` 8 nhóm, `scrapeen` 12 nhóm: khoảng rộng (theo fold: `KET_QUA_VU_OAN_EN_CAOEN.md`).",
          "- «Bắt bản sửa» là Req 2 trên tệp cào đã sửa (02 / 03), không phải Req 2 của hợp đồng; tệp sửa của cùng một nhóm không độc lập, "
          "nên tỉ lệ này kém chính xác hơn số tệp gợi ý.", ""]
    return L


def selftest() -> None:
    t = MP.Tep("a", "scrapeen", "01", "nguyen_ban", "g1", 1, "en", "01", False, False)
    s = MP.Tep("b", "p2x_caovisua", "02", "x", "g2", 2, "vi", "02", False, False)
    assert la_that(t) and not la_that(s) and la_sua(s, "vi") and not la_sua(s, "en")
    assert dem([t], {"a": ("02", [])}) == (1, 1) and ty(1, 4) == "25,0 %" and ty(0, 0) == "—"
    assert dam("x", 0.05, 0.08) == "**x**" and dam("x", 0.09, 0.08) == "x"
    assert pt((0.02, (0.01, 0.03)), 0.03) == "**2,0 % (1,0–3,0)**"
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main())
