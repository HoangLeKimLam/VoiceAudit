# -*- coding: utf-8 -*-
"""THAM DO (P2, 14/12): nguong «max» NOI ngan sach phia ngoai doi.

Nguong «max» (lanes/P2/nguong_gop/mo_phong.py, kieu 'max') = max(phan vi tu nhien o ngan sach q, phan vi chi tep that ngoai doi o CUNG q).
Dich ngoai doi la <= 8 % moi co che, con dich tu nhien Req 4 <= 3 % -> dung cung q cho ngoai doi la chat hon dich. O day phia ngoai doi
dung q_ngoai = min(k * q, Q_TRAN) voi he so k; k = 1 la «max» cu, k = 0 la nguong tu nhien.
Quan the ngoai doi = 3 bo cu (scrapevi, scrapeen, p2x_caovi; nhu «max», 3 bo). Phep do SACH (nguon chua thay o moi k):
  p2x_caoen (tep that, 47 nhom en)  -> vu oan ngoai doi
  p2x_caoensua (ban sua 02 / 03 cua chinh cac nhom do) -> bat ban sua (Req 2 ngoai doi)
Kem: vu oan cac bo trong quan the (lac quan, cung nguon fold khac) va Req 4 / Req 2 OOF natvi / naten (fuse9 + req_check).
GPU fp32, tap kiem thu cua ca nhom -> so THAM DO; khong chon nguong tren cac so nay. Khong sua mo_phong.py / diem_van_hanh.py.

Chay (tu goc kho): bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/tham_do/max_noi.py
                   .venv/Scripts/python.exe lanes/P2/tham_do/max_noi.py selftest"""
from __future__ import annotations

import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diem_van_hanh as DV  # noqa: E402  (nap mo_phong, dat sys.path cho nguong_gop)
import bat_sua_en as BS  # noqa: E402

MP = DV.MP
NG = MP.NG
OUT_MD = os.path.join(HERE, "KET_QUA_MAX_NOI.md")
HE_SO = (0, 1, 1.5, 2, 3, 4)          # 0 = tu nhien; 1 = «max» cu
Q_TRAN = 0.5
BO_TRONG = MP.BO_THAT          # quan the ngoai doi «max», 3 bo


def q_ngoai(q: float, k: float) -> float:
    return min(k * q, Q_TRAN)


def th_noi(self, key: str, vals: dict, q: float) -> dict:
    """Nhu CtxGop.th kieu 'max' nhung phan vi phia ngoai doi o q_ngoai(q, self.he_so)."""
    k = (key, q, self.kieu, self.he_so)
    if k not in self._th:
        ext = self.ngoai.get(key, [])
        out = {}
        for lg in sorted({self.lang[i] for i in self.real}):
            for f in range(5):
                v = [vals[i] for i in self.real if self.fold[i] != f and self.lang[i] == lg]
                x = [d[f] for l_, f_, d in ext if l_ == lg and f_ != f]
                t = NG.phan_vi(v, q)
                if self.kieu == "max" and len(x) >= MP.N_MIN_NGOAI:
                    t = max(t, NG.phan_vi(x, q_ngoai(q, self.he_so)))
                out[(lg, f)] = t
        self._th[k] = out
    return self._th[k]


def dat(ctx, q_the: dict, k: float) -> None:
    ctx.he_so = k
    ctx.dat_ngoai(q_the if k > 0 else None, "max")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    from v6.product import calib as CB
    MP.TAGS = {**MP.TAGS, DV.TAG_EN: (DV.BO_EN,), BS.TAG_SUA: (BS.BO_SUA_MOI,)}
    with open(os.path.join(MP.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, _ = MP.nap_cao()
    L0, khop = MP.kiem_tai_tao(teps, lencal, calib)
    print(L0[0].strip(), flush=True)
    if khop < MP.KHOP_TOI_THIEU:
        raise SystemExit("giai ma lai lech san pham: dung")
    that = {b: [t for t in teps if t.bo == b and DV.la_that(t)] for b in (DV.BO_EN, *BO_TRONG)}
    sua_moi = [t for t in teps if BS.la_sua_en(t, BS.BO_SUA_MOI) and t.lang == "en"]
    sua_vi = [t for t in teps if DV.la_sua(t, "vi")]
    if not that[DV.BO_EN] or not sua_moi:
        raise SystemExit(f"thieu tep do sach: caoen {len(that[DV.BO_EN])}, caoensua {len(sua_moi)}")
    can = [t for v in (*that.values(), sua_moi, sua_vi) for t in v]
    q_the = DV.quan_the(teps, lencal, MP.BO_THAT)
    ctx = MP.tao_ctx()
    ctx.th = types.MethodType(th_noi, ctx)
    KQ: dict = {}
    for ten_ns, ns in MP.NGAN_SACH.items():
        for k in HE_SO:
            dat(ctx, q_the, k)
            T = MP.nguong_bang(ctx, ns)
            nhan = MP.cham_het(can, lambda t, n: T[(t.lang, t.fold)], False, lencal, calib)
            KQ[(ten_ns, k)] = {"nhan": nhan, "tn": DV.tu_nhien(ctx, ns)}
            print(ten_ns, k, "xong", flush=True)
    kiem = DV.phay(L0[0].strip().lstrip("#").strip().split(":", 1)[-1].strip())
    L = lap_bang(KQ, that, sua_moi, sua_vi, kiem)
    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L))
    print("->", OUT_MD)
    return 0


def ten_k(k: float) -> str:
    return "tự nhiên" if k == 0 else ("«max» cũ (k = 1)" if k == 1 else DV.phay(f"k = {k:g}"))


def lap_bang(KQ: dict, that: dict, sua_moi: list, sua_vi: list, kiem: str) -> list[str]:
    cn = that[DV.BO_EN]
    L = ["# Thăm dò: ngưỡng «max» nới ngân sách phía ngoài đời (hệ số k)", "",
         "Tạo bởi `lanes/P2/tham_do/max_noi.py`. Ngưỡng mỗi kênh = max(phân vị tự nhiên ở ngân sách q, phân vị chỉ tệp thật ngoài đời "
         f"ở min(k·q, {DV.phay(str(Q_TRAN))})). k = 1 là «max», 3 bộ cũ; k = 0 là ngưỡng tự nhiên. Quần thể ngoài đời: "
         + ", ".join(f"`{b}`" for b in BO_TRONG) + " (không nhóm giữ riêng). **Số thăm dò** (GPU fp32, tập kiểm thử của cả nhóm).", "",
         f"- Kiểm công cụ: {kiem}.",
         f"- **Đo sạch** (nguồn chưa thấy ở mọi k): `{DV.BO_EN}` thật {len(cn)} tệp / {len({t.nhom for t in cn})} nhóm → vu oan; "
         f"`{BS.BO_SUA_MOI}` {len(sua_moi)} tệp → bắt bản sửa en.",
         "- Vì sao nới: ở ns3 tổng ngân sách sáu kênh ≈ 2,5 % (0,5 × 4 + 0,25 × 2), ở F ≈ 9 %; đích ngoài đời là ≤ 8 % "
         "mỗi cơ chế. Ở ns3, k = 2–3 đưa tổng phía ngoài đời lên khoảng 5–7,5 %, dưới đích; ở F, k ≥ 2 đã vượt 18 %.",
         f"- Khoảng 95 %: bootstrap theo nhóm kênh (ngoài đời) hoặc người nói (tự nhiên), {DV.N_BOOT} lần. In đậm khi số điểm đạt đích.", "",
         "## Đo sạch trên nguồn chưa thấy", "",
         f"| Ngân sách | Ngưỡng | Vu oan `{DV.BO_EN}` | Bắt `{BS.BO_SUA_MOI}` | Req 4 natvi | Req 2 natvi | Req 4 naten | Req 2 naten |",
         "|---|---|---|---|---|---|---|---|"]
    for (ns, k), v in KQ.items():
        nh, tn = v["nhan"], v["tn"]
        L.append(f"| {ns} | {ten_k(k)} | {DV.o_ngoai(cn, nh)} | {BS.o_bat(sua_moi, nh)} | {DV.pt(tn['vi']['4'], DV.DICH_REQ4)} "
                 f"| {DV.pt(tn['vi']['2'])} | {DV.pt(tn['en']['4'], DV.DICH_REQ4)} | {DV.pt(tn['en']['2'])} |")
    L += ["", "## Các bộ trong quần thể (lạc quan: ngưỡng có cùng nguồn ở fold khác)", "",
          "| Ngân sách | Ngưỡng | " + " | ".join(f"Vu oan `{b}`" for b in BO_TRONG) + " | Bắt bản sửa vi |", "|---|---|" + "---|" * (len(BO_TRONG) + 1)]
    for (ns, k), v in KQ.items():
        nh = v["nhan"]
        L.append(f"| {ns} | {ten_k(k)} | " + " | ".join(DV.o_ngoai(that[b], nh) for b in BO_TRONG) + f" | {DV.ty(*DV.dem(sua_vi, nh))} |")
    L += ["", "## Bắt bản sửa en theo loại (đo sạch)", ""]
    for ns in MP.NGAN_SACH:
        L += [f"### {ns}", "", "| Loại | " + " | ".join(ten_k(k) for k in HE_SO) + " |", "|---|" + "---|" * len(HE_SO)]
        for loai in BS.LOAI:
            xs = [t for t in sua_moi if t.kind == loai]
            L.append(f"| {loai} ({len(xs)}) | " + " | ".join(DV.ty(*DV.dem(xs, KQ[(ns, k)]["nhan"])) for k in HE_SO) + " |")
        L.append("")
    L += ["Đọc bảng:",
          "- Cột đo sạch là phép so công bằng giữa các k: `p2x_caoen` / `p2x_caoensua` không nằm trong quần thể ở bất kỳ k nào.",
          "- Đích ngoài đời ≤ 8 % là **mỗi cơ chế**; bảng gộp mọi cơ chế của một nguồn, nên đạt ở đây là điều kiện cần, chưa đủ.",
          "- Không chọn k trên bảng này (tập kiểm thử): nếu P0 thấy hướng đáng theo, k phải chọn trên phần OOF / dev hoặc nhóm không giữ riêng "
          "theo luật P0 quyết cho `p2x_caoen`.", ""]
    return L


def selftest() -> None:
    assert q_ngoai(0.005, 2) == 0.01 and q_ngoai(0.3, 4) == Q_TRAN
    assert ten_k(0) == "tự nhiên" and ten_k(1.5) == "k = 1,5"

    class C:
        pass
    c = C()
    c.real, c.lang, c.fold = [0, 1, 2, 3], {i: "en" for i in range(4)}, {0: 0, 1: 1, 2: 2, 3: 3}
    c._th, c.kieu, c.he_so = {}, "max", 2
    c.ngoai = {"b0": [("en", 1, {f: 9.0 for f in range(5)})] * MP.N_MIN_NGOAI}
    out = th_noi(c, "b0", {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}, 0.1)
    assert out[("en", 0)] == 9.0, out           # ngoai doi cao hon -> max lay ngoai doi
    assert out[("en", 1)] < 1, out              # fold 1: tep ngoai doi cung fold bi loai -> x rong -> giu tu nhien
    c.ngoai, c._th = {"b0": c.ngoai["b0"][:MP.N_MIN_NGOAI - 1]}, {}
    assert th_noi(c, "b0", {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}, 0.1)[("en", 0)] < 1   # qua it tep ngoai doi -> giu tu nhien
    c.kieu, c._th = "tn", {}
    assert th_noi(c, "b0", {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.4}, 0.1)[("en", 0)] < 1
    print("selftest dat")


if __name__ == "__main__":
    if sys.argv[1:] == ["selftest"]:
        selftest()
        sys.exit(0)
    sys.exit(main())
