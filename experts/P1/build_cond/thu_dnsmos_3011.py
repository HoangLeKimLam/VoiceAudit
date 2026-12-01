# -*- coding: utf-8 -*-
"""NHAT_KY 2.71: ứng viên hàng 13 `X4|BAK<b` và hàng 14 `BAK14<b` (DNSMOS P.835 BAK, `dnsmos_3011.py`). Luật chốt trước; CHỌN chỉ trên v4 dev.
  Hàng 13: chặn «ồn quá» khi X4 nói ồn HOẶC BAK < b. X4 = như thu_x4_v5_3011.py (khớp v4 + v4b fold 0–2, mốc t = mốc lỏng nhất có (a*) ≤ 2 % trên OOF v4 dev),
  nhưng TẤT ĐỊNH: OMP_NUM_THREADS = MKL_NUM_THREADS = 1 và threadpool_limits(1) (tracer 13: cấu hình 1 luồng tái lập bit-giống, t dựng lại 0,5414).
  Luật chọn: (a*) ≤ 2 %; trong các b qua, chọn b có bắt rõ (SNR thật ≤ 5 dB, CHỈ tệp snr_* «ồn quá») cao nhất; hoà → b nhỏ hơn; không b nào → KHÔNG ĐẠT.
  Hàng 14: BAK14 < b chỉ trên tệp nen_nhac_loa của v4 dev (cùng lưới, cùng luật; (a*) tính trên các tệp nen nhận).
  Báo (không dùng để chọn): v5 «lạc quan» theo 3 cách đếm 2.69 + (a*) + (a); tệp thật dev: chặn oan theo bh ≥ 10 và WADA ≥ 10 (2.55).

  .venv/Scripts/python.exe D:/VoiceAudit/experts/P1/build_cond/thu_dnsmos_3011.py run | selftest
  → .tmp_v6/results/THU_DNSMOS_3011.md + q3011_dnsmos_chon.json (không ghi đè)
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"                                   # trước khi nạp numpy / sklearn

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cham_v3 as C  # noqa: E402
import dnsmos_3011 as D  # noqa: E402
import huan_luyen as H  # noqa: E402
import mo_test_v5 as M5  # noqa: E402
import thu_h1_xlsr as X  # noqa: E402
import thu_h1b_snr as B  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, pct  # noqa: E402
from cham_tram import cases_of  # noqa: E402

GRID = [1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0]
A_MAX = 0.02
OUT = os.path.join(D.RES, "THU_DNSMOS_3011.md")
OUT_J = os.path.join(D.RES, "q3011_dnsmos_chon.json")
T_TRACER_1T = 0.5413728841109401                           # probe_omp1.json của tracer 13 (1 luồng); dựng lại phải khớp
T_CU = 0.528                                               # mốc 2.52 B / 2.55 (đóng băng ở số luồng mặc định)


def chon_b(rows: list) -> float | None:
    """rows: [{b, a_star, ro}] → b theo luật 2.71 (a* ≤ 2 %, bắt rõ cao nhất, hoà → b nhỏ hơn) hoặc None."""
    ok = [r for r in rows if r["a_star"] <= A_MAX]
    if not ok:
        return None
    best = max(r["ro"] for r in ok)
    return min(r["b"] for r in ok if r["ro"] == best)


def dem(dec: dict, files: list, da: dict, share: dict, ca: dict, loai: str) -> dict:
    """Số đo của một quyết định trên files. ro = bắt rõ trong tệp có ca bắt đầu bằng `loai` (snr_ / nen_ / '' = tất cả)."""
    tom = H.bang_snr({"u": {f: bool(dec[f]) for f in files}}, {f: da[f] for f in files}, share)[1]["u"]
    ro = [f for f in files if ca[f].startswith(loai) and da[f]["is04"] and not da[f]["bien"] and da[f]["snr"] <= 5]
    b10 = [f for f in files if ca[f].startswith(loai) and da[f]["is04"] and not da[f]["bien"]]
    return {"a_star": tom["a_star"], "a": tom["a"], "ro": sum(bool(dec[f]) for f in ro), "ro_n": len(ro),
            "b10": sum(bool(dec[f]) for f in b10), "b10_n": len(b10)}


def bang_dev(ten: str, p: dict, T: float, bak: dict, files: list, da: dict, share: dict, ca: dict) -> tuple:
    """Bảng hàng 13 trên files: X4 một mình + X4|BAK<b + BAK<b một mình (tham khảo)."""
    x4 = {f: p[f] > T for f in files}
    rows, L = [], [f"### {ten}", "", "| ứng viên | (a*) | (a) chặn oan ≥ 10 dB | bắt rõ ≤ 5 dB, chỉ snr_* | bắt rõ ≤ 5 dB, mọi tệp (140-kiểu) | bắt < 10 dB, snr_* |",
                   "|---|---|---|---|---|---|"]
    base = dem(x4, files, da, share, ca, "snr_")
    allr = dem(x4, files, da, share, ca, "")
    L.append(f"| X4 một mình | {100 * base['a_star']:.2f} % | {pct(*base['a'])} | {pct(base['ro'], base['ro_n'])} | {pct(allr['ro'], allr['ro_n'])} | {pct(base['b10'], base['b10_n'])} |")
    for b in GRID:
        d = {f: x4[f] or bak[f] < b for f in files}
        r, ra = dem(d, files, da, share, ca, "snr_"), dem(d, files, da, share, ca, "")
        rows.append({"b": b, "a_star": r["a_star"], "ro": r["ro"], "ro_n": r["ro_n"], "a": r["a"], "ro_all": ra["ro"], "ro_all_n": ra["ro_n"], "b10": r["b10"], "b10_n": r["b10_n"]})
        L.append(f"| X4 \\| BAK < {b:g} | {100 * r['a_star']:.2f} %{'' if r['a_star'] <= A_MAX else ' ✗'} | {pct(*r['a'])} | {pct(r['ro'], r['ro_n'])} | "
                 f"{pct(ra['ro'], ra['ro_n'])} | {pct(r['b10'], r['b10_n'])} |")
    L += ["", "BAK một mình (tham khảo, không phải ứng viên):", "", "| ứng viên | (a*) | (a) | bắt rõ snr_* |", "|---|---|---|---|"]
    for b in GRID:
        r = dem({f: bak[f] < b for f in files}, files, da, share, ca, "snr_")
        L.append(f"| BAK < {b:g} | {100 * r['a_star']:.2f} % | {pct(*r['a'])} | {pct(r['ro'], r['ro_n'])} |")
    return rows, base, L


def bang_nen(ten: str, bak: dict, files: list, da: dict, share: dict, ca: dict) -> tuple:
    """Hàng 14: BAK14 < b chỉ trên tệp nen_* của files."""
    nf = [f for f in files if ca[f].startswith("nen_")]
    rows, L = [], [f"### {ten} ({len(nf)} tệp nen_*)", "", "| ứng viên | (a*) trên nen nhận | (a) chặn oan ≥ 10 dB | bắt rõ ≤ 5 dB | bắt < 10 dB |", "|---|---|---|---|---|"]
    for b in GRID:
        r = dem({f: bak[f] < b for f in nf}, nf, da, share, ca, "nen_")
        rows.append({"b": b, "a_star": r["a_star"], "ro": r["ro"], "ro_n": r["ro_n"], "a": r["a"], "b10": r["b10"], "b10_n": r["b10_n"]})
        L.append(f"| BAK14 < {b:g} | {100 * r['a_star']:.2f} %{'' if r['a_star'] <= A_MAX else ' ✗'} | {pct(*r['a'])} | {pct(r['ro'], r['ro_n'])} | {pct(r['b10'], r['b10_n'])} |")
    return rows, L


def cache(bo: str) -> dict:
    c = D.doc_cache_all(bo)
    return {f: r["bak"] for f, r in c.items()}


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    lim = threadpool_limits(limits=1)                      # sau mọi import, như probe `lim1` của tracer
    da4, V, tr, ev = X.du_lieu()
    cn, MN = cases_of(NAT), C.gop(NAT)
    acc = [f for f, c in cn.items() if c["mong_doi"] == "accept" and f in MN and fold(c["base"]) <= 2]
    share = C.share_that(MN, acc)
    e0v4, e2v4 = X.e0_of(H.V4), X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_oof_2511c.jsonl"))
    ev = [f for f in ev if f in e0v4 and f in e2v4]
    assert max(fold(da4[f]["base"]) for f in tr) <= 2
    p4 = B.oof_cls(tr, ev, da4, V)
    T4 = B.moc(p4, ev, da4, share, False)
    assert abs(T4 - T_TRACER_1T) < 1e-9, f"t dựng lại {T4!r} ≠ t 1 luồng của tracer {T_TRACER_1T!r}"
    pj = json.load(open(os.path.join(D.RES, "trace13_3011", "probe_omp1.json"), encoding="utf-8"))   # chỉ đọc; đối chiếu điểm 1 luồng của tracer
    assert max(abs(p4[f] - pj["oof"][f]) for f in ev) < 1e-9, "điểm OOF khác probe 1 luồng của tracer"
    m4 = B.khop_cls([f for f in tr if not da4[f]["bien"]], {f: da4[f]["snr"] < 10 for f in tr}, V)
    ca4 = {f: c["ca"] for f, c in cases_of(H.V4).items()}
    bak4 = cache(H.V4)
    assert all(f in bak4 for f in ev), "thiếu DNSMOS v4 dev"
    L = ["# NHAT_KY 2.71: DNSMOS P.835 BAK cho hàng 13 / 14 (chọn trên v4 dev; v5 lạc quan chỉ để báo)", "",
         f"- X4: khớp v4 + v4b fold 0–2 (như thu_x4_v5_3011.py), **1 luồng** (OMP / MKL = 1 + threadpool_limits(1)), `.venv`. t dựng lại trên OOF v4 dev ({len(ev)} tệp) = **{T4:.4f}** "
         f"(khớp probe 1 luồng của tracer 13, {T_TRACER_1T:.4f}); mốc cũ 0,528 chỉ tái lập ở 16 luồng.",
         "- BAK = cột `BAK` (sau đa thức P.835 thường) của `dnsmos_local.py`; mô hình + giấy phép: `.tmp_research/models/dnsmos/SOURCE.md`.",
         "- (a*) tính như 2.52 / 2.55 (`cham_v3.bang`, trọng số theo phân bố SNR tệp thật dev). Bắt rõ cho hàng 13 chỉ đếm tệp `snr_*` («ồn quá»); cột «mọi tệp» gồm cả nen_nhac_loa để so định nghĩa 140 tệp.", "",
         "## 1. v4 dev: hàng 13 (CHỌN)", ""]
    r13, base4, Lb = bang_dev(f"v4 dev ({len(ev)} tệp)", p4, T4, bak4, ev, da4, share, ca4)
    L += Lb
    b13 = chon_b(r13)
    L += ["", f"- **Hàng 13, luật 2.71: {'chọn b = ' + format(b13, 'g') if b13 is not None else 'KHÔNG ĐẠT (không b nào có (a*) ≤ 2 %)'}**", ""]
    pass13 = [r["b"] for r in r13 if r["a_star"] <= A_MAX]
    L.append(f"- b qua (a*) ≤ 2 %: {pass13 if pass13 else 'không có'}; X4 một mình (a*) {100 * base4['a_star']:.2f} %.")
    L += ["", "### Độ nhạy: mốc cũ t = 0,528 (cùng điểm OOF 1 luồng; KHÔNG dùng để chọn, chỉ để thấy ảnh hưởng của t)", ""]
    r13b, base4b, Lbb = bang_dev("v4 dev, t = 0,528", p4, T_CU, bak4, ev, da4, share, ca4)
    L += Lbb[:5 + len(GRID)] + [f"", f"- Luật 2.71 áp lên t = 0,528: {chon_b(r13b)!s} (None = KHÔNG ĐẠT)."]
    L += ["", "## 2. v4 dev: hàng 14 (CHỌN)", ""]
    r14, Ln = bang_nen(f"v4 dev, BAK14 < b", bak4, ev, da4, share, ca4)
    L += Ln
    b14 = chon_b(r14)
    L += ["", f"- **Hàng 14, luật 2.71: {'chọn b = ' + format(b14, 'g') if b14 is not None else 'KHÔNG ĐẠT (không b nào có (a*) ≤ 2 %)'}**"]
    # BAK theo loại tệp (để hiểu số, không dùng để chọn)
    L += ["", "### BAK trung vị theo loại (v4 dev, tham khảo)", "", "| nhóm | n | BAK trung vị (p10–p90) |", "|---|---|---|"]
    for ten, sel in (("goc / vang (sạch, nhận)", lambda f: ca4[f] == "goc" or ca4[f].startswith("vang")),
                     ("snr_*, SNR thật ≥ 10", lambda f: ca4[f].startswith("snr_") and da4[f]["snr"] >= 10),
                     ("snr_*, SNR thật ≤ 5", lambda f: ca4[f].startswith("snr_") and da4[f]["snr"] <= 5),
                     ("nen_*, SNR tương đương ≥ 10", lambda f: ca4[f].startswith("nen_") and da4[f]["snr"] >= 10),
                     ("nen_*, SNR tương đương ≤ 5", lambda f: ca4[f].startswith("nen_") and da4[f]["snr"] <= 5)):
        v = np.array([bak4[f] for f in ev if sel(f)])
        L.append(f"| {ten} | {len(v)} | {np.median(v):.2f} ({np.percentile(v, 10):.2f}–{np.percentile(v, 90):.2f}) |")
    # --- v5 (lạc quan)
    da5, V5, ca5 = M5.dap_an(), X.vec(M5.BO), {f: c["ca"] for f, c in cases_of(M5.BO).items()}
    bak5 = cache(M5.BO)
    files5 = sorted(f for f in da5 if f in V5)
    assert all(f in bak5 for f in files5), "thiếu DNSMOS v5"
    s5 = dict(zip(files5, B.diem_cls(m4, np.stack([V5[f] for f in files5])).tolist()))
    assert max(abs(s5[f] - pj["v5"][f]) for f in files5) < 1e-9, "điểm v5 khác probe 1 luồng của tracer"
    bh5 = {f: m.get("bh") for f, m in C.gop(M5.BO).items()}
    L += ["", "## 3. v5 (đã mở, «lạc quan»; KHÔNG dùng để chọn)", "",
          f"- {len(files5)} tệp. Ba cách đếm bắt rõ (2.69): (i) 140 tệp như định nghĩa (is04, SNR thật ≤ 5, không biên; gồm 20 nen_nhac_loa); (ii) 120 tệp snr_* («ồn quá»); "
          "(iii) trong 140 tệp, những tệp Brouhaha `bh` cũng < 10 dB (thước độc lập; thiếu bh thì không tính là xác nhận).", ""]
    ro5 = [f for f in files5 if da5[f]["is04"] and not da5[f]["bien"] and da5[f]["snr"] <= 5]
    sets = (("(i) 140", ro5), ("(ii) 120 «ồn quá»", [f for f in ro5 if ca5[f].startswith("snr_")]),
            ("(iii) bh < 10", [f for f in ro5 if bh5.get(f) is not None and bh5[f] < 10]))
    cands = [("X4 một mình", {f: s5[f] > T4 for f in files5})] + [(f"X4 \\| BAK < {b:g}", {f: s5[f] > T4 or bak5[f] < b for f in files5}) for b in GRID]
    L += ["| ứng viên | (a*) | (a) chặn oan ≥ 10 dB | " + " | ".join(n for n, _ in sets) + " |", "|---|---|---|" + "---|" * len(sets)]
    j5 = {}
    for ten, d in cands:
        tom = H.bang_snr({"u": d}, {f: da5[f] for f in files5}, share)[1]["u"]
        cells = [pct(sum(d[f] for f in s), len(s)) for _, s in sets]
        L.append(f"| {ten} | {100 * tom['a_star']:.2f} % | {pct(*tom['a'])} | " + " | ".join(cells) + " |")
        j5[ten] = {"a_star": tom["a_star"], "a": tom["a"], "ro": [(sum(d[f] for f in s), len(s)) for _, s in sets]}
    L += ["", f"- Hàng 13 đã chọn trên v4 dev: **{'b = ' + format(b13, 'g') if b13 is not None else 'KHÔNG ĐẠT'}**. Bảng trên liệt kê cả lưới b chỉ để mô tả (không chọn lại trên v5).", "",
          "### v5, hàng 14 (nen_nhac_loa; mô tả)", ""]
    r14_5, Ln5 = bang_nen("v5 (lạc quan)", bak5, files5, da5, share, ca5)
    L += Ln5
    # --- tệp thật dev
    VN, AN, e0n = X.vec(NAT), H.dac_trung(NAT), X.e0_of(NAT)
    e2n = X.e2_of(os.path.join(V6, H.V4, "_kiem", "du_doan_that_2611.jsonl"))
    fa = [f for f in acc if f in VN and f in AN and f in e0n and f in e2n]
    bakn = cache(NAT)
    miss = [f for f in fa if f not in bakn]
    assert not miss, f"thiếu DNSMOS tệp thật: {len(miss)}"
    sn = dict(zip(fa, B.diem_cls(m4, np.stack([VN[f] for f in fa])).tolist()))
    bh = {f: MN[f].get("bh") for f in fa}
    wa = {f: AN[f]["wada_db"] for f in fa}
    L += ["", "## 4. Tệp thật p1_tunhien_v1 dev (nhận; báo, không chọn)", "",
          f"- {len(fa)} tệp (cùng tập 2.55: vi {sum(f[:2] == 'vi' for f in fa)}, en {sum(f[:2] == 'en' for f in fa)}). «Oan» = tệp bị chặn mà bh ≥ 10 (thiếu bh coi là không xác nhận ồn, như kiem_x4_that) "
          "HOẶC WADA ≥ 10. Mẫu số = mọi tệp của ngôn ngữ.", "",
          "| ứng viên | oan bh ≥ 10: vi | en | gộp | oan WADA ≥ 10: vi | en | gộp | tổng bị chặn |", "|---|---|---|---|---|---|---|---|"]
    jn = {}
    for ten, d in [("X4 một mình", {f: sn[f] > T4 for f in fa})] + [(f"X4 \\| BAK < {b:g}", {f: sn[f] > T4 or bakn[f] < b for f in fa}) for b in GRID] \
            + [(f"BAK < {b:g} một mình", {f: bakn[f] < b for f in fa}) for b in GRID]:
        ch = [f for f in fa if d[f]]
        cells = []
        for oan in (lambda f: not (bh[f] is not None and bh[f] < 10), lambda f: wa[f] >= 10):
            for g in ("vi", "en", None):
                tot = [f for f in fa if g is None or f[:2] == g]
                cells.append(pct(sum(oan(f) for f in ch if f in set(tot)), len(tot)))
        L.append(f"| {ten} | " + " | ".join(cells) + f" | {len(ch)} |")
        jn[ten] = {"chan": len(ch), "oan_bh": [sum(not (bh[f] is not None and bh[f] < 10) for f in ch if g is None or f[:2] == g) for g in ("vi", "en", None)],
                   "oan_wada": [sum(wa[f] >= 10 for f in ch if g is None or f[:2] == g) for g in ("vi", "en", None)]}
    L += ["", "- Cổng 2.55 mục 3: chặn oan (bh ≥ 10) ≤ 2 % ở từng ngôn ngữ vi và en."]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"hang13_b": b13, "hang14_b": b14, "t_x4_1luong": T4, "luong": 1, "luat": "NHAT_KY 2.71",
               "v4_dev_hang13": r13, "v4_dev_hang14": r14, "x4_mot_minh_v4": {"a_star": base4["a_star"], "ro": [base4["ro"], base4["ro_n"]]},
               "v5_lac_quan": j5, "that_dev": jn}, open(OUT_J, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    lim.unregister() if hasattr(lim, "unregister") else None
    print("\n".join(L))


def selftest() -> None:
    rows = [{"b": 2.0, "a_star": 0.01, "ro": 50}, {"b": 2.5, "a_star": 0.03, "ro": 99}, {"b": 1.5, "a_star": 0.02, "ro": 50}, {"b": 3.0, "a_star": 0.019, "ro": 40}]
    assert chon_b(rows) == 1.5                                # b = 2,5 trượt (a*); hoà bắt rõ 50 → b nhỏ hơn
    assert chon_b([{"b": 2.0, "a_star": 0.05, "ro": 9}]) is None
    da = {"a": {"snr": 3.0, "is04": True, "bien": False}, "b": {"snr": 30.0, "is04": False, "bien": False}, "c": {"snr": 4.0, "is04": True, "bien": False},
          "d": {"snr": 20.0, "is04": False, "bien": False}}
    ca = {"a": "snr_x.1", "b": "goc", "c": "nen_x.1", "d": "snr_x.2"}
    r = dem({"a": True, "b": False, "c": True, "d": False}, list(da), da, {(10, 12): 0.0, (12, 15): 0.0, (15, 20): 0.0, (20, 99): 1.0}, ca, "snr_")
    assert (r["ro"], r["ro_n"]) == (1, 1) and r["a"] == (0, 2) and r["a_star"] == 0.0, r
    assert dem({"a": True, "b": False, "c": True, "d": False}, list(da), da, {(10, 12): 0.0, (12, 15): 0.0, (15, 20): 0.0, (20, 99): 1.0}, ca, "")["ro_n"] == 2
    print("selftest thu_dnsmos_3011: ĐẠT")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:2] == ["run"]:
        run()
    elif sys.argv[1:2] == ["selftest"]:
        selftest()
    else:
        raise SystemExit(__doc__)
