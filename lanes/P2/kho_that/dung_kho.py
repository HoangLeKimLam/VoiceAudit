# -*- coding: utf-8 -*-
"""P2 — KHO PHAN VI TEP THAT NGOAI DOI cho ho so (K9, P1): phan vi 0..100 cua (a) cac so do tin hieu (v6.product.signals) va (b) diem tung
chuyen gia, tinh tren ghi am that cao + cac hang «Nhan 01 phu nhung gi». Dinh dang trung voi thu san pham dang doc:
  refbank_signals.json = {"nguon", "tables": {ngon ngu: {so do: [101 diem phan vi]}}}        (thay .tmp_v6/results/refbank_signals.json)
  refs_diem.json       = {ngon ngu: {chuyen gia: [101 diem phan vi]}}                        (thay muc "refs" cua tep nguong)
Hai bang mac dinh chi tinh tren tep that NGUYEN BAN (hang 0_goc). Bang rieng tung hang o theo_hang.json. Thanh vien o thanh_vien.json.

Thanh vien = tep duoc cham (K1 khong 04) trong hai luot e2e: bo cao (tep that nguyen ban + tep khu on ung dung da doi nhan 01) va bo lanh tinh
ghep cap p2xlanh*. Am thanh nap qua K1 co ban (16 kHz, nhu ho so). Diem chuyen gia lay tu scores.npz cua luot e2e (cau hinh cham ghi trong the).

  python lanes/P2/kho_that/dung_kho.py [--phien-ban v1]        ·        python lanes/P2/kho_that/dung_kho.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

RES = os.path.join(BASE, ".tmp_v6", "results")
E2E = os.path.join(BASE, ".tmp_v6", "e2e9")
NGUON = (("_p2_scrape_all_gpu", ("scrapevi", "scrapeen")), ("_p2_lanh_gpu", ("p2xlanhvi", "p2xlanhen")))
NGUON_V2 = NGUON + (("_p2_caovi2_gpu", ("p2x_caovi",)),)                 # v2: them 37 nhom kenh tieng Viet moi
NGUON_V3 = NGUON_V2 + (("_p2_caoen3_gpu", ("p2x_caoen",)),)              # v3: them 46 nhom kenh tieng Anh moi (bo 379 tep, 13/12)
NGUON_THEO_BAN = {"v1": NGUON, "v2": NGUON_V2, "v3": NGUON_V3}
BO_GIU_THEM = ("p2x_caoen",)  # chua co trong giu_rieng.BO_GIU (cho P0 chot); kho van bo nhom giu rieng theo cung luat crc32 cho chac
BO_GOC = {"p2xlanhvi": "scrapevi", "p2xlanhen": "scrapeen"}                # bo lanh tinh ghep cap -> bo cao goc (de ap luat giu rieng)
C04 = ("04", "tu_choi")
HANG = {"0_goc": "tệp thật nguyên bản (cào, kênh không chuyên)", "1_nen_khi_ghi": "nén khi ghi (MP3, AAC, Opus, AMR)", "2_nen_lai": "nén lại nhiều lần",
        "3_thiet_bi": "tinh chỉnh mặc định của thiết bị (tự chỉnh mức, lọc thông cao, cân âm lượng, EQ)", "4_tan_so": "đổi định dạng / tần số lấy mẫu",
        "5_cat_muc_toc_do": "cắt đầu–cuối, đổi âm lượng tổng, tốc độ ± 5 %", "6_khu_on_ung_dung": "khử ồn đơn sơ có sẵn của ứng dụng (WebRTC NS mức 0–2)",
        "khac": "ngoài sáu hàng: DTX, rớt gói, tạm dừng ghi, cổng ồn"}
SIG_TEP, SIG_DOAN = ("nf_file", "tilt_file"), ("noise_step", "inout_nf", "inout_tilt")
KENH = ("ghep", "xoa", "den", "voi", "spl", "ttsr")
DAU = ("nen", "giong", "ttsf")
MIN_BANG = 20
DICH_TEP, DICH_NGUOI = 10, 5


def thanh_vien(nguon: tuple = NGUON, bo_giu_rieng: bool = False) -> list[dict]:
    """Moi tep that duoc cham cua cac luot e2e, kem hang, ngon ngu, nhom kenh (= nguoi noi theo quy uoc bo cao), fold.
    bo_giu_rieng: bo nhom kenh giu rieng (tap do chung, P0 cau 3 / 10 ngay 01/12) — ap ca cho bo lanh tinh ghep cap tu bo cao."""
    from v6 import common as C
    from v6.boundary import detect as D
    sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
    import giu_rieng as GR
    out = []
    for tag, sets in nguon:
        rows = {r["id"]: r for r in json.load(open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]}
        for s in sets:
            for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
                r = rows.get(e["id"])
                if r is None or r.get("k1") in C04 or r["exp"] != "01":
                    continue
                bo = BO_GOC.get(s, s)
                nhom = str(e["meta"].get("person"))
                if bo_giu_rieng and (GR.giu_rieng_cua(bo, nhom) or (bo in BO_GIU_THEM and GR.la_giu_rieng(nhom))):
                    continue
                km = e["meta"].get("kenh_meta") or {}
                hang = km.get("hang") if s in BO_GOC else "0_goc" if e["kind"] == "nguyen_ban" else "6_khu_on_ung_dung"
                if hang == "goc":                                    # ban sao tep goc trong bo lanh tinh: da co o hang 0_goc
                    continue
                if hang not in HANG:
                    raise ValueError(f"{e['id']} ({s}): hang {hang!r} khong thuoc {sorted(HANG)}")
                out.append({"id": e["id"], "wav": C.abs_wav(e["wav"]), "lang": s[-2:], "hang": hang, "dieu_kien": e["meta"].get("cond"), "nhom": str(e["meta"].get("person")),
                            "goc": e["meta"].get("base", e["id"]), "fold": D.person_fold(e["meta"]), "nhan_he_thong": r["got"],
                            "npz": os.path.join(E2E, f"e2e_v9F{tag}_s0of1", e["id"], "scores.npz")})
    return out


def so_do(y: np.ndarray, rng: random.Random) -> dict[str, list[float]]:
    """So do ca tep + 3 doan ngau nhien dai 0,8-4 s (nhu v6.product.refbank.build)."""
    from v6.product import signals as S
    dur = len(y) / S.SR
    out: dict[str, list[float]] = {"nf_file": [S.nf_db(y)], "tilt_file": [S.tilt_db(y)], "noise_step": [], "inout_nf": [], "inout_tilt": []}
    for _ in range(3):
        L = rng.uniform(0.8, 4.0)
        if dur < L + 4.0:
            continue
        a = rng.uniform(1.5, dur - L - 1.5)
        for key, v in (("noise_step", S.noise_step(y, a, a + L)), ("inout_nf", S.inout_nf(y, a, a + L)), ("inout_tilt", S.inout_tilt(y, a, a + L))):
            out[key].append(v)
    return {k: [float(x) for x in v if np.isfinite(x)] for k, v in out.items()}


def diem(npz_path: str) -> dict[str, float]:
    """Diem lon nhat tung kenh khung + diem dau ca tep (cung dinh nghia voi fuse9.Ctx9.export_refs)."""
    z = np.load(npz_path, allow_pickle=True)
    pb, pr = z["pb0"], z["pr0"]
    out = {"ghep": float(pb[:, 0].max()), "xoa": float(pb[:, 1].max())}
    out.update({k: float(pr[:, 2 + c].max()) for c, k in enumerate(KENH[2:]) if 2 + c < pr.shape[1]})
    head = z["head0"].item()                                         # e2e luu dau ca tep duoi dang chuoi JSON
    out.update({k: float(v) for k, v in (json.loads(head) if isinstance(head, str) else head or {}).items() if k in DAU})
    return out


def bang(v: list[float]) -> list[float]:
    return [round(float(x), 5) for x in np.percentile(np.asarray(v, float), np.arange(0, 101))]


def gom(recs: list[dict], keys: tuple) -> dict[str, list[float]]:
    return {k: [x for r in recs for x in r["so"].get(k, [])] for k in keys}


def bang_theo_ngon_ngu(recs: list[dict]) -> tuple[dict, dict]:
    """(bang so do tin hieu, bang diem chuyen gia) theo ngon ngu; bo bang co <= MIN_BANG gia tri."""
    sig, ref = {}, {}
    for lg in sorted({r["lang"] for r in recs}):
        rl = [r for r in recs if r["lang"] == lg]
        sig[lg] = {k: bang(v) for k, v in gom(rl, SIG_TEP + SIG_DOAN).items() if len(v) > MIN_BANG}
        ref[lg] = {k: bang([r["diem"][k] for r in rl if k in r["diem"]]) for k in KENH + DAU if sum(k in r["diem"] for r in rl) > MIN_BANG}
    return sig, ref


def do_phu(recs: list[dict]) -> list[dict]:
    out = []
    for h in HANG:
        for lg in ("vi", "en"):
            rl = [r for r in recs if r["hang"] == h and r["lang"] == lg]
            out.append({"hang": h, "mo_ta": HANG[h], "lang": lg, "so_tep": len(rl), "so_tep_goc": len({r["goc"] for r in rl}), "so_nguoi_noi": len({r["nhom"] for r in rl}),
                        "dieu_kien": sorted({r["dieu_kien"] for r in rl if r["dieu_kien"]}), "dat": len(rl) >= DICH_TEP and len({r["nhom"] for r in rl}) >= DICH_NGUOI})
    return out


def ngoai_khoang(v: list[float], tab: list[float]) -> float:
    """Ti le gia tri nam ngoai khoang [p5, p95] cua mot bang phan vi (= se bi ho so ghi «bat thuong» neu dung bang do)."""
    a = np.asarray(v, float)
    return float(((a <= tab[5]) | (a >= tab[95])).mean()) if len(a) else float("nan")


def so_voi_kho_cu(goc: list[dict], sig_moi: dict, ref_moi: dict) -> list[str]:
    """Tep that ngoai doi nam o dau so voi kho hien tai (tep that tu nhien)?"""
    cu_sig = json.load(open(os.path.join(RES, "refbank_signals.json"), encoding="utf-8"))["tables"]
    cu_ref = json.load(open(os.path.join(RES, "thresholds_v9F.json"), encoding="utf-8"))["refs"]
    L = ["| Ngôn ngữ | Số đo / điểm | Trung vị kho hiện tại (tự nhiên) | Trung vị kho mới (ngoài đời) | Tệp ngoài đời bị kho hiện tại ghi «bất thường» (ngoài p5–p95; kỳ vọng 10 %) | Tệp ngoài đời ≥ p99 của kho hiện tại (kỳ vọng 1 %) |",
         "|---|---|---|---|---|---|"]
    for lg in sorted(sig_moi):
        rl = [r for r in goc if r["lang"] == lg]
        for k in SIG_TEP + SIG_DOAN:
            if k in cu_sig.get(lg, {}) and k in sig_moi[lg]:
                v = gom(rl, (k,))[k]
                L.append(f"| {lg} | {k} | {cu_sig[lg][k][50]:.2f} | {sig_moi[lg][k][50]:.2f} | {ngoai_khoang(v, cu_sig[lg][k]) * 100:.0f} % | {np.mean(np.asarray(v) >= cu_sig[lg][k][99]) * 100:.1f} % |")
        for k in KENH + DAU:
            if k in cu_ref.get(lg, {}) and k in ref_moi[lg]:
                v = [r["diem"][k] for r in rl if k in r["diem"]]
                L.append(f"| {lg} | điểm {k} | {cu_ref[lg][k][50]:.3f} | {ref_moi[lg][k][50]:.3f} | {ngoai_khoang(v, cu_ref[lg][k]) * 100:.0f} % | {np.mean(np.asarray(v) >= cu_ref[lg][k][99]) * 100:.1f} % |")
    return L


def selftest() -> None:
    rng = np.random.default_rng(0)
    y = (rng.standard_normal(16000 * 12) * 0.05).astype(np.float32)
    s = so_do(y, random.Random("x"))
    assert len(s["nf_file"]) == 1 and len(s["noise_step"]) == 3 and so_do(y, random.Random("x")) == s and so_do(y[:16000 * 3], random.Random("x"))["inout_nf"] == []
    t = bang(list(range(101)))
    assert len(t) == 101 and t[0] == 0 and t[50] == 50 and t[100] == 100
    assert abs(ngoai_khoang([0, 50, 100, 5, 95], t) - 0.8) < 1e-12 and np.isnan(ngoai_khoang([], t))
    recs = [{"hang": "0_goc", "lang": "vi", "goc": f"g{n}", "nhom": f"n{n % 6}", "dieu_kien": None, "so": {"nf_file": [-50.0 - n]}, "diem": {"giong": n / 30}} for n in range(30)]
    d = {(x["hang"], x["lang"]): x for x in do_phu(recs)}
    assert d[("0_goc", "vi")]["dat"] and d[("0_goc", "vi")]["so_nguoi_noi"] == 6 and not d[("0_goc", "en")]["dat"] and d[("2_nen_lai", "vi")]["so_tep"] == 0
    sig, ref = bang_theo_ngon_ngu(recs)
    assert list(sig) == ["vi"] and list(sig["vi"]) == ["nf_file"] and list(ref["vi"]) == ["giong"] and abs(ref["vi"]["giong"][100] - 29 / 30) < 1e-4
    print("selftest dat")


def viet(out: str, ten: str, obj) -> None:
    json.dump(obj, open(os.path.join(out, ten), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="dung", choices=("dung", "selftest"))
    ap.add_argument("--phien-ban", default="v1", choices=sorted(NGUON_THEO_BAN))
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="chay mo hinh nhan dang loi cua K1 tren GPU (CPU: ~1,3 s / tep; GPU: ~0,1 s). Can PYTHONPATH toi .cache/gpu_lib")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    if a.gpu:
        sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "lanh_tinh"))
        import chay_gpu
        chay_gpu.va_gpu()
    from vaudit import k1
    out = os.path.join(BASE, "experts", "P2", f"kho_that_{a.phien_ban}")
    os.makedirs(out, exist_ok=True)
    v1 = a.phien_ban == "v1"
    nguon = NGUON_THEO_BAN[a.phien_ban]
    recs, hong, t0 = thanh_vien(nguon, bo_giu_rieng=not v1), [], time.time()
    print(f"{len(recs)} thanh vien", flush=True)
    for n, r in enumerate(recs, 1):
        ck = k1.check(r["wav"], extended=False)
        if not ck.get("channels") or not os.path.exists(r["npz"]):
            hong.append(r["id"])
            continue
        r["so"], r["diem"] = so_do(np.asarray(ck["channels"][0], np.float32), random.Random(f"{a.seed}-{r['id']}")), diem(r["npz"])
        if n % 400 == 0:
            print(f"  {n}/{len(recs)} · {(time.time() - t0) / n:.2f} s/tep", flush=True)
    recs = [r for r in recs if "so" in r]
    goc = [r for r in recs if r["hang"] == "0_goc"]
    sig, ref = bang_theo_ngon_ngu(goc)
    theo_hang = {}
    for h in HANG:
        s, d = bang_theo_ngon_ngu([r for r in recs if r["hang"] == h])
        theo_hang[h] = {"mo_ta": HANG[h], "so_do": s, "diem": d}
    phu = do_phu(recs)
    mo_ta_nguon = (f"{len(goc)} tệp thật ngoài đời («01 có khả năng»: cào kênh không chuyên, vi + en), 3 đoạn ngẫu nhiên mỗi tệp"
                   f"{'' if v1 else ', không gồm nhóm giữ riêng'} — experts/P2/kho_that_{a.phien_ban}")
    viet(out, "refbank_signals.json", {"nguon": mo_ta_nguon, "tables": sig})
    viet(out, "refs_diem.json", ref)
    viet(out, "theo_hang.json", theo_hang)
    viet(out, "thanh_vien.json", [{k: r[k] for k in ("id", "lang", "hang", "dieu_kien", "nhom", "goc", "fold", "nhan_he_thong")} for r in recs])
    viet(out, "card.json", {"ten": f"kho_that_{a.phien_ban}", "lane": "P2", "ngay": time.strftime("%Y-%m-%d"), "so_thanh_vien": len(recs), "bo_qua": hong,
                            "nguon_e2e": [t for t, _ in nguon],
                            "bo_nhom_giu_rieng": (not v1) and ("10 nhóm vi + 12 nhóm en (lanes/P2/nguong_gop/GIU_RIENG.md), cả bản lành tính ghép cặp của chúng"
                                                               + ("; p2x_caoen: bỏ nhóm có crc32('giu_rieng:<nhom>') % 3 == 0 (cùng luật, chờ P0 chốt)" if a.phien_ban == "v3" else "")),
                            "so_tep_goc": {lg: sum(r["lang"] == lg for r in goc) for lg in ("vi", "en")},
                            "so_nhom_kenh_goc": {lg: len({r["nhom"] for r in goc if r["lang"] == lg}) for lg in ("vi", "en")},
                            "fold_goc": {lg: sorted({r["fold"] for r in goc if r["lang"] == lg}) for lg in ("vi", "en")},
                            "do_phu": phu, "dich": {"so_tep_moi_hang": DICH_TEP, "so_nguoi_noi_moi_hang": DICH_NGUOI},
                            "cau_hinh_cham_diem": "GPU fp32 (lanes/P2/lanh_tinh/chay_gpu.py) — khác cấu hình phát hành int8 trên CPU; bảng điểm chuyên gia phải tính lại bằng int8 trước khi gắn vào sản phẩm",
                            "do_tin_cay_nhan": "«01 có khả năng» (bản cào đã qua QC), chưa phải tệp chắc chắn 01; các hàng 1–5 là giả lập bằng ffmpeg trên tệp thật, chưa phải ứng dụng thật",
                            "luu_y_fold": "bộ cào là tập kiểm thử của nhóm; kho chỉ dùng để ghi phân vị trong hồ sơ (cờ «bất thường» không đổi nhãn tệp). Không dùng kho để đặt ngưỡng.",
                            "tai_tao": f"python lanes/P2/kho_that/dung_kho.py --phien-ban {a.phien_ban}"})
    L = [f"# Kho phân vị tệp thật ngoài đời — kho_that_{a.phien_ban}\n", f"Sinh bởi `lanes/P2/kho_that/dung_kho.py` ngày {time.strftime('%d/%m/%Y')}. {len(recs)} thành viên, trong đó {len(goc)} tệp thật nguyên bản.\n",
         "## Độ phủ theo hàng «Nhãn 01 phủ những gì» (đích: mỗi hàng ≥ 10 tệp, ≥ 5 người nói)\n", "| Hàng | Ngôn ngữ | Số tệp | Số tệp gốc | Số người nói (nhóm kênh) | Đạt |", "|---|---|---|---|---|---|"]
    L += [f"| {x['hang']} — {x['mo_ta']} | {x['lang']} | {x['so_tep']} | {x['so_tep_goc']} | {x['so_nguoi_noi']} | {'đạt' if x['dat'] else '**chưa**'} |" for x in phu]
    L += ["\n## Tệp thật ngoài đời nằm ở đâu so với kho hiện tại (tệp thật tự nhiên)\n"] + so_voi_kho_cu(goc, sig, ref)
    open(os.path.join(out, "DO_PHU.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"bo qua {len(hong)} tep · {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
