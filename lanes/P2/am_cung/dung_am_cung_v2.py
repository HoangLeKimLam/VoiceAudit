# -*- coding: utf-8 -*-
"""P2 — BO AM CUNG v2: tep THAT (nhan 01) cua ghi am ngoai doi ma he thong bao nham HOAC dat diem sat nguong, kem dong bao / kenh sat
nguong, fold theo nhom kenh va vector XLS-R gop 3 tang — de P3 / P4 / P5 hoc tranh vu oan.

Khac v1 (P0 tra loi 01/12, cau 2, 3, 7):
  * bo NHOM KENH GIU RIENG (tap do chung, giu_rieng.py) — v1 co 17 tep en thuoc nhom nay;
  * them 27 nhom kenh tieng Viet moi (p2x_caovi tru nhom giu rieng);
  * nhan sau sua cau 7: tep «no» = bi gan 02 / 03 o diem F theo nguong tu nhien tinh lai (tn_hc) HOAC theo nguong san pham
    trong scores.npz (sp, = v1); ghi them nhan theo nguong «max» (cach P2 de nghi cho ngoai doi);
  * them tep SAT NGUONG: khong no, nhung diem mot kenh (quy ve do dai tham chieu nhu lencal) >= nguong tu nhien o ngan sach gap doi F;
  * kem vector gop 3 tang 8 / 12 / 16 (6 144 chieu, GPU fp32) cua tung ban ghi.
Diem va nhan doc tu luot e2e GPU fp32 da chay (lanes/P2/nguong_gop/mo_phong.py: .tmp_v6/cache/p2_nguong_gop.pkl) — khong chay mo hinh nao.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v2.py
  python lanes/P2/am_cung/dung_am_cung_v2.py selftest
Ra: data_labels/v6/p2xamcung2/{manifest.json, nguyen_ban/*.wav, vector_gop.npz} · experts/P2/am_cung_v2/{manifest.json, card.json, README.md}
Kiem: python -m v6.data.kiem_bo data_labels/v6/p2xamcung2/manifest.json --moi ; python -m v6.data.lockbox check <manifest>

LUAT DUNG (ghi trong the): du lieu cao la TAP KIEM THU cua ca nhom. Mo hinh fold k CHI hoc ban ghi co meta.am_cung.fold != k
(fold = crc32(nhom kenh) % 5). Sau khi hoc, so tren scrape* / p2x_caovi phai cham bang dinh tuyen fold."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import dung_am_cung as V1  # noqa: E402

PHIEN_BAN = "v2"
TEN_BO = "p2xamcung2"
CACHE = os.path.join(BASE, ".tmp_v6", "cache")
RES = os.path.join(BASE, ".tmp_v6", "results")
BO_THAT = ("scrapevi", "scrapeen", "p2x_caovi")
ED = ("02", "03")
DT = 0.02
NS_F = {"f03": 0.01, "freg": 0.03, "fh": 0.005}
NS_SAT = {k: 2 * v for k, v in NS_F.items()}                        # sat nguong = vuot nguong tu nhien o ngan sach gap doi F
KENH_DOAN = {"ghep": ("pb", 0), "xoa": ("pb", 1), "den": ("pr", 2), "voi": ("pr", 3)}
CAU_HINH = "GPU fp32 (lanes/P2/lanh_tinh/chay_gpu.py), luot e2e _p2_scrape_all_gpu + _p2_caovi2_gpu; giai ma lai bang lanes/P2/nguong_gop"


# ------------------------------------------------------------------ ham thuan
def kenh_sat(diem: dict[str, float], T_no: dict[str, float], T_sat: dict[str, float]) -> list[dict]:
    """Kenh co diem >= nguong sat (ngan sach gap doi) — kem nguong F de biet con cach bao xa. Ham thuan."""
    return [{"chuyen_gia": k, "lane": V1.LANE[k], "diem": round(float(diem[k]), 5), "nguong_F": round(float(T_no[k]), 5),
             "nguong_sat": round(float(T_sat[k]), 5)} for k in T_sat if k in diem and diem[k] >= T_sat[k]]


def loai_ban_ghi(nhan: dict[str, str], sat: list[dict]) -> str | None:
    """'no' (bi gan 02 / 03 theo tn_hc hoac sp) · 'sat_nguong' · None (khong vao bo). Ham thuan."""
    if nhan.get("tn_hc") in ED or nhan.get("sp") in ED:
        return "no"
    return "sat_nguong" if sat else None


def dinh_doan(kenh: list[dict], ten: str) -> dict | None:
    """Vi tri khung co diem cao nhat cua mot kenh doan (qua cac kenh am thanh) -> {kenh_am, t_dinh_s}."""
    if ten not in KENH_DOAN:
        return None
    mang, cot = KENH_DOAN[ten]
    tot = max(((n, int(np.argmax(ch[mang][:, cot])), float(ch[mang][:, cot].max())) for n, ch in enumerate(kenh)), key=lambda x: x[2])
    return {"kenh_am": tot[0], "t_dinh_s": round(tot[1] * DT, 2)}


def dong_ve_v1(rows: list[dict]) -> list[dict]:
    """Dong ve (ticket rows cua giai ma lai) -> dang dong cua bo am cung v1."""
    out = []
    for r in rows:
        ca_tep = r.get("kind") == "global"
        out.append({"chuyen_gia": r.get("chuyen_gia"), "lane": V1.LANE.get(str(r.get("chuyen_gia")), "?"), "level2": r["level2"],
                    "pham_vi": "ca_tep" if ca_tep else "doan", "start": None if ca_tep else round(float(r["start"]), 2),
                    "end": None if ca_tep else round(float(r["end"]), 2), "diem": round(float(r.get("p", 0.0)), 5)})
    return out


def chuyen_gia_cua(r: dict) -> str | None:
    """Chuyen gia sinh ra dong, dung ham san pham (ticket.row_expert); loai la -> None."""
    from v6.product import ticket as TK
    try:
        return TK.row_expert(r["level2"], r)
    except KeyError:
        return None


# ------------------------------------------------------------------ du lieu
def giai_ma_dong(t, T: dict, lencal: dict, calib: dict) -> list[dict]:
    """Ticket rows (co start / end) cua tep theo nguong T (truoc lencal), luat _hc — giong mo_phong.cham_tep."""
    import nguong as NG
    from v6.product import ticket as TK
    import mo_phong as MP
    out = []
    for n, ch in enumerate(t.kenh):
        Ta = NG.theo_do_dai(T, t.lang, t.fold, ch["dur"], lencal)
        rows = NG.giai_ma(ch["pb"], ch["pr"], ch["head"], Ta)
        hp = NG.xac_suat_dau(calib, ch["head"], t.lang)
        tr = TK.to_ticket_rows_full(rows, MP.dur_tep(t), {"T": Ta, "head": ch["head"], "pb": ch["pb"], "pr": ch["pr"]}, hp)
        for r in tr["rows"]:
            if r["level2"][:2] in ED:
                out.append({**r, "kenh_am": n, "chuyen_gia": chuyen_gia_cua(r)})
    return out


def nguong_sat() -> dict:
    """{(ngon ngu, fold): {kenh: nguong}} tu nhien o ngan sach NS_SAT (cung Ctx9 / luat phan vi voi mo_phong)."""
    import mo_phong as MP
    ctx = MP.tao_ctx()
    ctx.dat_ngoai(None, "tn")
    return MP.nguong_bang(ctx, NS_SAT)


def vector_cua(ids: list[str]) -> tuple[np.ndarray, list[str]]:
    """Vector gop 3 tang cua cac id goc (tu cache p2_gop_<bo>.npz) -> (X theo thu tu ids, id thieu)."""
    kho = {}
    for b in BO_THAT:
        z = np.load(os.path.join(CACHE, f"p2_gop_{b}.npz"))
        kho.update({str(i): (b, n) for n, i in enumerate(z["ids"])})
    X = np.zeros((len(ids), 6144), np.float32)
    thieu, mo = [], {}
    for j, i in enumerate(ids):
        if i not in kho:
            thieu.append(i)
            continue
        b, n = kho[i]
        if b not in mo:
            mo[b] = np.load(os.path.join(CACHE, f"p2_gop_{b}.npz"))["X"]
        X[j] = mo[b][n]
    return X, thieu


def manifest_goc() -> dict[str, tuple[str, dict]]:
    out = {}
    for b in BO_THAT:
        with open(os.path.join(BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8") as fh:
            out.update({e["id"]: (b, e) for e in json.load(fh)})
    return out


# ------------------------------------------------------------------ dung
def chon(teps, KQ: dict, T_sat: dict, lencal: dict, calib: dict) -> list[dict]:
    """Moi tep that (khong giu rieng, khong K1 04) -> muc chon {t, loai, nhan, dong, sat}."""
    import mo_phong as MP
    out = []
    for t in teps:
        if t.exp != "01" or t.bo not in BO_THAT or t.giu or t.k1_04:
            continue
        nhan = {"sp": KQ["sp"][t.id], **{cd: KQ["F"]["nhan"][cd][t.id][0] for cd in ("tn_hc", "max_hc", "gop_hc")}}
        T_no = KQ["F"]["T"]["tn"][(t.lang, t.fold)]
        sat = kenh_sat(MP.diem_max(t, lencal, t.fold), T_no, T_sat[(t.lang, t.fold)])
        loai = loai_ban_ghi(nhan, sat)
        if loai is None:
            continue
        for s in sat:
            d = dinh_doan(t.kenh, s["chuyen_gia"])
            if d:
                s.update(d)
        dong = []
        if loai == "no":                                                # T0 = nguong san pham trong scores.npz (theo ngon ngu, truoc lencal)
            dong = dong_ve_v1(giai_ma_dong(t, T_no if nhan["tn_hc"] in ED else t.kenh[0]["T0"], lencal, calib))
        out.append({"t": t, "loai": loai, "nhan": nhan, "dong": dong, "sat": sat})
    return out


def ban_ghi(idx: int, c: dict, e: dict, wav_rel: str) -> dict:
    from v6.fusion.common_fx import apply_app_ns
    t = c["t"]
    m01 = apply_app_ns(e["meta"])
    meta = {k: m01[k] for k in V1.KEEP_META if k in m01}
    lanes = sorted({d["lane"] for d in c["dong"]} | {s["lane"] for s in c["sat"]})
    meta.update({"fold": t.fold, "level1": ["01_nguyen_ban"], "level2": [], "edits": [], "kenh": "goc",        # meta.fold cua bo cao goc la so cu
                 "am_cung": {"phien_ban": PHIEN_BAN, "goc": e["id"], "bo_goc": t.bo, "kieu_goc": e["kind"], "fold": t.fold, "nhom": t.nhom,
                             "loai": c["loai"], "nhan_he_thong": c["nhan"], "dong": c["dong"], "sat_nguong": c["sat"], "lane": lanes,
                             "cau_hinh_cham": CAU_HINH, "do_tin_cay_nhan": "01 có khả năng"}})
    if m01.get("app_ns"):
        meta["kenh_meta"] = {"khu_on_ung_dung": "WebRTC NS muc <= 2 ca tep (gia lap, quyet dinh 18 sua 01/12: ca tep -> 01)"}
    return {"id": f"p2x_amcung2_{idx:04d}", "kind": "nguyen_ban", "cfg": "goc", "src": e["id"], "wav": wav_rel, "meta": meta}


def in_thu(chons: list[dict], goc: dict) -> None:
    """In thong ke chon + dung luong am thanh se chep (khong ghi gi)."""
    print("theo (lang, loai):", Counter((c["t"].lang, c["loai"]) for c in chons).most_common())
    print("theo bo:", Counter(c["t"].bo for c in chons))
    print("dong no:", Counter(d["chuyen_gia"] for c in chons for d in c["dong"]).most_common())
    print("sat:", Counter(s["chuyen_gia"] for c in chons for s in c["sat"]).most_common())
    print("no ma khong co dong:", sum(c["loai"] == "no" and not c["dong"] for c in chons))
    from v6 import common as C
    mb = sum(os.path.getsize(C.abs_wav(goc[c["t"].id][1]["wav"])) for c in chons) / 2 ** 20
    print(f"{len(chons)} tep · am thanh {mb:.0f} MB")


def selftest() -> None:
    T_no = {"ghep": 0.9, "nen": 0.95}
    T_s = {"ghep": 0.8, "nen": 0.9}
    s = kenh_sat({"ghep": 0.85, "nen": 0.5}, T_no, T_s)
    assert [x["chuyen_gia"] for x in s] == ["ghep"] and s[0]["lane"] == "P4" and s[0]["nguong_F"] == 0.9
    assert loai_ban_ghi({"tn_hc": "02", "sp": "01"}, []) == "no" and loai_ban_ghi({"tn_hc": "01", "sp": "03"}, []) == "no"
    assert loai_ban_ghi({"tn_hc": "04", "sp": "01"}, s) == "sat_nguong" and loai_ban_ghi({"tn_hc": "01", "sp": "01"}, []) is None
    pb = np.zeros((50, 6), np.float32)
    pb[7, 0] = 0.9
    k = [{"pb": pb, "pr": pb}, {"pb": pb * 0.5, "pr": pb}]
    assert dinh_doan(k, "ghep") == {"kenh_am": 0, "t_dinh_s": 0.14} and dinh_doan(k, "nen") is None
    d = dong_ve_v1([{"level2": "02_nen_toan_cuc", "kind": "global", "start": 0, "end": 9, "p": 0.7, "chuyen_gia": "nen"},
                    {"level2": "02_ghep_noi", "kind": "segment", "start": 1.234, "end": 1.5, "p": 0.99, "chuyen_gia": "ghep"}])
    assert d[0]["pham_vi"] == "ca_tep" and d[0]["start"] is None and d[1]["start"] == 1.23 and d[1]["lane"] == "P4"
    assert chuyen_gia_cua({"level2": "02_giong_cuc_bo"}) == "voi" and chuyen_gia_cua({"level2": "khong_co"}) is None
    assert NS_SAT == {"f03": 0.02, "freg": 0.06, "fh": 0.01}
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="dung", choices=("dung", "thu", "selftest"), help="thu: chon va in thong ke, khong ghi gi")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    import mo_phong as MP
    from v6 import common as C
    from v6.product import calib as CB
    import the_am_cung_v2 as TH
    with open(os.path.join(RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    out_dir = os.path.join(BASE, "data_labels", "v6", TEN_BO)
    ex_dir = os.path.join(BASE, "experts", "P2", f"am_cung_{PHIEN_BAN}")
    if a.cmd == "dung" and (os.path.exists(out_dir) or os.path.exists(ex_dir)):
        raise SystemExit(f"{out_dir} hoac {ex_dir} da co — chuyen sang _quarantine truoc (khong ghi de du lieu)")
    with open(os.path.join(CACHE, "p2_nguong_gop.pkl"), "rb") as fh:
        KQ = pickle.load(fh)
    teps, _ = MP.nap_cao()
    chons = chon(teps, KQ, nguong_sat(), lencal, CB.load("h2"))
    goc = manifest_goc()
    if a.cmd == "thu":
        in_thu(chons, goc)
        return 0
    wav_dir = os.path.join(out_dir, "nguyen_ban")
    os.makedirs(wav_dir)
    recs = []
    for c in sorted(chons, key=lambda c: (c["t"].lang, c["loai"], c["t"].id)):
        b, e = goc[c["t"].id]
        dst = os.path.join(wav_dir, f"p2x_amcung2_{len(recs):04d}.wav")
        shutil.copyfile(C.abs_wav(e["wav"]), dst)
        recs.append(ban_ghi(len(recs), c, e, C.rel_v4(dst)))
    X, thieu = vector_cua([r["src"] for r in recs])
    np.savez_compressed(os.path.join(out_dir, "vector_gop.npz"), ids=np.array([r["id"] for r in recs]), src=np.array([r["src"] for r in recs]),
                        X=X, co_vector=np.array([r["src"] not in thieu for r in recs]))
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(recs, fh, ensure_ascii=False, indent=1)
    n_that = Counter(t.lang for t in teps if t.exp == "01" and t.bo in BO_THAT and not t.giu and not t.k1_04)
    TH.ghi(recs, dict(n_that), thieu, ex_dir, out_dir)
    print(f"{len(recs)} ban ghi · thieu vector {len(thieu)} -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
