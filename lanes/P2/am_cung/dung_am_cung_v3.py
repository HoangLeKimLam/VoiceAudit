# -*- coding: utf-8 -*-
"""P2 — BO AM CUNG v3 = v2 + bo tieng Anh moi p2x_caoen (379 tep, 46 nhom kenh, cao 11-13/12).

Cach dung giong v2 (dung_am_cung_v2.py — dung lai cac ham cua no), khac:
  * them luot e2e _p2_caoen3_gpu (bo p2x_caoen) vao nguon tep that;
  * p2x_caoen chua co trong giu_rieng.BO_GIU (cho P0 chot) — o day VAN bo nhom giu rieng cua no theo cung luat crc32 (la_giu_rieng),
    vi bo am cung la du lieu HOC, khong duoc chua tap do chung tuong lai;
  * nhan he thong cua tep cu (scrapevi / scrapeen / p2x_caovi) lay nguyen tu .tmp_v6/cache/p2_nguong_gop.pkl nhu v2 (khong chay lai
    mo_phong — tranh ghi de pkl va KET_QUA_NGUONG_GOP.md); tep p2x_caoen duoc giai ma lai bang CUNG cac nguong da luu trong pkl
    (T["F"][kieu][(lang, fold)]) va cung luat cham (mo_phong.cham_het). Che do 'thu' kiem lai cong cu nay tren tep cu: phai khop pkl.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v3.py thu     # kiem + thong ke, khong ghi
  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/am_cung/dung_am_cung_v3.py         # dung
  python lanes/P2/am_cung/dung_am_cung_v3.py selftest
Can: .tmp_v6/cache/p2_gop_p2x_caoen.npz (lanes/P2/dau_ca_tep/trich_gop.py --sets p2x_caoen).
Ra: data_labels/v6/p2xamcung3/{manifest.json, nguyen_ban/*.wav, vector_gop.npz, README.md} · experts/P2/am_cung_v3/{manifest.json, card.json, README.md}
Kiem: python -m v6.data.kiem_bo data_labels/v6/p2xamcung3/manifest.json --moi ; python -m v6.data.lockbox check <manifest>"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import zlib
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import dung_am_cung_v2 as V2  # noqa: E402

PHIEN_BAN = "v3"
TEN_BO = "p2xamcung3"
TIEN_TO_ID = "p2x_amcung3_"
TAG_EN = "_p2_caoen3_gpu"
BO_EN = "p2x_caoen"
BO_THAT = V2.BO_THAT + (BO_EN,)
CHE_DO = ("tn_hc", "max_hc", "gop_hc")
CAU_HINH = V2.CAU_HINH + f" + {TAG_EN} (p2x_caoen: giai ma lai bang nguong luu trong p2_nguong_gop.pkl)"


# ------------------------------------------------------------------ ham thuan
def T_cua(T: dict, che_do: str, lang: str, fold: int, kenh_doan: tuple) -> dict:
    """Nguong dung de cham mot tep — cung luat voi mo_phong.chay: tn -> nguong tu nhien; <kieu>_hc -> dau ca tep tu nhien, kenh doan theo kieu."""
    kieu = che_do.split("_")[0]
    if kieu == "tn":
        return T["tn"][(lang, fold)]
    return {**T["tn"][(lang, fold)], **{k: T[kieu][(lang, fold)][k] for k in kenh_doan}}


def fold_nhom(nhom: str) -> int:
    """Fold san pham dinh tuyen = crc32(nhom kenh) % 5 (v6.boundary.detect.person_fold)."""
    return zlib.crc32(str(nhom).encode("utf-8")) % 5


def doi_id(rec: dict, idx: int) -> dict:
    """Ban ghi v2 -> v3: id moi, phien ban moi, wav moi (tao ban sao, khong sua ban ghi vao)."""
    meta = {**rec["meta"], "am_cung": {**rec["meta"]["am_cung"], "phien_ban": PHIEN_BAN, "cau_hinh_cham": CAU_HINH}}
    return {**rec, "id": f"{TIEN_TO_ID}{idx:04d}", "meta": meta}


# ------------------------------------------------------------------ du lieu
def nap_tep() -> list:
    """Tep cao cua v2 + p2x_caoen; danh dau giu rieng cho p2x_caoen theo luat crc32 (chua co trong BO_GIU)."""
    import giu_rieng as GR
    import mo_phong as MP
    MP.TAGS = {**MP.TAGS, TAG_EN: (BO_EN,)}
    teps, _ = MP.nap_cao()
    for t in teps:
        if t.bo == BO_EN:
            t.giu = GR.la_giu_rieng(t.nhom)
    return teps


def nhan_moi(teps: list, KQ: dict, lencal: dict, calib: dict) -> dict:
    """{che do: {id: (nhan, dong)}} cho cac tep truyen vao, cham bang nguong F luu trong pkl."""
    import mo_phong as MP
    import nguong as NG
    T = KQ["F"]["T"]
    return {cd: MP.cham_het(teps, lambda t, n, cd=cd: T_cua(T, cd, t.lang, t.fold, NG.DOAN), True, lencal, calib) for cd in CHE_DO}


def kiem_cong_cu(teps: list, KQ: dict, lencal: dict, calib: dict) -> float:
    """Giai ma lai tep that cu bang T_cua -> ti le khop nhan trong pkl (moi che do). Phai = 1."""
    cu = [t for t in teps if t.bo in V2.BO_THAT and t.exp == "01" and not t.k1_04]
    moi = nhan_moi(cu, KQ, lencal, calib)
    khop = [moi[cd][t.id][0] == KQ["F"]["nhan"][cd][t.id][0] for cd in CHE_DO for t in cu]
    return sum(khop) / max(len(khop), 1)


def KQ_mo_rong(KQ: dict, teps: list, lencal: dict, calib: dict) -> dict:
    """Ban sao KQ (chi cac khoa chon() dung) co them nhan cua tep p2x_caoen."""
    en = [t for t in teps if t.bo == BO_EN and not t.k1_04]
    moi = nhan_moi(en, KQ, lencal, calib)
    nhan = {cd: {**KQ["F"]["nhan"][cd], **moi[cd]} for cd in CHE_DO}
    return {"sp": {**KQ["sp"], **{t.id: t.got for t in teps if t.bo == BO_EN}}, "F": {"T": KQ["F"]["T"], "nhan": nhan}}


def vector_cua(ids: list[str]) -> tuple[np.ndarray, list[str]]:
    V2.BO_THAT = BO_THAT
    return V2.vector_cua(ids)


def manifest_goc() -> dict[str, tuple[str, dict]]:
    V2.BO_THAT = BO_THAT
    return V2.manifest_goc()


def chon(teps: list, KQ: dict, T_sat: dict, lencal: dict, calib: dict) -> list[dict]:
    V2.BO_THAT = BO_THAT
    return V2.chon(teps, KQ, T_sat, lencal, calib)


def kiem_fold(chons: list[dict]) -> list[str]:
    """Id co fold e2e lech crc32(nhom kenh) % 5 — bo am cung phai dung fold san pham dinh tuyen."""
    return [c["t"].id for c in chons if c["t"].fold != fold_nhom(c["t"].nhom)]


def selftest() -> None:
    T = {"tn": {("en", 1): {"ghep": 0.9, "nen": 0.8}}, "max": {("en", 1): {"ghep": 0.95, "nen": 0.99}}}
    assert T_cua(T, "tn_hc", "en", 1, ("ghep",)) == {"ghep": 0.9, "nen": 0.8}
    assert T_cua(T, "max_hc", "en", 1, ("ghep",)) == {"ghep": 0.95, "nen": 0.8}
    assert T["tn"][("en", 1)] == {"ghep": 0.9, "nen": 0.8}                         # khong sua bang nguong
    r = {"id": "p2x_amcung2_0001", "wav": "w", "meta": {"lang": "en", "am_cung": {"phien_ban": "v2", "fold": 1}}}
    r3 = doi_id(r, 7)
    assert r3["id"] == "p2x_amcung3_0007" and r3["meta"]["am_cung"]["phien_ban"] == "v3" and r3["meta"]["am_cung"]["fold"] == 1
    assert r["id"] == "p2x_amcung2_0001" and r["meta"]["am_cung"]["phien_ban"] == "v2"
    assert fold_nhom("yt:abc") == zlib.crc32(b"yt:abc") % 5 and BO_THAT[-1] == BO_EN and len(BO_THAT) == 4
    print("selftest dat")


# ------------------------------------------------------------------ dung
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="dung", choices=("dung", "thu", "selftest"), help="thu: kiem cong cu + thong ke, khong ghi gi")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    from v6 import common as C
    from v6.product import calib as CB
    import the_am_cung_v3 as TH
    out_dir = os.path.join(BASE, "data_labels", "v6", TEN_BO)
    ex_dir = os.path.join(BASE, "experts", "P2", f"am_cung_{PHIEN_BAN}")
    if a.cmd == "dung" and (os.path.exists(out_dir) or os.path.exists(ex_dir)):
        raise SystemExit(f"{out_dir} hoac {ex_dir} da co — chuyen sang _quarantine truoc (khong ghi de du lieu)")
    with open(os.path.join(V2.RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    with open(os.path.join(V2.CACHE, "p2_nguong_gop.pkl"), "rb") as fh:
        KQ = pickle.load(fh)
    calib = CB.load("h2")
    teps = nap_tep()
    ty = kiem_cong_cu(teps, KQ, lencal, calib)
    print(f"kiem cong cu: giai ma lai tep cu khop pkl {100 * ty:.2f} %", flush=True)
    if ty < 1.0:
        raise SystemExit("giai ma lai khong khop pkl — nhan p2x_caoen se khong cung thuoc do voi tep cu, dung lai")
    chons = chon(teps, KQ_mo_rong(KQ, teps, lencal, calib), V2.nguong_sat(), lencal, calib)
    lech = kiem_fold(chons)
    if lech:
        raise SystemExit(f"{len(lech)} tep co fold e2e lech crc32(nhom) % 5, vi du {lech[:3]}")
    goc = manifest_goc()
    en = [t for t in teps if t.bo == BO_EN]
    print(f"p2x_caoen: {len(en)} tep · giu rieng {sum(t.giu for t in en)} · K1 04 {sum(t.k1_04 for t in en)} · "
          f"nhom {len({t.nhom for t in en})} (giu rieng {len({t.nhom for t in en if t.giu})})")
    if a.cmd == "thu":
        V2.in_thu(chons, goc)
        return 0
    wav_dir = os.path.join(out_dir, "nguyen_ban")
    os.makedirs(wav_dir)
    recs = []
    for c in sorted(chons, key=lambda c: (c["t"].lang, c["loai"], c["t"].id)):
        _, e = goc[c["t"].id]
        dst = os.path.join(wav_dir, f"{TIEN_TO_ID}{len(recs):04d}.wav")
        shutil.copyfile(C.abs_wav(e["wav"]), dst)
        rec = doi_id(V2.ban_ghi(len(recs), c, e, C.rel_v4(dst)), len(recs))
        recs.append(rec)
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
