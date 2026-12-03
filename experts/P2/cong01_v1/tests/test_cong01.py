# -*- coding: utf-8 -*-
"""Test goi cong01_v1 (CPU, numpy; khong can pytest).
Chay: .venv/Scripts/python.exe experts/P2/cong01_v1/tests/test_cong01.py      (hoac: python -m pytest experts/P2/cong01_v1/tests -q)"""
from __future__ import annotations

import importlib.util
import os
import pickle
import sys

import numpy as np

GOI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, GOI)
import score as SC  # noqa: E402
import signs as SG  # noqa: E402

MAU = os.path.join(GOI, "tests", "mau.pkl")
HOC_CONG = os.path.join(GOI, "..", "..", "..", "lanes", "P2", "cong01", "hoc_cong.py")
_CACHE: dict = {}


def _cong() -> SC.Cong01:
    if "cong" not in _CACHE:
        _CACHE["cong"] = SC.Cong01()
    return _CACHE["cong"]


def _mau() -> list[dict]:
    if "mau" not in _CACHE:
        with open(MAU, "rb") as fh:
            _CACHE["mau"] = pickle.load(fh)
    return _CACHE["mau"]


def _ctx(m: dict, fold: bool = True) -> dict:
    return {"pb": m["pb"], "pr": m["pr"], "head": m["head"], "lang": m["lang"], **({"fold": m["fold"]} if fold else {})}


def _bao_loi(fn, loai=ValueError) -> bool:
    try:
        fn()
    except loai:
        return True
    return False


def test_tai_tao_dung_oof_tu_diem_khung_goc():
    lech = [abs(_cong().score(_ctx(m))["cong01"] - m["p_oof"]) for m in _mau()]
    assert len(lech) >= 20 and max(lech) < 1e-5, max(lech)


def test_khop_logit_torch_gpu_doc_lap():
    """logit_torch do chinh mo hinh torch (GPU, float32) cham luc dong goi — khong qua score.py."""
    for m in _mau():
        x = SC.dac_trung(_ctx(m))[None]
        assert abs(_cong().logit_fold(x, m["fold"])[0] - m["logit_torch"]) < 1e-4, m["id"]


def test_mau_phu_ca_hai_ngon_ngu_va_hai_lop():
    assert {(m["lang"], m["that"]) for m in _mau()} == {("vi", True), ("vi", False), ("en", True), ("en", False)}


def test_trong_so_du_5_fold_x_3_hat_giong_dung_hinh():
    c = _cong()
    assert c.folds == [0, 1, 2, 3, 4] and c.seeds == [0, 1, 2]
    for mu, sd, W1, b1, W2, b2 in c.W.values():
        assert mu.shape == sd.shape == (SC.N_DAC_TRUNG,) and W1.shape == (64, SC.N_DAC_TRUNG) and b1.shape == (64,)
        assert W2.shape == (1, 64) and b2.shape == (1,) and (sd > 0).all()
    for lg in SC.NGON_NGU:
        assert set(c.nguong[lg]) == {"0", "1", "2", "3", "4", "tat_ca"} and all(0 < v < 1 for v in c.nguong[lg].values())


def test_qua_cong_dung_luat_nguong():
    for m in _mau():
        r = _cong().score(_ctx(m))
        assert r["qua_cong"] == (r["cong01"] < r["nguong"])
        assert r["nguong"] == _cong().nguong[m["lang"]][str(m["fold"])]


def test_khong_fold_trung_binh_5_mo_hinh_va_nguong_tat_ca():
    m, cong = _mau()[0], _cong()
    r = cong.score(_ctx(m, fold=False))
    x = SC.dac_trung(_ctx(m))[None]
    lg = np.mean([cong.logit_fold(x, f) for f in range(5)], 0)[0]
    assert abs(r["cong01"] - 1 / (1 + np.exp(-lg))) < 1e-9 and r["nguong"] == cong.nguong[m["lang"]]["tat_ca"]


def test_nhieu_kenh_am_thanh_lay_max_tung_dac_trung():
    a, b = _mau()[0], _mau()[1]
    x = SC.dac_trung({"kenh": [_ctx(a), _ctx(b)]})
    assert np.array_equal(x, np.maximum(SC.dac_trung(_ctx(a)), SC.dac_trung(_ctx(b))))


def test_P_tuong_duong_pb_pr():
    m = _mau()[0]
    P = np.concatenate([m["pb"][:, :2], m["pr"][:, 2:]], 1)
    assert np.array_equal(SC.dac_trung({"P": P, "head": m["head"]}), SC.dac_trung(_ctx(m)))


def test_dau_vao_sai_bao_loi():
    h = {"nen": 0.1, "giong": 0.1}
    for ctx in ({"P": np.zeros((10, 5)), "head": h, "lang": "vi"}, {"P": np.zeros((0, 6)), "head": h, "lang": "vi"},
                {"kenh": [], "lang": "vi"}, {"P": np.zeros((10, 6)), "head": h, "lang": "fr"},
                {"P": np.zeros((10, 6)), "head": h, "lang": "vi", "fold": 7},
                {"P": np.full((10, 6), np.nan), "head": h, "lang": "vi"}, {"P": np.zeros((10, 6)), "head": {"nen": np.nan, "giong": 0.1}, "lang": "vi"},
                {"P": np.zeros((10, 6)), "head": {"nen": 0.1}, "lang": "vi"}, {"P": np.zeros((10, 6)), "lang": "vi"},
                {"P": np.zeros((10, 6)), "head": h}, {"head": h, "lang": "vi"}):
        assert _bao_loi(lambda c=ctx: _cong().score(c)), ctx


def test_dac_trung_trung_hoc_cong():
    if not os.path.exists(HOC_CONG):
        print("  (bo qua: khong co ma hoc — goi tach khoi kho)")
        return
    spec = importlib.util.spec_from_file_location("hoc_cong_test", HOC_CONG)
    HC = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = HC                          # @dataclass tra sys.modules theo ten module
    spec.loader.exec_module(HC)
    rng = np.random.default_rng(1)
    for T in (1, 7, 500):
        P, hp = rng.random((T, 6), dtype=np.float32), rng.random(3, dtype=np.float32)
        assert np.array_equal(SC.dac_trung_kenh(P, hp), HC.dac_trung_kenh(P, hp))


def test_signs_co_so_va_phan_vi():
    for m in _mau()[:6]:
        s = SG.signs(_ctx(m))
        assert len(s) >= 2
        for d in s:
            assert isinstance(d["gia_tri"], float) and 0.0 <= d["phan_vi_tep_that"] <= 100.0


def test_ngon_ngu_chuan_hoa():
    m = _mau()[0]
    a = _cong().score(_ctx(m))
    b = _cong().score({**_ctx(m), "lang": m["lang"].upper() + "-vn"})
    assert a == b


def test_phan_vi_khoi_trung_lay_hang_giua():
    muc = list(range(101))
    moc = [0.0] * 90 + list(np.linspace(0.01, 0.5, 11))        # 90 % tep that co ti le khung = 0
    assert abs(SG.phan_vi(0.0, moc, muc) - 44.5) < 1e-9          # khong phai 89 (moc trung cuoi cung)


def test_phan_vi_ham_thuan():
    muc, moc = list(range(101)), list(np.linspace(0, 1, 101))
    assert abs(SG.phan_vi(0.5, moc, muc) - 50.0) < 1e-9 and SG.phan_vi(-1, moc, muc) == 0.0 and SG.phan_vi(2, moc, muc) == 100.0


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    hong = 0
    for ten, fn in tests:
        try:
            fn()
            print("DAT ", ten)
        except Exception as e:  # noqa: BLE001 — bao moi loi cua test
            hong += 1
            print("HONG", ten, type(e).__name__, e)
    print(f"{len(tests) - hong}/{len(tests)} dat")
    sys.exit(1 if hong else 0)
