# -*- coding: utf-8 -*-
"""k10_nguong Viec 2 — am kho DUNG MIEN vi cho verify (kieu E6b cua en), CHI CPU. Cong thuc vft4v (cham_bo_moi --p6-tron <ft>) cong:
  (1) hoc them tep that YouTube vi da bien tap p4_that_ngoai_yodas2 (CC BY 3.0, 135 cua so / 27 video, nguoi noi ngoai natvi), theo fold nguoi noi
      (fold k hoc tren yodas2 fold != k, cham yodas2 fold k -> OOF yodas2 van la ngoai mau); p6 cua tap nay CUNG la fu_<ft> (cham_bo_moi goc
      chi doi p6 cho --bo, khong cho --them-hoc -> ban nay va lech do);
  (2) trong so W_VI = 3 cho ung vien cua MOI tep that tieng Viet (natvi ke ca VSS + yodas2) o HGB kenh ghep (kenh xoa giu nhu cu).
Import ham cua experts/P4/cham_bo_moi.py (khong sua tep goc), khong ghi LEDGER / MOPHONG.
  python experts/P4/n1011/k10_nguong/am_vi.py --p6 ft4v --ban am        -> experts/P4/oof/k10_nguong_am.pkl (+ _p4_that_ngoai_yodas2)
  python experts/P4/n1011/k10_nguong/am_vi.py --p6 ft4vs1 --ban ams1
  python experts/P4/n1011/k10_nguong/am_vi.py --p6 k10ft4vy --them none --w 1 --ban ftv   (verify cong thuc vft4v tren FT moi, khong am them)
  python experts/P4/n1011/k10_nguong/am_vi.py --smoke
(11/11) --bo: cham them (OOF) p4_tepdai_dev_vi / p4_that_ngoai_datahive (tep that vi KHONG dung de hoc -> vu oan ngoai mau that su),
  p4_dieukien / p4_dieukien_kenh (T4.5). LUU Y: voi --them p4_that_ngoai_yodas2, YODAS2 vua la tap HOC (theo fold) vua la bo bao vu oan."""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402

THEM, W_VI = "p4_that_ngoai_yodas2", 3.0                     # khoa truoc 10/11 22:40


def hoc_fold_w(F: dict, items: dict, f: int, them: dict, fold_them: dict, wvi: set) -> tuple:
    """nhu CB.hoc_fold (khong aug) + sample_weight W_VI cho ung vien GHEP cua tep that vi (wvi)."""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    tr = [i for i in F if items[i]["fold"] != f] + [k for k in them if fold_them[k] != f]
    G = {**F, **them}
    def XYW(ch):
        X = np.vstack([G[i]["X"][G[i]["c"] == ch] for i in tr]); y = np.concatenate([G[i]["y"][G[i]["c"] == ch] for i in tr])
        w = np.concatenate([np.full(int((G[i]["c"] == ch).sum()), W_VI if i in wvi else 1.0) for i in tr])
        return X, y, w
    Xg, yg, wg = XYW(0)
    Xx, yx, _ = XYW(1)
    mg = [H(max_iter=300, learning_rate=0.06, random_state=s).fit(Xg, yg, sample_weight=wg) for s in CB.SEEDS]
    mx = H(max_iter=300, learning_rate=0.06, random_state=0, class_weight="balanced").fit(Xx, yx)
    return mg, mx


BO_CHAM = ("p4_that_ngoai_yodas2", "p4_tepdai_dev_vi", "p4_that_ngoai_datahive", "p4_dieukien", "p4_dieukien_kenh")
BO_THAT = ("p4_that_ngoai_yodas2", "p4_tepdai_dev_vi", "p4_that_ngoai_datahive")        # bo tep that vi de bao vu oan


def nap_p6(ft: str, bos=(THEM,)) -> None:
    CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{ft}.pkl"), "rb"))
    for b in bos:
        p = os.path.join(C.OOF_DIR, f"fu_{ft}_{b}.pkl")
        assert os.path.exists(p), f"thieu p6 {p}"
        CB.P6_OV[b] = pickle.load(open(p, "rb"))


def vu_oan_yodas(oofs: dict, bo: str = THEM) -> list:
    """ti le cua so yodas2 bi bao 03 (ghep / xoa) o nguong (b) natvi khong VSS @ 0,4 % (do_dieu_kien.nguong / cham_tep), moi OOF."""
    import json
    from experts.P4 import do_dieu_kien as DK
    items = C.items_nat()
    real = {i: ("vi", it["fold"]) for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and it["real"]
            and it["meta"].get("source") != "vss"}
    recs = {r["id"]: r for r in json.load(open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("level2")}
    L = []
    for name, (nat, ob) in oofs.items():
        th = DK.nguong(nat, real, 0.004)
        bao = [DK.cham_tep(ob[i], th[("vi", C.D.person_fold(recs[i]["meta"]))], recs[i]["meta"])[1] for i in ob if i in recs]
        L.append(f"| {bo} | {name} | {sum(bao)}/{len(bao)} = {100 * np.mean(bao):.1f} % |")
    return L


def smoke() -> None:
    nap_p6("ft4v")
    f1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{THEM}.pkl"), "rb"))
    ov = CB.P6_OV[THEM]
    ids = sorted(set(ov) & set(f1))[:3]
    assert ids and any(not np.allclose(np.asarray(f1[i], np.float32)[:, :2], np.asarray(ov[i], np.float32)[:len(f1[i]), :2]) for i in ids), "p6 them khong doi"
    import json
    recs = {r["id"]: r for r in json.load(open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("level2")}
    for i in ids:
        it = {"wav": os.path.normpath(os.path.join(C.D.V4, recs[i]["wav"])), "meta": recs[i]["meta"], "fold": C.D.person_fold(recs[i]["meta"]), "kind": "nguyen_ban"}
        o = CB.V.file_feats(i, it, CB.p6_thay(f1, THEM)[i].astype(np.float32), None)
        assert o["X"].shape[1] == CB.V.NF and o["y"].sum() == 0, (i, o["X"].shape)
        print(i, "fold", it["fold"], "ung vien", len(o["t"]), "X", o["X"].shape)
    print("\n".join(vu_oan_yodas({"vft4v": (pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb")),
                                              pickle.load(open(os.path.join(C.OOF_DIR, f"vft4v_{THEM}.pkl"), "rb")) if os.path.exists(os.path.join(C.OOF_DIR, f"vft4v_{THEM}.pkl")) else {})})))
    print("SMOKE DAT")


def main() -> None:
    global W_VI
    ap = argparse.ArgumentParser()
    ap.add_argument("--p6", default="ft4v")
    ap.add_argument("--ban", default="am")
    ap.add_argument("--them", default=THEM, help="bo hoc them (am); none = khong")
    ap.add_argument("--w", type=float, default=W_VI, help="trong so ung vien ghep tep that vi")
    ap.add_argument("--bo", nargs="*", default=list(BO_CHAM), help="bo cham them (OOF), can fu_<p6>_<bo>.pkl")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        return smoke()
    W_VI = a.w
    them_bo = "" if a.them == "none" else a.them
    t0 = time.time()
    nap_p6(a.p6, tuple(dict.fromkeys(([them_bo] if them_bo else []) + list(a.bo))))
    items = C.items_nat()
    ridges = CB.surprise_folds(items)
    Fc = CB.dac_trung_nat(ridges, 1)
    its_h, them = ({}, {}) if not them_bo else CB.dac_trung(them_bo, ridges, 1)[:2]
    fold_them = {i: it["fold"] for i, it in its_h.items()}
    bo = {b: CB.dac_trung(b, ridges, 1)[:2] for b in a.bo if b != them_bo}
    wvi = {i for i in Fc if items[i]["real"] and items[i]["set"] == "v6natvi"} | set(them)
    print(f"dac trung xong {time.time() - t0:.0f} s: nat {len(Fc)}, them {len(them)} (fold {np.bincount(list(fold_them.values()), minlength=5)}), tep that vi trong so {len(wvi)}", flush=True)
    oof_nat, oof_th, oof_b = {}, {}, {b: {} for b in bo}
    for f in range(5):
        mg, mx = hoc_fold_w(Fc, items, f, them, fold_them, wvi)
        for i in [i for i in Fc if items[i]["fold"] == f]:
            oof_nat[i] = CB.cham(Fc[i], mg, mx, 0.5)
        for i in [i for i in them if fold_them[i] == f]:
            oof_th[i] = CB.cham(them[i], mg, mx, 0.5)
        for b, (its, Fn) in bo.items():
            for i in [i for i, it in its.items() if it["fold"] == f]:
                oof_b[b][i] = CB.cham(Fn[i], mg, mx, 0.5)
        print(f"  fold {f} xong {time.time() - t0:.0f} s", flush=True)
    C.save_oof(f"k10_nguong_{a.ban}", oof_nat)
    if them_bo:
        C.save_oof(f"k10_nguong_{a.ban}_{them_bo}", oof_th)
    for b, o in oof_b.items():
        C.save_oof(f"k10_nguong_{a.ban}_{b}", o)
    L = [f"| bộ tệp thật vi | OOF | bị báo 03 @ ngưỡng (b) 0,4 % (clip, chưa lencal) | (bộ học them = {them_bo or 'không'}) |", "|---|---|---|---|"]
    for b in BO_THAT:
        for name in ("v" + a.p6, f"k10_nguong_{a.ban}"):
            p = os.path.join(C.OOF_DIR, f"{name}_{b}.pkl")
            if os.path.exists(p) and os.path.exists(os.path.join(C.OOF_DIR, f"{name}.pkl")):
                L += [x + (" HỌC (theo fold) + BÁO |" if b == them_bo else " không học |") for x in
                      vu_oan_yodas({name: (pickle.load(open(os.path.join(C.OOF_DIR, f"{name}.pkl"), "rb")), pickle.load(open(p, "rb")))}, b)]
    print("\n".join(L))
    print(f"HET {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
