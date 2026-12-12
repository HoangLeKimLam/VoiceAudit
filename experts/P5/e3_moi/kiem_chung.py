# -*- coding: utf-8 -*-
"""P5 · 07/12: TANG KIEM CHUNG DOAN cho kenh "may mot doan" (de xuat -> kiem chung).
Ly do (phan_tich/tach_song_sinh.py, 07/12): o muc che giau "ky" dau khung (ban tron 10 luot) chi xep dung 78 % cap (doan may, song sinh giong
that ghep cung kieu), trong khi hoi quy logistic tren dac trung GOP THEO DOAN (TB trong doan, trong - ngoai, do lech) dat 90 % -> thong tin CO
trong dac trung, dau khung chua dung het (no nhin tung khung + vet xu ly; tang nay nhin CA DOAN so voi phan con lai cua tep).
Cach lam:
  1. DE XUAT: vung lien tuc co diem lam muot (25 khung) >= PL (thap, mac dinh 0,1), dai >= 0,2 s - tu OOF cua dau khung (ban tron).
  2. KIEM CHUNG: moi vung -> vector [TB trong vung, TB trong - TB ngoai, lech chuan trong vung] cua 3 loi dac trung (L4, L12 PCA, whisper)
     + vai so cua dau khung (TB / dinh diem, do dai, nen tep) -> hoi quy logistic "vung nay la giong may?" hoc theo 5 fold NGUOI (nhu dau khung).
     Hoc tren: vung de xuat (nhan theo moc) + vung SUA THAT (moc cua doan may va cua moi cho sua cuc bo khong phai may: ghep giong that song
     sinh, nhieu / doi giong cuc bo...) cua cac muc DUOC HOC (cung luat voi dau khung: bo cong cu de danh, ho giu kin, VSS, lockbox).
     p5_sua02b KHONG hoc (bo thu de chon); p5_codec_doan bo qua.
  3. GHI LAI: diem khung trong vung nhan v^alpha (v = xac suat kiem chung, kieu OOF), ngoai vung = 0 -> oof_e6_<luot>K<alpha>.pkl de chuoi cham
     cu dung lai (lam_muot.py _<ten> dau=_<luot goc>: dau CA TEP giu diem goc).
  .venv/bin/python experts/P5/e3_moi/kiem_chung.py <ten luot, vd g11s4> [--pl 0.1] [--alpha 1,0.5] [--C 0.05] [--nat 1500]"""
from __future__ import annotations

import argparse
import importlib.util as iu
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__)); E6D = os.path.join(os.path.dirname(HERE), "e6_l4")
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

from v6.boundary import detect as D  # noqa: E402
from v6.data import lockbox as LB  # noqa: E402
from v6.data.kiem_bo import dung_de_hoc  # noqa: E402

V4 = os.path.join(BASE, "data_labels", "realistic_v4")
FRS = ("xlsr_l4full_p5", "xlsr_l12pca_p5", "wbase_l6_p5")
TTS = "03_chen_giong_may"
KHONG_HOC = {"p5_sua02b"}                 # bo thu cua P5 (chon tham so) - khong bao gio hoc
BO_QUA = {"p5_codec_doan"}                # khong de xuat / khong kiem chung (giu diem goc)
HOC_THEM = {"p5_ghep_that", "vcmulti"}    # bo chi duoc cham boi dau khung nhung tang kiem chung DUOC hoc (kieu OOF theo fold nguoi)
GIU_HO = {"kokoro"}


def mav(p, k=25):
    return np.convolve(p, np.ones(k) / k, mode="same") if len(p) >= k else p


def vung(mask, dai_min=10):
    e = np.diff(np.r_[0, mask.astype(np.int8), 0]); a = np.where(e == 1)[0]; b = np.where(e == -1)[0]
    return [(int(x), int(y)) for x, y in zip(a, b) if y - x >= dai_min]


def nhan_khung(meta: dict, T: int) -> np.ndarray:
    y = np.zeros(T, np.int8); t = (np.arange(T) + 0.5) * 0.02
    for e in meta.get("edits", []):
        if e.get("level2") != TTS:
            continue
        if e.get("kind") == "global" or e.get("start") is None:
            y[:] = 1
        else:
            y[(t >= e["start"]) & (t <= e["end"])] = 1
    return y


def gop_tep(a):
    """(id, [(i0, i1), ...]) -> (id, (n, 3 * D) float32): [TB trong, TB trong - TB ngoai, lech chuan trong] noi 3 loi dac trung."""
    i, rs = a
    try:
        zs = [np.load(os.path.join(V4, d, i + ".npy")).astype(np.float32) for d in FRS]
    except Exception:                                              # noqa: BLE001 - thieu dac trung -> bo tep
        return i, None
    T = min(len(z) for z in zs); z = np.concatenate([x[:T] for x in zs], 1); out = []
    tong = z.sum(0)
    for i0, i1 in rs:
        i0 = min(max(0, i0), T - 1); i1 = max(i0 + 1, min(T, i1)); tr = z[i0:i1]; m = tr.mean(0); n_ng = T - (i1 - i0)
        ng = (tong - tr.sum(0)) / n_ng if n_ng >= 10 else m
        out.append(np.concatenate([m, m - ng, tr.std(0)]))
    return i, np.asarray(out, np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--pl", type=float, default=0.1); ap.add_argument("--alpha", default="1,0.5")
    ap.add_argument("--C", type=float, default=0.05); ap.add_argument("--nat", type=int, default=1500); ap.add_argument("--luong", type=int, default=4)
    ap.add_argument("--bo-bo", default="", help="bo KHONG dung de hoc tang kiem chung (van duoc kiem chung), vd p5_voc_doan,p5_xu_ly")
    ap.add_argument("--ten", default="", help="hau to ten ra: oof_e6_<luot>K<ten><alpha>.pkl")
    ap.add_argument("--can", type=int, default=0, help="1 = can trong so theo NHOM bo (moi nhom dong gop nhu nhau trong lop cua no)")
    a = ap.parse_args(); t0 = time.time(); rng = np.random.RandomState(0)
    O = pickle.load(open(os.path.join(E6D, f"oof_e6_{a.run}.pkl"), "rb")); it = json.load(open(os.path.join(E6D, f"items_e6_{a.run}.json")))
    held = set(LB.heldout_engines())
    EJ = json.load(open(os.path.join(BASE, "v6", "tts_multi", "engines.json"), encoding="utf-8"))
    HO = {k.lower(): v.get("family") for k, v in EJ.items() if isinstance(v, dict) and not k.startswith("_")}
    meta = {i: v["meta"] for i, v in D.load_items(keep=("edits", "level2", "source", "lang")).items() if i in it}
    for s in sorted({v["set"] for v in it.values()} - {"v6natvi", "v6naten", "v4"}):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] in it:
                m = e["meta"]; meta[e["id"]] = m
                if s in HOC_THEM:                                # cung luat 'tr' cua e6_l4/train.py
                    eng = {str(n).lower() for n in LB.engines_of(m)}
                    it[e["id"]]["train"] = bool(dung_de_hoc(e) and str(m.get("source")) != "vss" and not LB.heldout_role(m) and not (eng & held)
                                                and not any(HO.get(n) in GIU_HO for n in eng) and not m.get("lockbox"))
    bo_bo = set(filter(None, a.bo_bo.split(",")))
    hoc = {i: bool(v["train"]) and v["set"] not in KHONG_HOC and v["set"] not in BO_QUA and v["set"] not in bo_bo for i, v in it.items()}
    # 1. vung de xuat + vung sua that
    R = []                                                        # (id, i0, i1, loai 'dx' | 'moc', nhan 1 / 0 / -1 (mo ho))
    nat_sua = [i for i, v in it.items() if v["set"] in ("v6natvi", "v6naten", "v4") and hoc[i] and i in meta
               and any(e.get("start") is not None and e.get("end") is not None for e in meta[i].get("edits", []))]
    nat_sua = set(rng.choice(sorted(nat_sua), min(a.nat, len(nat_sua)), replace=False).tolist()) if nat_sua else set()
    Q = {}
    for i, p in O.items():
        v = it.get(i)
        if v is None or i not in meta or v["set"] in BO_QUA:
            continue
        q = mav(np.asarray(p, np.float32)[:, 0]); T = len(q); y = nhan_khung(meta[i], T); Q[i] = q
        for i0, i1 in vung(q >= a.pl):
            f = float(y[i0:i1].mean()); R.append((i, i0, i1, "dx", 1 if f >= 0.5 else 0 if f <= 0.1 else -1))
        if hoc[i] and (v["set"] not in ("v6natvi", "v6naten", "v4") or i in nat_sua):
            for e in meta[i].get("edits", []):
                if e.get("start") is None or e.get("end") is None or e.get("kind") == "global":
                    continue
                i0 = int(round(float(e["start"]) * 50)); i1 = int(round(float(e["end"]) * 50))
                if i1 - i0 >= 10 and i0 < T:
                    R.append((i, i0, min(T, i1), "moc", 1 if e.get("level2") == TTS else 0))
    theo_tep = defaultdict(list)
    for k, r in enumerate(R):
        theo_tep[r[0]].append(k)
    print(f"# {a.run} · PL {a.pl}: {sum(r[3] == 'dx' for r in R)} vung de xuat + {sum(r[3] == 'moc' for r in R)} vung sua that tren {len(theo_tep)} tep"
          f" · {time.time() - t0:.0f}s", flush=True)
    # 2. dac trung gop
    X = [None] * len(R); viec = [(i, [(R[k][1], R[k][2]) for k in ks]) for i, ks in theo_tep.items()]; thieu = 0
    with Pool(a.luong) as po:
        for n, (i, F) in enumerate(po.imap_unordered(gop_tep, viec, chunksize=16)):
            if F is None:
                thieu += 1
                continue
            for k, f in zip(theo_tep[i], F):
                X[k] = f
            if (n + 1) % 2000 == 0:
                print(f"  gop {n + 1}/{len(viec)} tep {time.time() - t0:.0f}s", flush=True)
    co = np.array([x is not None for x in X]); print(f"  gop xong {time.time() - t0:.0f}s · thieu dac trung {thieu} tep", flush=True)

    def so_dau_khung(r):
        q = Q[r[0]]; s = q[r[1]:r[2]]; b = float(np.quantile(q, 0.25))
        lg = lambda x: float(np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4))))   # noqa: E731
        return [lg(s.mean()), lg(s.max()), np.log((r[2] - r[1]) * 0.02), lg(b), (r[2] - r[1]) / len(q)]
    idx = np.where(co)[0]; XX = np.asarray([np.concatenate([X[k], so_dau_khung(R[k])]) for k in idx], np.float32); del X
    fold = np.array([it[R[k][0]]["fold"] for k in idx]); lab = np.array([R[k][4] for k in idx]); dx = np.array([R[k][3] == "dx" for k in idx])
    duoc = np.array([hoc[R[k][0]] for k in idx]) & (lab >= 0)
    print(f"  mau hoc: {int(duoc.sum())} (may {int((lab[duoc] == 1).sum())} · khong may {int((lab[duoc] == 0).sum())}) · theo bo:",
          dict(Counter(it[R[k][0]]["set"] for k in idx[duoc])), flush=True)
    # 3. hoi quy theo fold nguoi
    from sklearn.linear_model import LogisticRegression
    v = np.full(len(idx), np.nan, np.float32)
    NHOM = {"p5_voc_doan": "voc", "p5_xu_ly": "xu_ly", "v6natvi": "nat", "v6naten": "nat", "v4": "nat", "p5_ghep_that": "song_sinh", "p5_ghep_that_doi": "song_sinh",
            "p5_sua02": "sua02", "vcmulti": "vc", "p5_vivos_that": "that", "p5_libri_that": "that"}
    nhom = np.array([NHOM.get(it[R[k][0]]["set"], "tts") + str(int(max(0, R[k][4]))) for k in idx]); sw = np.ones(len(idx), np.float32)
    if a.can:
        for g in set(nhom[duoc].tolist()):
            m = duoc & (nhom == g); sw[m] = 1000.0 / m.sum()
        print("  can theo nhom:", dict(Counter(nhom[duoc].tolist())), flush=True)
    for f in sorted(set(fold.tolist())):
        tr = duoc & (fold != f); te = fold == f
        mu = XX[tr].mean(0); sd = XX[tr].std(0) + 1e-6
        lr = LogisticRegression(C=a.C, max_iter=300, class_weight="balanced").fit((XX[tr] - mu) / sd, lab[tr], sample_weight=sw[tr])
        v[te] = lr.predict_proba((XX[te] - mu) / sd)[:, 1]
        print(f"  fold {f}: hoc {int(tr.sum())} · cham {int(te.sum())} · {time.time() - t0:.0f}s", flush=True)
    # 4. chan doan tren vung de xuat (kieu OOF)
    from sklearn.metrics import roc_auc_score
    k_dx = dx & (lab >= 0); qm = XX[:, -5]
    print(f"\nAUC tren vung DE XUAT (may vs khong may, moi bo, n {int(k_dx.sum())}): dau khung (TB diem) {roc_auc_score(lab[k_dx], qm[k_dx]):.3f} · kiem chung {roc_auc_score(lab[k_dx], v[k_dx]):.3f}"
          f" · tich {roc_auc_score(lab[k_dx], v[k_dx] * (1 / (1 + np.exp(-qm[k_dx])))):.3f}")
    nh = defaultdict(list)
    for j, k in enumerate(idx):
        if dx[j] and lab[j] == 0:
            s = it[R[k][0]]["set"]; nh[s].append(v[j])
    print("v trung binh tren vung de xuat KHONG may, theo bo:", {s: (round(float(np.mean(x)), 3), len(x)) for s, x in sorted(nh.items())})
    pv = [v[j] for j in range(len(idx)) if dx[j] and lab[j] == 1]
    print(f"v trung binh tren vung de xuat MAY: {np.mean(pv):.3f} (n {len(pv)})")
    # 5. ghi
    KC = defaultdict(list)
    for j, k in enumerate(idx):
        if dx[j]:
            KC[R[k][0]].append((R[k][1], R[k][2], float(v[j])))
    pickle.dump(dict(KC), open(os.path.join(E6D, f"kc_{a.run}{a.ten}.pkl"), "wb"))
    for al in [float(x) for x in a.alpha.split(",")]:
        out = {}
        for i, p in O.items():
            p = np.asarray(p, np.float32)
            if i in it and it[i]["set"] in BO_QUA or i not in Q:
                out[i] = p.astype(np.float16)
                continue
            m = np.zeros(len(p), np.float32)
            for i0, i1, vv in KC.get(i, []):
                m[i0:i1] = vv ** al
            out[i] = (p * m[:, None]).astype(np.float16)
        ten = f"{a.run}K{a.ten}{al:g}".replace(".", "")
        pickle.dump(out, open(os.path.join(E6D, f"oof_e6_{ten}.pkl"), "wb")); json.dump(it, open(os.path.join(E6D, f"items_e6_{ten}.json"), "w"))
        print(f"-> oof_e6_{ten}.pkl", flush=True)
    print(f"XONG {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
