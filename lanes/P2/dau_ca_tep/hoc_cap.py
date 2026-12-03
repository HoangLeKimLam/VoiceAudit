# -*- coding: utf-8 -*-
"""P2 — PHEP THU: hai dau ca tep (doi giong, khu on) co TACH tot hon tren ghi am ngoai doi khi duoc hoc CAP DOI CHUNG quy mo lon khong?

Cap = ban goc + ban da sua cua CUNG mot doan ghi am that (sinh_cap.py). Khac phep thu 27/11 / 29/11 (chi them tep that -> chi ha muc diem):
o day moi doan co ca mau am lan mau duong, nen «nguon nay la that» khong con la loi giai.
Cung cong thuc dau cua nhom (heads2.fit_final: chuan hoa -> PCA -> hoi quy logistic + HGB), 5 fold nguoi noi; nhom kenh cao fold k khong vao mo hinh fold k.
GIU RIENG: 1/3 so nhom kenh moi (crc32('giu_rieng:<nhom>') % 3 == 0, dat truoc) KHONG BAO GIO vao tap hoc cua mo hinh nao.

Bien the (dat truoc):  goc     chi tap tu nhien, vector tang 12 (ban sao dau san pham)
                       that    + ban goc cua doan cao lam mau am (cach 27/11)
                       cap     + ca cap: ban goc = am, ban sua dung loai = duong, ban sua loai kia = am
                       cap_3t  nhu cap, vector ca ba tang 8 / 12 / 16 (6 144 chieu), PCA 192
Thuoc do chinh: muc bat o CUNG muc vu oan 3 % tren tep that cua chinh quan the do (nguong dat tren diem tep that cua quan the — chi de so kha nang tach),
va AUC. Kem so o nguong theo luat he thong (fh = 0,005 tren tep that tu nhien fold khac).
Dau khu on: tep khu on WebRTC muc <= 2 cua ung dung (da doi nhan 01, quyet dinh 18) bi BO khoi tap hoc va khoi quan the dat nguong; bao rieng.
Bo cao la tap kiem thu cua nhom: day la THAM DO.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/dau_ca_tep/hoc_cap.py [--dung-lai]     ·     ... hoc_cap.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
import zlib

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import hoc_lai_giong as H  # noqa: E402

DAU = {"giong": "02_giong_toan_cuc", "nen": "02_nen_toan_cuc"}
TEN_DAU = {"giong": "đổi giọng cả tệp", "nen": "khử ồn cả tệp"}
BIEN_THE = (("goc", None, "L12"), ("that", "that", "L12"), ("cap", "cap", "L12"), ("goc_3t", None, "3T"), ("that_3t", "that", "3T"), ("cap_3t", "cap", "3T"))
SO_CAP = (("cap", "goc", "cặp, một tầng"), ("goc_3t", "goc", "ba tầng, không cặp"), ("cap_3t", "goc_3t", "cặp, ở ba tầng"), ("cap_3t", "goc", "cả hai"))
DAC_TRUNG = {"L12": (H.L12, 96), "3T": (slice(0, 6144), 192)}
MUC = (0.01, 0.03, 0.05)
MUC_FH = (0.005, 0.01, 0.03)
BT_SO = ("goc", "goc_3t", "cap_3t")                                             # bien the dua vao bang nguong gop
BO_MOI = ("p2x_caovi", "p2x_caovisua")
TAG_MOI = ("_p2_caovi2_gpu", "_p2_caovisua2_gpu")
N_BOOT = 2000
PKL = os.path.join(H.CACHE, "p2_hoc_cap.pkl")
FULL = os.path.join(H.CACHE, "p2_gop_tunhien_full.npz")


def giu_rieng(nhom: str, nguon: str) -> bool:
    """Nhom kenh MOI khong bao gio dem hoc (ham thuan, dat truoc khi co ket qua)."""
    return nguon == "vi_moi" and zlib.crc32(f"giu_rieng:{nhom}".encode("utf-8")) % 3 == 0


def nap_tu_nhien() -> dict:
    """Tap hoc cua dau (nhu hoc_lai_giong.nap_tu_nhien) nhung giu vector du 6 144 chieu, nhan cho ca hai dau, va co tep khu on ung dung."""
    from v6.boundary import detect as D
    from v6.boundary import fusion as F
    items = D.load_items(keep=("edits", "level2", "lang", "edits_khong_tinh"))
    with open(os.path.join(H.CACHE, "heads2_h2.pkl"), "rb") as fh:
        have = set(pickle.load(fh)["ids"])
    ids = sorted(i for i in items if items[i]["set"] in F.TRAIN_SETS and i in have and os.path.exists(os.path.join(H.POOL, i + ".npy")))
    if os.path.exists(FULL) and [str(i) for i in np.load(FULL)["ids"]] == ids:
        X = np.load(FULL)["X"]
    else:
        X = np.stack([np.load(os.path.join(H.POOL, i + ".npy")).astype(np.float32) for i in ids])
        np.savez(FULL + ".tmp.npz", ids=np.array(ids), X=X)
        os.replace(FULL + ".tmp.npz", FULL)
    it = [items[i] for i in ids]
    goc = np.array([x["set"] in F.NAT_SETS and x["cfg"] == "goc" for x in it])
    l2 = [x["meta"].get("level2") or [] for x in it]
    return {"ids": ids, "X": X, "fold": np.array([x["fold"] for x in it]), "goc": goc, "that": np.array([x["real"] for x in it]) & goc,
            "app_ns": np.array([bool(x["meta"].get("edits_khong_tinh")) for x in it]),
            "lang": np.array([str(x["meta"].get("lang") or ("en" if x["set"] == "v6naten" else "vi"))[:2] for x in it]),
            **{f"y_{d}": np.array([int(L in x) for x in l2]) for d, L in DAU.items()}}


def nap_cap() -> dict:
    z = np.load(os.path.join(H.CACHE, "p2_cap_ca_tep.npz"), allow_pickle=False)
    d = {k: np.array([str(x) for x in z[k]]) for k in ("doan", "nhom", "lang", "nguon", "loai", "ho")}
    d.update(X=z["X"], fold=z["fold"].astype(int), giu=np.array([giu_rieng(g, s) for g, s in zip(d["nhom"], d["nguon"])]))
    return d


def nap_cao_cu() -> dict:
    """Tep cua scrapevi / scrapeen co vector (cong cu cua NHOM): ban goc that + ban sua ca tep. app_ns = khu on ung dung da doi nhan 01."""
    from v6.boundary import detect as D
    out: dict[str, list] = {k: [] for k in ("ids", "X", "fold", "lang", "nhom", "kind", "y_giong", "y_nen", "app_ns")}
    for s in H.SETS:
        z = np.load(os.path.join(H.CACHE, f"p2_gop_{s}.npz"))
        vec = {str(i): v for i, v in zip(z["ids"], z["X"])}
        with open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        for e in man:
            if e["id"] not in vec:
                continue
            l2 = e["meta"].get("level2") or []
            app = bool(e["meta"].get("app_ns") or e["meta"].get("edits_khong_tinh"))
            for k, v in (("ids", e["id"]), ("X", vec[e["id"]]), ("fold", D.person_fold(e["meta"])), ("lang", s[-2:]), ("nhom", str(e["meta"].get("person"))),
                         ("kind", e["kind"]), ("y_giong", int(DAU["giong"] in l2 and not app)), ("y_nen", int(DAU["nen"] in l2 and not app)), ("app_ns", app)):
                out[k].append(v)
    return {k: (np.stack(v) if k == "X" else np.array(v)) for k, v in out.items()}


def tap_hoc(N: dict, C: dict, dau: str, them: str | None, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(mat na tu nhien, nhan tu nhien, mat na cap, nhan cap) cho mo hinh fold k. Ham thuan."""
    mn = N["fold"] != k
    if dau == "nen":
        mn = mn & ~N["app_ns"]
    duoc = (C["fold"] != k) & ~C["giu"]
    if them is None:
        mc = np.zeros(len(C["fold"]), bool)
    elif them == "that":
        mc = duoc & (C["loai"] == "goc")
    else:
        mc = duoc
    return mn, N[f"y_{dau}"], mc, (C["loai"] == dau).astype(int)


def nap_bo_moi() -> dict:
    """Bo do cua 37 nhom moi: ban goc (p2x_caovi) + ban sua 7 loai (p2x_caovisua), co vector. Dung cho mo phong nhan he thong."""
    from v6.boundary import detect as D
    out: dict[str, list] = {k: [] for k in ("ids", "X", "fold", "nhom", "kind")}
    for bo in BO_MOI:
        z = np.load(os.path.join(H.CACHE, f"p2_gop_{bo}.npz"))
        vec = {str(i): v for i, v in zip(z["ids"], z["X"])}
        with open(os.path.join(BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        for e in man:
            if e["id"] in vec:
                for k, v in (("ids", e["id"]), ("X", vec[e["id"]]), ("fold", D.person_fold(e["meta"])), ("nhom", str(e["meta"].get("person"))), ("kind", e["kind"])):
                    out[k].append(v)
    d = {k: (np.stack(v) if k == "X" else np.array(v)) for k, v in out.items()}
    d.update(lang=np.array(["vi"] * len(d["ids"])), giu=np.array([giu_rieng(g, "vi_moi") for g in d["nhom"]]))
    return d


def cham(N: dict, C: dict, S: dict, B: dict, dau: str, them: str | None, dt: str) -> dict:
    from v6.boundary import heads2 as H2
    cot, n_pca = DAC_TRUNG[dt]
    p = {"n": np.zeros(len(N["ids"])), "c": np.zeros(len(C["fold"])), "s": np.zeros(len(S["ids"])), "m": np.zeros(len(B["ids"]))}
    for k in range(5):
        mn, yn, mc, yc = tap_hoc(N, C, dau, them, k)
        if set(C["nhom"][mc]) & set(C["nhom"][C["fold"] == k]) or C["giu"][mc].any():
            raise ValueError(f"ro ri: tap hoc fold {k} chua nhom cua fold do hoac nhom giu rieng")
        m = H2.fit_final(np.concatenate([N["X"][mn][:, cot], C["X"][mc][:, cot]]), np.concatenate([yn[mn], yc[mc]]), n_pca)
        for ten, D_ in (("n", N), ("c", C), ("s", S), ("m", B)):
            te = D_["fold"] == k
            if te.any():
                p[ten][te] = H2.predict_final(m, D_["X"][te][:, cot])
    p["T"] = H.nguong(p["n"], that_tu_nhien(N, dau), N["lang"], N["fold"], H.FH)
    return p


def that_tu_nhien(N: dict, dau: str) -> np.ndarray:
    """Quan the tep that tu nhien dung dat nguong cho mot dau (dau khu on: bo tep khu on ung dung da doi nhan 01)."""
    return N["that"] & ~N["app_ns"] if dau == "nen" else N["that"]


def nguong_gop(p: dict, N: dict, C: dict, dau: str, fh: float) -> dict:
    """{(ngon ngu, fold k): phan vi 1 - fh cua diem tep that TU NHIEN + ban goc cua doan CAO, cung ngon ngu, fold KHAC k, khong thuoc nhom giu rieng}.
    Cung luat phan vi cua he thong, chi mo rong quan the tep that sang ghi am ngoai doi (de xuat 27/11, viec 3)."""
    tn, cao = that_tu_nhien(N, dau), (C["loai"] == "goc") & ~C["giu"]
    T = {}
    for lg in ("vi", "en"):
        for k in range(5):
            x = np.concatenate([p["n"][tn & (N["lang"] == lg) & (N["fold"] != k)], p["c"][cao & (C["lang"] == lg) & (C["fold"] != k)]])
            T[(lg, k)] = float(np.quantile(x, 1 - fh)) if len(x) else float("inf")
    return T


def bat_o_muc(am: np.ndarray, duong: np.ndarray, muc: float) -> float:
    """Ti le mau duong vuot nguong, voi nguong = phan vi (1 - muc) cua mau am. NaN neu thieu mau."""
    if len(am) < 20 or len(duong) < 10:
        return float("nan")
    return float((duong >= float(np.quantile(am, 1 - muc))).mean())


def ci_hieu(pa: np.ndarray, pb: np.ndarray, am: np.ndarray, duong: np.ndarray, nhom: np.ndarray, muc: float, seed: int = 0) -> tuple[float, float]:
    """Khoang 95 % cua (bat o muc cua b) - (bat o muc cua a), lay mau lai theo NHOM KENH (cung mau cho a va b)."""
    gs = sorted(set(nhom[am | duong]))
    idx = {g: np.flatnonzero(nhom == g) for g in gs}
    rng = random.Random(seed)
    ds = []
    for _ in range(N_BOOT):
        ii = np.concatenate([idx[gs[rng.randrange(len(gs))]] for _ in gs])
        a_, d_ = am[ii], duong[ii]
        x, y = bat_o_muc(pa[ii][a_], pa[ii][d_], muc), bat_o_muc(pb[ii][a_], pb[ii][d_], muc)
        if np.isfinite(x) and np.isfinite(y):
            ds.append(y - x)
    if len(ds) < N_BOOT // 2:
        return float("nan"), float("nan")
    ds.sort()
    return ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]


def quan_the(C: dict, S: dict, dau: str) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(ten, tap diem 'c' / 's', mat na am, mat na duong)."""
    sua, kind = C["loai"] == dau, f"{dau}_toan_cuc"
    goc_c, goc_s = C["loai"] == "goc", (S["kind"] == "nguyen_ban")
    out = [("vi mới, nhóm GIỮ RIÊNG (không mô hình nào học)", "c", goc_c & C["giu"], sua & C["giu"]),
           ("vi mới, nhóm còn lại (ngoài fold)", "c", goc_c & (C["nguon"] == "vi_moi") & ~C["giu"], sua & (C["nguon"] == "vi_moi") & ~C["giu"]),
           ("vi cũ, cặp P2 sinh (ngoài fold)", "c", goc_c & (C["nguon"] == "vi_cu"), sua & (C["nguon"] == "vi_cu")),
           ("en cũ, cặp P2 sinh (ngoài fold)", "c", goc_c & (C["nguon"] == "en_cu"), sua & (C["nguon"] == "en_cu"))]
    for lg in ("vi", "en"):
        out.append((f"{lg} cũ, bản sửa của NHÓM (`scrape{lg}`, ngoài fold)", "s", goc_s & (S["lang"] == lg), (S["kind"] == kind) & (S[f"y_{dau}"] == 1) & (S["lang"] == lg)))
    return out


def bang_tach(C: dict, S: dict, KQ: dict, dau: str) -> list[str]:
    L = [f"\n### {TEN_DAU[dau]}: khả năng tách (ngưỡng đặt trên tệp thật của chính quần thể)\n",
         "Mỗi ô: AUC · bắt ở vu oan 1 % / 3 % / 5 %.\n",
         "| Quần thể | Tệp thật / sửa · nhóm | " + " | ".join(b[0] for b in BIEN_THE) + " |", "|---|---|" + "---|" * len(BIEN_THE)]
    for ten, tap, am, duong in quan_the(C, S, dau):
        D_ = C if tap == "c" else S
        cot = []
        for b, _, _ in BIEN_THE:
            p = KQ[dau][b][tap]
            if am.sum() < 20 or duong.sum() < 10:
                cot.append("—")
                continue
            cot.append(f"{H.auc(p[duong], p[am]):.3f} · " + " / ".join(f"{bat_o_muc(p[am], p[duong], m) * 100:.0f}" for m in MUC) + " %")
        L.append(f"| {ten} | {int(am.sum())} / {int(duong.sum())} · {len(set(D_['nhom'][am | duong]))} | " + " | ".join(cot) + " |")
    L += [f"\n**{TEN_DAU[dau]}: tách từng yếu tố** — hiệu mức bắt ở vu oan 3 % (điểm phần trăm), khoảng 95 % lấy mẫu lại theo nhóm kênh. "
          "«cặp, ở ba tầng» = `cap_3t − goc_3t` là tác động của riêng dữ liệu cặp; «ba tầng, không cặp» = `goc_3t − goc` là tác động của riêng đặc trưng.\n",
          "| Quần thể | " + " | ".join(f"{t} (`{b} − {a}`)" for b, a, t in SO_CAP) + " |", "|---|" + "---|" * len(SO_CAP)]
    for ten, tap, am, duong in quan_the(C, S, dau):
        D_ = C if tap == "c" else S
        hieu = []
        for b, a, _ in SO_CAP:
            pa, pb = KQ[dau][a][tap], KQ[dau][b][tap]
            d = bat_o_muc(pb[am], pb[duong], 0.03) - bat_o_muc(pa[am], pa[duong], 0.03)
            lo, hi = ci_hieu(pa, pb, am, duong, D_["nhom"], 0.03)
            hieu.append(f"{d * 100:+.1f} ({lo * 100:+.1f} … {hi * 100:+.1f})" if np.isfinite(d) else "—")
        L.append(f"| {ten} | " + " | ".join(hieu) + " |")
    return L


def bang_he_thong(N: dict, C: dict, S: dict, KQ: dict, dau: str) -> list[str]:
    L = [f"\n### {TEN_DAU[dau]}: ở ngưỡng theo luật hệ thống (fh = 0,005 trên tệp thật tự nhiên)\n",
         "Mỗi ô: vu oan tệp thật → bắt bản sửa.\n",
         "| Quần thể | " + " | ".join(b[0] for b in BIEN_THE) + " |", "|---|" + "---|" * len(BIEN_THE)]
    for ten, tap, am, duong in quan_the(C, S, dau):
        D_ = C if tap == "c" else S
        cot = []
        for b, _, _ in BIEN_THE:
            v = H.vuot(KQ[dau][b][tap], D_["lang"], D_["fold"], KQ[dau][b]["T"])
            cot.append(f"{v[am].mean() * 100:.1f} % → {v[duong].mean() * 100:.1f} %" if am.any() and duong.any() else "—")
        L.append(f"| {ten} | " + " | ".join(cot) + " |")
    that = that_tu_nhien(N, dau)
    for lg in ("vi", "en"):
        a, d = that & (N["lang"] == lg), N["goc"] & (N[f"y_{dau}"] == 1) & (N["lang"] == lg)
        cot = []
        for b, _, _ in BIEN_THE:
            v = H.vuot(KQ[dau][b]["n"], N["lang"], N["fold"], KQ[dau][b]["T"])
            cot.append(f"{v[a].mean() * 100:.1f} % → {v[d].mean() * 100:.1f} %")
        L.append(f"| tập tự nhiên {lg} (OOF) | " + " | ".join(cot) + " |")
    if dau == "nen":
        for ten, D_, tap, m in (("khử ồn ứng dụng WebRTC ≤ 2, tự nhiên (nhãn 01; bị báo)", N, "n", N["app_ns"] & N["goc"]),
                                ("khử ồn ứng dụng, cào cũ (nhãn 01; bị báo)", S, "s", S["app_ns"])):
            cot = [f"{H.vuot(KQ[dau][b][tap], D_['lang'], D_['fold'], KQ[dau][b]['T'])[m].mean() * 100:.1f} % ({int(m.sum())} tệp)" if m.any() else "—" for b, _, _ in BIEN_THE]
            L.append(f"| {ten} | " + " | ".join(cot) + " |")
    return L


def bang_nguong_gop(N: dict, C: dict, S: dict, KQ: dict, dau: str) -> list[str]:
    """Con so DUNG DUOC: nguong theo luat he thong nhung quan the tep that gom ca ghi am ngoai doi (fold khac, khong giu rieng)."""
    L = [f"\n### {TEN_DAU[dau]}: ngưỡng đặt trên tệp thật tự nhiên + tệp thật cào (fold khác, không gồm nhóm giữ riêng)\n",
         "Mỗi ô: vu oan tệp thật → bắt bản sửa, ở ngân sách fh = " + " · ".join(str(f) for f in MUC_FH) + " (0,005 là ngân sách điểm F của hệ thống).\n",
         "| Quần thể | " + " | ".join(BT_SO) + " |", "|---|" + "---|" * len(BT_SO)]
    hang = quan_the(C, S, dau)
    that = that_tu_nhien(N, dau)
    for lg in ("vi", "en"):
        hang.append((f"tập tự nhiên {lg} (OOF)", "n", that & (N["lang"] == lg), N["goc"] & (N[f"y_{dau}"] == 1) & (N["lang"] == lg)))
    for ten, tap, am, duong in hang:
        D_ = {"c": C, "s": S, "n": N}[tap]
        cot = []
        for b in BT_SO:
            o_ = []
            for f in MUC_FH:
                v = H.vuot(KQ[dau][b][tap], D_["lang"], D_["fold"], nguong_gop(KQ[dau][b], N, C, dau, f))
                o_.append(f"{v[am].mean() * 100:.1f} → {v[duong].mean() * 100:.0f} %")
            cot.append(" · ".join(o_) if am.any() and duong.any() else "—")
        L.append(f"| {ten} | " + " | ".join(cot) + " |")
    return L


def doc_e2e(tags: tuple[str, ...]) -> dict[str, dict]:
    """{id: {exp, got, k1, kind, person, set, l2 (nhan cap 2 cua cac dong), diem (diem hai dau san pham), T0 (nguong diem san pham)}}."""
    out = {}
    for tag in tags:
        with open(os.path.join(BASE, ".tmp_v6", "results", f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
            rows = json.load(fh)["rows"]
        root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
        for r in rows:
            if r.get("k1") in H.C04:
                out[r["id"]] = {**{k: r.get(k) for k in ("id", "exp", "got", "k1", "kind", "person", "set")}, "l2": [], "diem": None, "T0": None}
                continue
            with open(os.path.join(root, r["id"], "ho_so.json"), encoding="utf-8") as fh:
                l2 = [t.get("nhan_cap2") for t in json.load(fh)["output_chinh"].get("thao_tac", [])]
            T0 = json.loads(np.load(os.path.join(root, r["id"], "scores.npz"), allow_pickle=True)["T0"].item())
            out[r["id"]] = {**{k: r.get(k) for k in ("id", "exp", "got", "k1", "kind", "person", "set")}, "l2": l2, "diem": r["head"], "T0": T0}
    return out


def nhan_mo_phong(l2: list[str], no: dict[str, bool]) -> str:
    """Nhan tep khi thay quyet dinh cua HAI dau ca tep (luat diem, khong vung xam): 03 neu con dong 03; 02 neu con dong nao; het dong -> 01. Ham thuan."""
    con = [x for x in l2 if x not in DAU.values()] + [DAU[d] for d in DAU if no.get(d)]
    if not con:
        return "01"
    return "03" if any(str(x).startswith("03") for x in con) else "02"


def bang_mo_phong(N: dict, C: dict, B: dict, KQ: dict, E: dict) -> list[str]:
    """Thay quyet dinh cua hai dau ca tep trong luot e2e cua 37 nhom moi, cac kenh khac giu nguyen; tinh chi tieu bang ham cua e2e_test."""
    from v6.product import e2e_test as ET
    idx = {i: n for n, i in enumerate(B["ids"])}
    ids = [i for i in E if i in idx and E[i]["diem"] is not None]

    def dong(ten: str, quyet: dict[str, dict[str, bool]] | None, chon: list[str]) -> str:
        rows = [{**E[i], "got": E[i]["got"] if quyet is None else nhan_mo_phong(E[i]["l2"], quyet[i])} for i in chon]
        m = ET.contract_metrics(rows, boot=False)
        o_ = lambda kn: f"{kn[0]}/{kn[1]} = {100 * kn[0] / kn[1]:.1f} %" if kn[1] else "—"   # noqa: E731
        loai = []
        for kind in ("giong_toan_cuc", "nen_toan_cuc"):
            rs = [r for r in rows if r["kind"] == kind]
            loai.append(o_((sum(r["got"] in ET.ED for r in rs), len(rs))))
        return f"| {ten} | {m['req1']:.3f} | {o_(m['req2'])} | {o_(m['req3'])} | **{o_(m['req4'])}** | {o_(m['req9'])} | {loai[0]} | {loai[1]} |"

    def tu_dau(bt: str, gop: bool, fh: float = H.FH) -> dict[str, dict[str, bool]]:
        q: dict[str, dict[str, bool]] = {i: {} for i in ids}
        for dau in DAU:
            p = KQ[dau][bt]
            T = nguong_gop(p, N, C, dau, fh) if gop else p["T"]
            v = H.vuot(p["m"], B["lang"], B["fold"], T)
            for i in ids:
                q[i][dau] = bool(v[idx[i]])
        return q

    def hieu_ci(qa: dict, qb: dict, chon: list[str], seed: int = 0) -> str:
        """Hieu (b - a) cua Req 2 va Req 4, diem phan tram, khoang 95 % lay mau lai theo NHOM KENH."""
        ga, gb = ([nhan_mo_phong(E[i]["l2"], q[i]) in ET.ED for i in chon] for q in (qa, qb))
        sua, nhom = np.array([E[i]["exp"] in ET.ED for i in chon]), np.array([str(E[i]["person"]) for i in chon])
        d = np.array(gb, float) - np.array(ga, float)
        gs = sorted(set(nhom))
        vt = {g: np.flatnonzero(nhom == g) for g in gs}
        rng, out = random.Random(seed), []
        for m in (sua, ~sua):
            diem = float(d[m].mean()) * 100
            bs = []
            for _ in range(N_BOOT):
                ii = np.concatenate([vt[gs[rng.randrange(len(gs))]] for _ in gs])
                if m[ii].any():
                    bs.append(float(d[ii][m[ii]].mean()) * 100)
            bs.sort()
            out.append(f"{diem:+.1f} ({bs[int(0.025 * len(bs))]:+.1f} … {bs[int(0.975 * len(bs)) - 1]:+.1f})")
        return f"Req 2 {out[0]} · Req 4 {out[1]}"

    san_pham = {i: {d: bool(E[i]["diem"][d] >= E[i]["T0"][d]) for d in DAU} for i in ids}
    L = ["\n## 5. Mô phỏng nhãn hệ thống trên 37 nhóm kênh mới (thay quyết định của HAI đầu cả tệp; các kênh đoạn giữ nguyên)\n",
         "Bộ đo: `p2x_caovi` (bản gốc) + `p2x_caovisua` (bản sửa 7 loại). Luật mô phỏng: đầu nổ khi điểm ≥ ngưỡng, **không có vùng xám** — nên dòng «sản phẩm thật» "
         "(có vùng xám: tệp 04 không tính là bắt, cũng không tính là vu oan) KHÔNG so thẳng được với các dòng mô phỏng. Mốc so đúng: «đầu sản phẩm, luật điểm», "
         "và giữa các biến thể ở CÙNG cách đặt ngưỡng. Bản sửa của bộ đo và mẫu dương trong tập học do cùng một bộ công cụ P2 sinh ra. "
         "Chỉ tiêu tính bằng `e2e_test.contract_metrics`.\n"]
    for ten_tap, chon in (("Cả 37 nhóm (mỗi tệp chấm bằng mô hình không học nhóm đó)", ids), ("Riêng 10 nhóm GIỮ RIÊNG (không mô hình nào học)", [i for i in ids if B["giu"][idx[i]]])):
        L += [f"\n**{ten_tap}: {len(chon)} tệp**\n",
              "| Cách quyết định của hai đầu cả tệp | Req 1 | Req 2 | Req 3 | Req 4 | Req 9 | Bắt đổi giọng cả tệp | Bắt khử ồn cả tệp |", "|---|---|---|---|---|---|---|---|",
              dong("sản phẩm thật (có hiệu chỉnh + vùng xám)", None, chon), dong("đầu sản phẩm, luật điểm (mốc)", san_pham, chon),
              dong("tắt cả hai đầu", {i: {} for i in ids}, chon)]
        L += [dong(f"`{b}`, ngưỡng tự nhiên", tu_dau(b, False), chon) for b in BT_SO]
        for f in MUC_FH:
            L += [dong(f"`{b}`, ngưỡng gộp, fh = {f}", tu_dau(b, True, f), chon) for b in BT_SO]
        L.append("\nHiệu ở cùng cách đặt ngưỡng (điểm phần trăm; khoảng 95 % theo nhóm kênh):\n")
        for f in MUC_FH:
            L.append(f"- ngưỡng gộp, fh = {f}: `cap_3t − goc`: {hieu_ci(tu_dau('goc', True, f), tu_dau('cap_3t', True, f), chon)} · "
                     f"`cap_3t − goc_3t`: {hieu_ci(tu_dau('goc_3t', True, f), tu_dau('cap_3t', True, f), chon)}")
    return L


def bang_ho(C: dict, KQ: dict, dau: str) -> list[str]:
    """Theo ho cong cu, tren moi doan tieng Viet cua bo cap (ngoai fold + giu rieng), nguong = vu oan 3 % tren ban goc tieng Viet."""
    vi = C["lang"] == "vi"
    am, L = vi & (C["loai"] == "goc"), [f"\n### {TEN_DAU[dau]}: mức bắt theo họ công cụ ở vu oan 3 % (mọi đoạn tiếng Việt của bộ cặp)\n"]
    ho = sorted(set(C["ho"][vi & (C["loai"] == dau)]))
    L += ["| Biến thể | " + " | ".join(f"{h} ({int((vi & (C['loai'] == dau) & (C['ho'] == h)).sum())})" for h in ho) + " |", "|---|" + "---|" * len(ho)]
    for b, _, _ in BIEN_THE:
        p = KQ[dau][b]["c"]
        t = float(np.quantile(p[am], 0.97))
        L.append(f"| {b} | " + " | ".join(f"{(p[vi & (C['loai'] == dau) & (C['ho'] == h)] > t).mean() * 100:.0f} %" for h in ho) + " |")
    return L


def selftest() -> None:
    assert giu_rieng("yt:A", "vi_cu") is False and isinstance(giu_rieng("yt:A", "vi_moi"), bool) and giu_rieng("yt:A", "vi_moi") == giu_rieng("yt:A", "vi_moi")
    n = sum(giu_rieng(f"yt:{i}", "vi_moi") for i in range(300))
    assert 70 < n < 130, n
    N = {"fold": np.array([0, 1, 1]), "app_ns": np.array([0, 1, 0], bool), "y_giong": np.array([0, 0, 1]), "y_nen": np.array([0, 0, 0])}
    C = {"fold": np.array([0, 1, 1, 1]), "giu": np.array([0, 0, 0, 1], bool), "loai": np.array(["goc", "goc", "giong", "giong"])}
    mn, _, mc, yc = tap_hoc(N, C, "giong", "cap", 0)
    assert list(mn) == [False, True, True] and list(mc) == [False, True, True, False] and list(yc) == [0, 0, 1, 1]
    assert list(tap_hoc(N, C, "nen", "that", 0)[0]) == [False, False, True] and list(tap_hoc(N, C, "nen", "that", 0)[2]) == [False, True, False, False]
    assert not tap_hoc(N, C, "giong", None, 0)[2].any()
    assert nhan_mo_phong(["02_giong_toan_cuc"], {}) == "01" and nhan_mo_phong(["02_giong_toan_cuc"], {"giong": True}) == "02"
    assert nhan_mo_phong(["03_ghep_giong_that", "02_nen_toan_cuc"], {}) == "03" and nhan_mo_phong(["02_nen_cuc_bo"], {}) == "02" and nhan_mo_phong([], {"nen": True}) == "02"
    Nn = {"that": np.array([1, 1, 1, 1], bool), "app_ns": np.array([0, 0, 0, 1], bool), "lang": np.array(["vi"] * 4), "fold": np.array([0, 1, 1, 1])}
    Cc = {"loai": np.array(["goc", "goc", "nen"]), "giu": np.array([0, 1, 0], bool), "lang": np.array(["vi"] * 3), "fold": np.array([1, 1, 1])}
    Tg = nguong_gop({"n": np.array([9.0, 1.0, 2.0, 8.0]), "c": np.array([3.0, 7.0, 6.0])}, Nn, Cc, "nen", 0.0)
    assert Tg[("vi", 0)] == 3.0 and Tg[("vi", 1)] == 9.0, Tg                # fold 0: tu nhien {1, 2} + cao {3}; bo app_ns (8), giu rieng (7), ban sua (6)
    am, duong = np.arange(100) / 100, np.array([0.5] * 5 + [2.0] * 15)
    assert abs(bat_o_muc(am, duong, 0.03) - 0.75) < 1e-9 and np.isnan(bat_o_muc(am[:5], duong, 0.03))
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--dung-lai", action="store_true")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "dau_ca_tep", "KET_QUA_CAP.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    H.uu_tien_thap()
    t0 = time.time()
    N, C, S, B = nap_tu_nhien(), nap_cap(), nap_cao_cu(), nap_bo_moi()
    if {g for g in set(B["nhom"][B["giu"]])} != set(C["nhom"][C["giu"]]):
        raise ValueError("nhom giu rieng cua bo do khong khop bo cap")
    nh = lambda m: len(set(C["nhom"][m]))   # noqa: E731
    print(f"tu nhien {len(N['ids'])} · cap {len(C['fold'])} vector ({int((C['loai'] == 'goc').sum())} doan goc, {nh(C['loai'] == 'goc')} nhom; giu rieng "
          f"{nh(C['giu'])} nhom / {int((C['giu'] & (C['loai'] == 'goc')).sum())} doan) · cao cu {len(S['ids'])} · nap {time.time() - t0:.0f} s", flush=True)
    if a.dung_lai:
        with open(PKL, "rb") as fh:
            KQ = pickle.load(fh)
    else:
        KQ = {d: {} for d in DAU}
        for dau in DAU:
            for b, them, dt in BIEN_THE:
                KQ[dau][b] = cham(N, C, S, B, dau, them, dt)
                print(f"  xong {dau} · {b} ({time.time() - t0:.0f} s)", flush=True)
        with open(PKL + ".tmp", "wb") as fh:
            pickle.dump(KQ, fh)
        os.replace(PKL + ".tmp", PKL)
    L = ["# Hai đầu cả tệp học cặp đối chứng ngoài đời — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/dau_ca_tep/hoc_cap.py`. Bộ cặp: {int((C['loai'] == 'goc').sum())} đoạn ghi âm thật / {nh(C['loai'] == 'goc')} nhóm kênh "
         f"(đổi giọng {int((C['loai'] == 'giong').sum())}, khử ồn {int((C['loai'] == 'nen').sum())} bản), công cụ P2 dựng lại (đã đối chứng với bản của nhóm). "
         f"Giữ riêng {nh(C['giu'])} nhóm kênh mới không vào tập học của mô hình nào. Biến thể đặt trước; vector GPU fp32.\n",
         "## 1. Khả năng tách"]
    for dau in DAU:
        L += bang_tach(C, S, KQ, dau)
    L.append("\n## 2. Ở ngưỡng hệ thống")
    for dau in DAU:
        L += bang_he_thong(N, C, S, KQ, dau)
    L.append("\n## 3. Theo họ công cụ")
    for dau in DAU:
        L += bang_ho(C, KQ, dau)
    L.append("\n## 4. Ngưỡng gộp (con số dùng được)")
    for dau in DAU:
        L += bang_nguong_gop(N, C, S, KQ, dau)
    L += bang_mo_phong(N, C, B, KQ, doc_e2e(TAG_MOI))
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
