# -*- coding: utf-8 -*-
"""P2 — PHEP THU: dau «doi giong ca tep» co bot vu oan tren ghi am that NGOAI DOI khi duoc hoc them tep that cao lam mau am khong?

Hoc lai MOT BAN SAO cua dau (cung cong thuc v6.boundary.heads2.fit_final: chuan hoa -> PCA 96 -> hoi quy logistic + HGB, vector gop tang 12),
5 fold nguoi noi (detect.person_fold). Tep cao chia fold theo NHOM KENH: mo hinh fold k chi hoc tep cao cua fold != k va duoc cham tren tep cao
fold k (nhom kenh chua thay). KHONG sua dau cua P3, khong ghi de mo hinh nao cua san pham.

Bien the:  goc = chi tap tu nhien (doi chung) · am_cung_x5 = them cac tep bo am cung v1 (lap 5 lan) · that = them MOI tep that cao · that_x5 = nhu tren, lap 5 lan
           · cap / cap_x5 = them MOI tep cao kem nhan (tep that + ban da sua dung tu chinh tep that do; doi giong ca tep = mau duong) -> mo hinh khong the chi hoc «tep cao = that».
Nguong: nhu fuse9 (phan vi 1 - fh cua diem OOF tep that TU NHIEN cung ngon ngu o cac fold khac) -> khong chon gi tren bo cao.
scrape* la tap kiem thu cua nhom: day la THAM DO de quyet dinh huong, khong phai so nop.

Can: .tmp_v6/cache/p2_gop_scrapevi.npz, p2_gop_scrapeen.npz (lanes/P2/dau_ca_tep/trich_gop.py) va ket qua e2e --tag-e2e (mo phong nhan he thong).
  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/dau_ca_tep/hoc_lai_giong.py        ·        ... hoc_lai_giong.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from math import comb

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
POOL = os.path.join(BASE, "data_labels", "realistic_v4", "xlsr_pooled")
L12 = slice(2048, 4096)
N_PCA = 96
FH = 0.005                                                           # ngan sach vu oan cua dau ca tep o diem F
L2_GIONG = "02_giong_toan_cuc"
SETS = ("scrapevi", "scrapeen")
BIEN_THE = (("goc", None, 0), ("am_cung_x5", "am_cung", 5), ("that", "that", 1), ("that_x5", "that", 5), ("cap", "tat_ca", 1), ("cap_x5", "tat_ca", 5))
MUC_VU_OAN = (0.03, 0.05, 0.10)                                      # bang 2b: so o cung muc vu oan tren tep that cao
C04 = ("04", "tu_choi")
FA = ("02", "03")


def uu_tien_thap() -> None:
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)


def nap_tu_nhien() -> dict:
    """Tap hoc cua dau (nhu heads2 final --per-fold: tep TRAIN_SETS co trong OOF heads2_h2.pkl) + co hieu cho nguong / do."""
    from v6.boundary import detect as D
    from v6.boundary import fusion as F
    items = D.load_items(keep=("edits", "level2", "lang"))
    have = set(pickle.load(open(os.path.join(CACHE, "heads2_h2.pkl"), "rb"))["ids"])
    ids = sorted(i for i in items if items[i]["set"] in F.TRAIN_SETS and i in have and os.path.exists(os.path.join(POOL, i + ".npy")))
    p = os.path.join(CACHE, "p2_gop_tunhien_L12.npz")
    if os.path.exists(p) and [str(i) for i in np.load(p)["ids"]] == ids:
        X = np.load(p)["X"]
    else:
        X = np.stack([np.load(os.path.join(POOL, i + ".npy")).astype(np.float32)[L12] for i in ids])
        np.savez(p + ".tmp.npz", ids=np.array(ids), X=X)
        os.replace(p + ".tmp.npz", p)
    it = [items[i] for i in ids]
    goc = np.array([x["set"] in F.NAT_SETS and x["cfg"] == "goc" for x in it])
    return {"ids": ids, "X": X, "y": np.array([int(L2_GIONG in (x["meta"].get("level2") or [])) for x in it]), "fold": np.array([x["fold"] for x in it]),
            "that": np.array([x["real"] for x in it]) & goc, "goc": goc,
            "lang": np.array([str(x["meta"].get("lang") or ("en" if x["set"] == "v6naten" else "vi"))[:2] for x in it])}


def nap_cao() -> dict:
    """Tep cao co vector gop: that = kieu nguyen_ban (tep that nguyen ban), y = co doi giong ca tep."""
    from v6.boundary import detect as D
    ids, X, kind, y, fold, lang, nhom = [], [], [], [], [], [], []
    for s in SETS:
        z = np.load(os.path.join(CACHE, f"p2_gop_{s}.npz"))
        vec = {str(i): v for i, v in zip(z["ids"], z["X"])}
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            if e["id"] not in vec:
                continue
            ids.append(e["id"])
            X.append(vec[e["id"]][L12])
            kind.append(e["kind"])
            y.append(int(L2_GIONG in (e["meta"].get("level2") or [])))
            fold.append(D.person_fold(e["meta"]))
            lang.append(s[-2:])
            nhom.append(str(e["meta"].get("person")))
    amc = {r["meta"]["am_cung"]["goc"] for r in json.load(open(os.path.join(BASE, "data_labels", "v6", "p2xamcung", "manifest.json"), encoding="utf-8"))}
    kind = np.array(kind)
    return {"ids": ids, "X": np.stack(X), "y": np.array(y), "fold": np.array(fold), "lang": np.array(lang), "nhom": np.array(nhom), "kind": kind,
            "that": kind == "nguyen_ban", "am_cung": np.array([i in amc for i in ids]) & (kind == "nguyen_ban"), "tat_ca": np.ones(len(ids), bool)}


def cham_oof(N: dict, S: dict, them: np.ndarray, lap: int) -> tuple[np.ndarray, np.ndarray]:
    """Diem ngoai mau cua tap tu nhien va tap cao. them: mat na tep cao duoc them vao tap hoc voi nhan cua chinh no (chi phan fold != k), lap: so lan lap lai."""
    from v6.boundary import heads2 as H2
    pn, ps = np.zeros(len(N["ids"])), np.zeros(len(S["ids"]))
    for k in range(5):
        trn, trs = N["fold"] != k, them & (S["fold"] != k)
        Xtr = np.concatenate([N["X"][trn]] + [S["X"][trs]] * lap)
        ytr = np.concatenate([N["y"][trn]] + [S["y"][trs]] * lap)
        m = H2.fit_final(Xtr, ytr, N_PCA)
        for D_, p in ((N, pn), (S, ps)):
            te = D_["fold"] == k
            if te.any():
                p[te] = H2.predict_final(m, D_["X"][te])
    return pn, ps


def nguong(pn: np.ndarray, that: np.ndarray, lang: np.ndarray, fold: np.ndarray, fh: float) -> dict:
    """{(ngon ngu, fold k): phan vi 1 - fh cua diem tep that tu nhien cung ngon ngu o cac fold KHAC k} — luat cua fuse9.Ctx9.th."""
    return {(lg, k): float(np.quantile(pn[that & (lang == lg) & (fold != k)], 1 - fh)) for lg in sorted(set(lang[that])) for k in range(5)}


def vuot(p: np.ndarray, lang: np.ndarray, fold: np.ndarray, T: dict) -> np.ndarray:
    return p >= np.array([T[(lg, int(k))] for lg, k in zip(lang, fold)])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))                         # hang trung binh: diem trung nhau tinh 1/2
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """(chi a vuot, chi b vuot, p hai phia chinh xac)."""
    x, y = int((a & ~b).sum()), int((~a & b).sum())
    n = x + y
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(0, min(x, y) + 1)) / 2 ** n)
    return x, y, p


def nhan_moi(l2_khac: list[str], giong_no: bool, nhan_cu: str, xam_khac: bool = False) -> str:
    """Nhan tep khi thay quyet dinh cua dau doi giong ca tep: 03 neu con dong 03, 02 neu con dong nao. Het dong: 04 neu tep dang o vung xam vi mot dau
    KHAC (xam_khac), con lai 01. Tep 04 vi vung xam cua chinh dau doi giong: dau moi no -> 02, khong no -> 01. Nhan la khac (vd 04 dieu kien) giu nguyen."""
    if nhan_cu not in ("01", "04") + FA:
        return nhan_cu
    l2 = l2_khac + ([L2_GIONG] if giong_no else [])
    if l2:
        return "03" if any(x.startswith("03") for x in l2) else "02"
    return "04" if nhan_cu == "04" and xam_khac else "01"


def nap_e2e(tag: str) -> dict:
    """{id: {exp, got, l2_khac (dong khong phai doi giong ca tep), giong_cu, giong_diem (diem dau san pham >= nguong diem), xam_khac}} cho tep duoc cham (K1 khong 04).
    xam_khac: tep co ly do 04 «vung xam» cua mot dau ca tep khac dau doi giong (san pham: xac suat hieu chinh 0,4-0,6 -> 04 neu khong con dong nao)."""
    rows = json.load(open(os.path.join(BASE, ".tmp_v6", "results", f"e2e_v9F{tag}.json"), encoding="utf-8"))["rows"]
    root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
    out = {}
    for r in rows:
        if r.get("k1") in C04:
            continue
        oc = json.load(open(os.path.join(root, r["id"], "ho_so.json"), encoding="utf-8"))["output_chinh"]
        l2 = [t.get("nhan_cap2") for t in oc.get("thao_tac", [])]
        xam = [x["noi_dung"] for x in oc.get("ly_do_04") or [] if x.get("duong") == "K3_vung_xam"]
        if r["got"] == "04" and not xam:
            raise ValueError(f"{r['id']}: nhan 04 khong phai do vung xam ({r.get('why04')}) - mo phong chua xu ly truong hop nay")
        T = json.loads(np.load(os.path.join(root, r["id"], "scores.npz"), allow_pickle=True)["T0"].item())
        out[r["id"]] = {"exp": r["exp"], "got": r["got"], "l2_khac": [x for x in l2 if x != L2_GIONG], "giong_cu": L2_GIONG in l2, "set": r["set"],
                        "giong_diem": bool(r["head"]["giong"] >= T["giong"]), "xam_khac": any("đổi giọng" not in x for x in xam)}
    return out


def ti_le(k: int, n: int) -> str:
    return f"{k}/{n} = {k / n * 100:.1f} %" if n else "—"


def bang_dau(N: dict, S: dict, KQ: dict) -> list[str]:
    L = ["## 1. Riêng đầu «đổi giọng cả tệp» (ngưỡng theo luật hệ thống, fh = 0,005, đặt trên tệp thật tự nhiên)\n",
         "| Biến thể | Ngôn ngữ | Vu oan tệp thật tự nhiên (OOF) | Bắt đổi giọng tự nhiên (OOF) | **Vu oan tệp thật cào (nhóm kênh chưa thấy)** | Số nhóm kênh bị vu oan | Bắt đổi giọng trên tệp cào |",
         "|---|---|---|---|---|---|---|"]
    for ten, _, _ in BIEN_THE:
        pn, ps, T = KQ[ten]["pn"], KQ[ten]["ps"], KQ[ten]["T"]
        vn, vs = vuot(pn, N["lang"], N["fold"], T), vuot(ps, S["lang"], S["fold"], T)
        for lg in ("vi", "en"):
            a, b = N["lang"] == lg, S["lang"] == lg
            rn, dn = a & N["that"], a & N["goc"] & (N["y"] == 1)
            rs, ds = b & S["that"], b & (S["y"] == 1)
            L.append(f"| {ten} | {lg} | {ti_le(int(vn[rn].sum()), int(rn.sum()))} | {ti_le(int(vn[dn].sum()), int(dn.sum()))} | **{ti_le(int(vs[rs].sum()), int(rs.sum()))}** | "
                     f"{len(set(S['nhom'][rs & vs]))}/{len(set(S['nhom'][rs]))} | {ti_le(int(vs[ds].sum()), int(ds.sum()))} |")
    return L


def bang_auc(N: dict, S: dict, KQ: dict) -> list[str]:
    L = ["\n## 2. Tách điểm không phụ thuộc ngưỡng (AUC) và đánh đổi ở cùng mức phát hiện\n",
         "«Vu oan cào ở cùng mức bắt»: đặt ngưỡng từng ngôn ngữ sao cho bắt được đúng tỉ lệ đổi giọng tự nhiên mà biến thể `goc` bắt ở ngưỡng hệ thống, rồi đếm vu oan trên tệp thật cào.\n",
         "| Biến thể | Ngôn ngữ | AUC đổi giọng tự nhiên / thật tự nhiên | AUC đổi giọng tự nhiên / **thật cào** | AUC đổi giọng cào / thật cào | Vu oan cào ở cùng mức bắt |", "|---|---|---|---|---|---|"]
    T0 = KQ["goc"]["T"]
    for ten, _, _ in BIEN_THE:
        pn, ps = KQ[ten]["pn"], KQ[ten]["ps"]
        for lg in ("vi", "en"):
            a, b = N["lang"] == lg, S["lang"] == lg
            rn, dn, rs, ds = a & N["that"], a & N["goc"] & (N["y"] == 1), b & S["that"], b & (S["y"] == 1)
            muc = float(vuot(KQ["goc"]["pn"], N["lang"], N["fold"], T0)[dn].mean())
            t = float(np.quantile(pn[dn], 1 - muc)) if 0 < muc < 1 else float("inf")
            L.append(f"| {ten} | {lg} | {auc(pn[dn], pn[rn]):.3f} | {auc(pn[dn], ps[rs]):.3f} | {auc(ps[ds], ps[rs]):.3f} | bắt {muc * 100:.0f} % → {ti_le(int((ps[rs] >= t).sum()), int(rs.sum()))} |")
    return L


def bang_cung_vu_oan(N: dict, S: dict, KQ: dict) -> list[str]:
    """Trong noi bo bo cao: dat nguong tung ngon ngu de vu oan tren tep that cao bang dung muc cho truoc, roi dem ti le bat. Tach «tach diem tot hon» khoi «ha diem ca mien»."""
    L = ["\n## 2b. So ở cùng mức vu oan trên tệp thật cào (ngưỡng đặt ngay trên điểm tệp cào — chỉ để chẩn đoán, không phải ngưỡng dùng được)\n",
         "Nếu thêm dữ liệu chỉ làm hạ điểm của cả miền «tệp cào» thì các ô dưới đây không đổi so với `goc`; nếu mô hình tách tốt hơn thì ô tăng.\n",
         "| Biến thể | Ngôn ngữ | " + " | ".join(f"Bắt đổi giọng cào / tự nhiên ở vu oan cào {m * 100:.0f} %" for m in MUC_VU_OAN) + " |", "|---|---|" + "---|" * len(MUC_VU_OAN)]
    for ten, _, _ in BIEN_THE:
        pn, ps = KQ[ten]["pn"], KQ[ten]["ps"]
        for lg in ("vi", "en"):
            a, b = N["lang"] == lg, S["lang"] == lg
            dn, rs, ds = a & N["goc"] & (N["y"] == 1), b & S["that"], b & (S["y"] == 1)
            o = []
            for m in MUC_VU_OAN:
                t = float(np.quantile(ps[rs], 1 - m))
                o.append(f"{(ps[ds] > t).mean() * 100:.1f} % / {(pn[dn] > t).mean() * 100:.1f} %")
            L.append(f"| {ten} | {lg} | " + " | ".join(o) + " |")
    return L


def bang_he_thong(S: dict, KQ: dict, E: dict) -> list[str]:
    """Thay quyet dinh cua dau doi giong ca tep trong ket qua e2e bang quyet dinh cua tung bien the, tinh lai nhan tep."""
    idx = {i: n for n, i in enumerate(S["ids"])}
    ids = [i for i in E if i in idx]
    n04 = sum(E[i]["got"] == "04" for i in ids)
    L = ["\n## 3. Mô phỏng nhãn hệ thống (thay quyết định của đầu đổi giọng cả tệp trong lượt e2e, các kênh khác giữ nguyên)\n",
         f"Trên {len(ids)} tệp cào được chấm ở lượt e2e (tệp thật ở đây gồm cả tệp khử ồn ứng dụng đã đổi nhãn 01; tiếng Anh chỉ có phần tệp lượt e2e lấy mẫu). "
         f"Mẫu số gồm cả {n04} tệp hệ thống trả 04 «vùng xám» — 04 không tính là vu oan, cũng không tính là bắt được.",
         "Luật mô phỏng: đầu nổ khi điểm ≥ ngưỡng điểm — đúng cách sản phẩm xử lý một đầu chưa có bộ hiệu chỉnh xác suất. Sản phẩm thật dùng xác suất đã hiệu chỉnh "
         "(≥ 0,6 mới báo; 0,4–0,6 trả 04), nên dòng so sánh công bằng với các biến thể là «đầu sản phẩm, luật điểm», không phải dòng đầu tiên.\n",
         "| Biến thể | Vu oan tệp thật vi | Vu oan tệp thật en | Vu oan chung | Bắt tệp đã sửa (Req 2) | Bắt tệp đổi giọng cả tệp |", "|---|---|---|---|---|---|"]

    def dong(ten: str, got: dict) -> str:
        o = []
        for bo in ("scrapevi", "scrapeen", None):
            r = [i for i in ids if E[i]["exp"] == "01" and (bo is None or E[i]["set"] == bo)]
            o.append(ti_le(sum(got[i] in FA for i in r), len(r)))
        s = [i for i in ids if E[i]["exp"] != "01"]
        g = [i for i in s if S["y"][idx[i]] == 1]
        return f"| {ten} | {o[0]} | {o[1]} | **{o[2]}** | {ti_le(sum(got[i] in FA for i in s), len(s))} | {ti_le(sum(got[i] in FA for i in g), len(g))} |"

    def mo_phong(no: dict) -> dict:
        return {i: nhan_moi(E[i]["l2_khac"], no[i], E[i]["got"], E[i]["xam_khac"]) for i in ids}

    L.append(dong("sản phẩm thật (lượt e2e, có hiệu chỉnh + vùng xám)", {i: E[i]["got"] for i in ids}))
    L.append(dong("đầu sản phẩm, luật điểm (mốc so sánh)", mo_phong({i: E[i]["giong_diem"] for i in ids})))
    L.append(dong("tắt hẳn đầu này", mo_phong({i: False for i in ids})))
    for ten, _, _ in BIEN_THE:
        v = vuot(KQ[ten]["ps"], S["lang"], S["fold"], KQ[ten]["T"])
        L.append(dong(ten, mo_phong({i: bool(v[idx[i]]) for i in ids})))
    return L


def bang_cap(S: dict, KQ: dict) -> list[str]:
    L = ["\n## 4. So cặp với `goc` trên tệp thật cào\n",
         "McNemar chính xác, hai phía, coi mỗi tệp là một cặp độc lập. Tệp cùng nhóm kênh không độc lập (vi chỉ 8 nhóm), nên p này lạc quan; "
         "hai cột cuối đếm theo nhóm kênh: số nhóm có số tệp vu oan giảm / tăng.\n",
         "| Biến thể | Ngôn ngữ | chỉ `goc` vu oan | chỉ biến thể vu oan | p (theo tệp) | Nhóm kênh giảm | Nhóm kênh tăng |", "|---|---|---|---|---|---|---|"]
    v0 = vuot(KQ["goc"]["ps"], S["lang"], S["fold"], KQ["goc"]["T"])
    for ten, _, _ in BIEN_THE[1:]:
        v = vuot(KQ[ten]["ps"], S["lang"], S["fold"], KQ[ten]["T"])
        for lg in ("vi", "en", None):
            m = S["that"] & ((S["lang"] == lg) if lg else True)
            x, y, p = mcnemar(v0[m], v[m])
            d = [int(v[m & (S["nhom"] == g)].sum()) - int(v0[m & (S["nhom"] == g)].sum()) for g in sorted(set(S["nhom"][m]))]
            L.append(f"| {ten} | {lg or 'chung'} | {x} | {y} | {p:.4f} | {sum(k < 0 for k in d)} | {sum(k > 0 for k in d)} |")
    return L


def selftest() -> None:
    lang, fold = np.array(["vi"] * 10), np.array([0, 1, 2, 3, 4] * 2)
    T = nguong(np.arange(10.0), np.ones(10, bool), lang, fold, 0.5)
    assert set(T) == {("vi", k) for k in range(5)} and abs(T[("vi", 0)] - np.median([1, 2, 3, 4, 6, 7, 8, 9])) < 1e-9
    assert list(vuot(np.array([0.0, 99.0]), np.array(["vi", "vi"]), np.array([0, 0]), T)) == [False, True]
    assert abs(auc(np.array([3.0, 4.0]), np.array([1.0, 2.0])) - 1.0) < 1e-12 and abs(auc(np.array([1.0, 4.0]), np.array([2.0, 3.0])) - 0.5) < 1e-12
    a, b = np.array([1, 1, 1, 1, 0, 0], bool), np.array([0, 0, 0, 0, 0, 1], bool)
    assert mcnemar(a, b)[:2] == (4, 1) and abs(mcnemar(a, b)[2] - 0.375) < 1e-12 and mcnemar(a, a) == (0, 0, 1.0)
    assert abs(auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])) - 0.5) < 1e-12
    assert nhan_moi([], False, "02") == "01" and nhan_moi([], True, "01") == "02" and nhan_moi(["03_x"], True, "02") == "03"
    assert nhan_moi([], True, "04") == "02" and nhan_moi([], False, "04") == "01" and nhan_moi([], False, "04", xam_khac=True) == "04" and nhan_moi([], True, "04", xam_khac=True) == "02"
    assert nhan_moi([], True, "tu_choi") == "tu_choi"
    assert ti_le(1, 4) == "1/4 = 25.0 %" and ti_le(0, 0) == "—"
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--tag-e2e", default="_p2_scrape_all_gpu")
    ap.add_argument("--out", default=os.path.join(BASE, "lanes", "P2", "dau_ca_tep", "KET_QUA_GIONG.md"))
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    uu_tien_thap()
    t0 = time.time()
    N, S = nap_tu_nhien(), nap_cao()
    print(f"tu nhien {len(N['ids'])} tep (doi giong ca tep {int(N['y'].sum())}) · cao {len(S['ids'])} tep (that {int(S['that'].sum())}, am cung {int(S['am_cung'].sum())}, "
          f"doi giong ca tep {int(S['y'].sum())}) · nap {time.time() - t0:.0f} s", flush=True)
    KQ = {}
    for ten, khoa, lap in BIEN_THE:
        pn, ps = cham_oof(N, S, S[khoa] if khoa else np.zeros(len(S["ids"]), bool), lap)
        KQ[ten] = {"pn": pn, "ps": ps, "T": nguong(pn, N["that"], N["lang"], N["fold"], FH)}
        print(f"  xong {ten} ({time.time() - t0:.0f} s)", flush=True)
    pickle.dump({"ids_n": N["ids"], "ids_s": S["ids"], "kq": KQ}, open(os.path.join(CACHE, "p2_giong_hoclai.pkl"), "wb"))
    L = ["# Học lại bản sao đầu «đổi giọng cả tệp» với tệp thật cào làm mẫu âm — THĂM DÒ\n",
         f"Sinh bởi `lanes/P2/dau_ca_tep/hoc_lai_giong.py`. Tập tự nhiên {len(N['ids'])} tệp (natvi + naten của gói P2) · tệp cào {len(S['ids'])} "
         f"(thật nguyên bản {int(S['that'].sum())}, trong đó thuộc bộ âm cứng v1 {int(S['am_cung'].sum())}). Vector gộp của tệp cào trích trên GPU fp32.",
         "Mô hình fold k không thấy người nói / nhóm kênh của fold k. Bộ cào là tập kiểm thử của nhóm: không chọn tham số nào ở đây để công bố.\n"]
    L += bang_dau(N, S, KQ) + bang_auc(N, S, KQ) + bang_cung_vu_oan(N, S, KQ) + bang_he_thong(S, KQ, nap_e2e(a.tag_e2e)) + bang_cap(S, KQ)
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
