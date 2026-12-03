# -*- coding: utf-8 -*-
"""P2 — dong goi cong 01 ban 1 (bien the C: diem kenh, hoc tap tu nhien + ghi am ngoai doi, MLP, 3 hat giong) vao experts/P2/cong01_v1/.

Hoc tren GPU (hoc_cong.hoc_mo_hinh), xuat trong so sang numpy; OOF trong goi tinh bang CHINH score.py (numpy) -> goi va OOF khop nhau.
OOF torch (GPU) cua cung cac mo hinh duoc giu lai de doi chieu doc lap (lech phai < LECH_TOI_DA; tests/mau.pkl mang logit torch).
  weights/cong01_c.npz   5 mo hinh fold (fold k hoc fold != k cua ca hai quan the) x 3 hat giong
  weights/nguong.json    luat P0 cau 8: phan vi 90 % diem tep that tu nhien cung ngon ngu, fold khac; "tat_ca" = moi fold (tep chua dinh tuyen)
  weights/kho_that.json  phan vi diem cong + dac trung kenh tren tep that tu nhien (cho signs.py)
  oof_cong01.pkl         H3 {"ids", "P": (N, 1)} du id goc natvi / naten (ke ca K1 04: chi du doan, khong hoc)
  card.json
Ra them: .tmp_v6/cache/p2_cong01_v1_ngoai.pkl (OOF ngoai doi), .tmp_v6/cache/p2_cong01_v1_torch.pkl (logit OOF torch),
         lanes/P2/cong01/DONG_GOI_CONG01.md
Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/dong_goi.py
      ... dong_goi.py mau      (tests/mau.pkl, sau khi da dong goi)"""
from __future__ import annotations

import importlib.util
import json
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hoc_cong as HC  # noqa: E402
import numpy as np  # noqa: E402

GOI = os.path.join(HC.BASE, "experts", "P2", "cong01_v1")
W_DIR = os.path.join(GOI, "weights")
BIEN_THE = "C_kenh_tnngoai_mlp"
OUT_NGOAI = os.path.join(HC.CACHE, "p2_cong01_v1_ngoai.pkl")
OUT_TORCH = os.path.join(HC.CACHE, "p2_cong01_v1_torch.pkl")
OUT_MD = os.path.join(HERE, "DONG_GOI_CONG01.md")
COT_SIGNS = {"max": range(0, 6), "ti_le_khung": range(18, 24)}
TEN_KENH = ("ghep", "xoa", "den", "voi", "spl", "ttsr")
LECH_TOI_DA = 1e-4                  # logit, torch float32 GPU vs numpy float64


def nap_score():
    spec = importlib.util.spec_from_file_location("cong01_v1_score", os.path.join(GOI, "score.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def xuat_tham_so(m, mu: np.ndarray, sd: np.ndarray, f: int, s: int) -> dict:
    lin1, lin2 = m.dau[0], m.dau[3]
    g = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
    return {f"f{f}_s{s}_mu": mu.astype(np.float32), f"f{f}_s{s}_sd": sd.astype(np.float32),
            f"f{f}_s{s}_W1": g(lin1.weight), f"f{f}_s{s}_b1": g(lin1.bias), f"f{f}_s{s}_W2": g(lin2.weight), f"f{f}_s{s}_b2": g(lin2.bias)}


def hoc_goi(tn: HC.Bo, ng: HC.Bo, X_du: np.ndarray, fold_du: np.ndarray) -> tuple[dict, np.ndarray]:
    """5 fold x SEEDS tren GPU -> (tham so numpy, logit OOF torch cho X_du: fold k du doan bang mo hinh fold k, TB hat giong)."""
    import torch
    W, lt = {}, np.zeros(len(X_du))
    for k in range(5):
        Xtr = np.concatenate([tn.Xk[tn.fold != k], ng.Xk[ng.fold != k]])
        ytr = np.concatenate([tn.y[tn.fold != k], ng.y[ng.fold != k]])
        nhom = np.concatenate([[f"tn|{l}" for l in tn.lang[tn.fold != k]], [f"ngoai|{l}" for l in ng.lang[ng.fold != k]]])
        wtr = HC.trong_so(ytr, nhom)
        o = []
        for s in HC.SEEDS:
            m, mu, sd = HC.hoc_mo_hinh(Xtr, ytr, wtr, Xtr.shape[1], "mlp", s)
            if m.gop is not None:
                raise SystemExit("bien the C khong co nhanh vector gop")
            W.update(xuat_tham_so(m, mu, sd, k, s))
            with torch.no_grad():
                te = torch.tensor((X_du[fold_du == k] - mu) / sd, device=next(m.parameters()).device)
                o.append(m(te).reshape(-1).cpu().numpy())
        lt[fold_du == k] = np.mean(o, 0)
        print("fold", k, "xong", flush=True)
    return W, lt


def du_doan_oof(cong, X: np.ndarray, fold: np.ndarray) -> np.ndarray:
    p = np.zeros(len(X))
    for k in range(5):
        if (fold == k).any():
            p[fold == k] = cong.xac_suat(X[fold == k], k)
    return p


def nguong(p: np.ndarray, that: np.ndarray, lang: np.ndarray, fold: np.ndarray) -> dict:
    """{lang: {"0".."4": phan vi Q_CONG tep that fold khac, "tat_ca": moi fold}}. Ham thuan; o rong -> loi."""
    out = {}
    for lg in ("vi", "en"):
        o = {}
        for f in list(range(5)) + ["tat_ca"]:
            k = that & (lang == lg) & ((fold != f) if f != "tat_ca" else True)
            if k.sum() < 20:
                raise SystemExit(f"qua it tep that de dat nguong {lg} fold {f}: {int(k.sum())}")
            o[str(f)] = float(np.quantile(p[k], HC.Q_CONG))
        out[lg] = o
    return out


def kho_that(p: np.ndarray, X: np.ndarray, that: np.ndarray, lang: np.ndarray) -> dict:
    lv = np.arange(101)
    out = {"muc": lv.tolist(), "nguon": "tep that tu nhien natvi / naten goc, khong K1 04, diem OOF"}
    for lg in ("vi", "en"):
        k = that & (lang == lg)
        d = {"cong01": np.percentile(p[k], lv).tolist(), "n": int(k.sum())}
        for ten, cols in COT_SIGNS.items():
            for c, kn in zip(cols, TEN_KENH):
                d[f"{ten}_{kn}"] = np.percentile(X[k, c], lv).tolist()
        out[lg] = d
    return out


def do_rtf(cong) -> dict:
    """Thoi gian cham cong cho tep 300 s (T = 15 000 khung) — chi phan cong (diem kenh da co san tu san pham)."""
    rng = np.random.default_rng(0)
    ctx = {"P": rng.random((15000, 6), dtype=np.float32), "head": {"nen": 0.1, "giong": 0.2, "ttsf": 0.1}, "lang": "vi"}
    cong.score(ctx)
    t0 = time.perf_counter()
    for _ in range(20):
        cong.score(ctx)
    dt = (time.perf_counter() - t0) / 20
    return {"giay_moi_tep_300s": round(dt, 4), "rtf_300s": float(f"{dt / 300:.2e}")}


def ti_le_bao(p: np.ndarray, lang: np.ndarray, th_lg) -> dict:
    """{lang: ti le p >= nguong} — th_lg(lang, n) -> mang nguong. Ham thuan."""
    return {lg: round(float(np.mean(p[lang == lg] >= th_lg(lg, (lang == lg).sum()))), 4) for lg in ("vi", "en")}


def chay() -> None:
    import mo_phong as MP
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from scipy.stats import spearmanr
    sys.stdout.reconfigure(encoding="utf-8")
    SC = nap_score()
    ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
    tn = HC.nap_tu_nhien(ctx)
    teps, _ = MP.nap_cao()
    ng, bo_qua = HC.nap_ngoai(teps)
    if bo_qua["khong_vector"]:
        raise SystemExit("co tep ngoai doi khong vector — cung tap voi hoc_cong")
    # tap tu nhien day du (ke ca K1 04) theo dung thu tu ctx.ids, dac trung qua giao dien cua score.py
    ids = list(ctx.ids)
    X = np.stack([SC.dac_trung({"pb": ctx.PB[i], "pr": ctx.PR[i], "head": dict(zip(("nen", "giong", "ttsf"), map(float, ctx.HP[i])))}) for i in ids])
    fold = np.array([ctx.fold[i] for i in ids])
    lang = np.array([ctx.lang[i] for i in ids])
    k104 = np.array([bool(ctx.k1_04[i]) for i in ids])
    real = np.array([bool(ctx.items[i]["real"]) for i in ids])
    that, sua = real & ~k104, ~real & ~k104
    pos = {i: n for n, i in enumerate(ids)}
    lech_dt = float(np.abs(X[[pos[i] for i in tn.ids]] - tn.Xk).max())
    tmap = {t.id: t for t in teps}
    Xn = np.stack([SC.dac_trung({"kenh": [{"pb": c["pb"], "pr": c["pr"], "head": c["head"]} for c in tmap[i].kenh]}) for i in ng.ids])
    lech_ng = float(np.abs(Xn - ng.Xk).max())

    os.makedirs(W_DIR, exist_ok=True)
    W, lt = hoc_goi(tn, ng, X, fold)
    np.savez(os.path.join(W_DIR, "cong01_c.npz"), **W)
    cong = SC.Cong01(os.path.join(W_DIR, "cong01_c.npz"), nguong=None)     # nguong.json chua co: chi nap trong so
    if cong.folds != list(range(5)) or cong.seeds != list(HC.SEEDS):
        raise SystemExit(f"trong so xuat sai: fold {cong.folds}, hat giong {cong.seeds}")
    p = du_doan_oof(cong, X, fold)
    ln = np.zeros(len(X))                                                  # logit numpy float64 (khong qua p: logit float32 mat chinh xac khi p ~ 1)
    for k in range(5):
        ln[fold == k] = cong.logit_fold(X[fold == k], k)
    lech = float(np.abs(ln - lt).max())
    if lech > LECH_TOI_DA:
        raise SystemExit(f"numpy lech torch {lech:.2e} > {LECH_TOI_DA}")
    with open(OUT_TORCH, "wb") as fh:
        pickle.dump({"ids": ids, "logit_torch": lt}, fh)
    pn = du_doan_oof(cong, Xn, ng.fold)
    th = nguong(p, that, lang, fold)
    with open(os.path.join(W_DIR, "nguong.json"), "w", encoding="utf-8") as fh:
        json.dump(th, fh, indent=1)
    with open(os.path.join(W_DIR, "kho_that.json"), "w", encoding="utf-8") as fh:
        json.dump(kho_that(p, X, that, lang), fh)
    with open(os.path.join(GOI, "oof_cong01.pkl"), "wb") as fh:
        pickle.dump({"ids": ids, "P": p.astype(np.float32)[:, None]}, fh)
    with open(OUT_NGOAI, "wb") as fh:
        pickle.dump({"ids": ng.ids, "p": pn, "y": ng.y, "lang": ng.lang, "fold": ng.fold}, fh)

    so = do_so(ctx, ids, p, X, fold, lang, that, sua, k104, ng, pn, Xn, th, cong)
    import quet as Q                                                          # so voi OOF lan hoc_cong dau (cung thang logit)
    s_cu, sn_cu = Q.nap_oof()["S"][BIEN_THE]
    tuong_quan = tuple(float(spearmanr(HC.logit(a), b)[0]) for a, b in ((p[[pos[i] for i in tn.ids]], s_cu), (pn, sn_cu)))
    SC_cong = SC.Cong01(os.path.join(W_DIR, "cong01_c.npz"), os.path.join(W_DIR, "nguong.json"))
    rtf = do_rtf(SC_cong)
    card = lap_card(tn, ng, bo_qua, th, so, rtf, len(ids), int(k104.sum()))
    with open(os.path.join(GOI, "card.json"), "w", encoding="utf-8") as fh:
        json.dump(card, fh, ensure_ascii=False, indent=1)
    kiem = {"lech_torch_numpy": lech, "lech_dac_trung_tu_nhien": lech_dt, "lech_dac_trung_ngoai_doi": lech_ng, "tuong_quan_voi_oof_hoc_cong": tuong_quan}
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lap_bao_cao(card, kiem)) + "\n")
    print(json.dumps(kiem, ensure_ascii=False, default=str))
    print("->", GOI, OUT_MD)


def do_so(ctx, ids, p, X, fold, lang, that, sua, k104, ng, pn, Xn, th, cong) -> dict:
    so = {"auc_tu_nhien": {}, "auc_ngoai_doi": {}}
    for lg in ("vi", "en"):
        k = (that | sua) & (lang == lg)
        so["auc_tu_nhien"][lg] = round(HC.auc(sua[k].astype(int), p[k]), 4)
        so["auc_ngoai_doi"][lg] = round(HC.auc(ng.y[ng.lang == lg], pn[ng.lang == lg]), 4)
    so["tep_that_bi_bao_tu_nhien"] = ti_le_bao(p[that], lang[that], lambda lg, n: np.array([th[lg][str(x)] for x in fold[that][lang[that] == lg]]))
    r = ng.y == 0
    so["tep_that_bi_bao_ngoai_doi"] = ti_le_bao(pn[r], ng.lang[r], lambda lg, n: np.array([th[lg][str(x)] for x in ng.fold[r][ng.lang[r] == lg]]))
    # nhanh khong fold: trung binh 5 mo hinh + nguong 'tat_ca'. Moi tep da nam trong tap hoc cua 4 / 5 mo hinh -> so LAC QUAN.
    pa, pan = cong.xac_suat(X, None), cong.xac_suat(Xn, None)
    so["nguong_khong_fold"] = {"tep_that_bi_bao_tu_nhien": ti_le_bao(pa[that], lang[that], lambda lg, n: th[lg]["tat_ca"]),
                               "tep_that_bi_bao_ngoai_doi": ti_le_bao(pan[r], ng.lang[r], lambda lg, n: th[lg]["tat_ca"]),
                               "ghi_chu": "moi tep da duoc 4 / 5 mo hinh hoc -> ti le lac quan; san pham nen luon dua fold"}
    # he thong tu nhien: cong chi cam tren tep khong K1 04 (nhu hoc_cong; tep thieu trong dict -> khong qua cong)
    bao = {i: bool(x >= th[lg][str(f)]) for i, x, lg, f, b in zip(ids, p, lang, fold, k104) if not b}
    so["he_thong_tu_nhien"] = {}
    for ten_ns, ns in HC.NS.items():
        a, b = HC.he_thong_tn(ctx, None, ns), HC.he_thong_tn(ctx, bao, ns)
        so["he_thong_tu_nhien"][ten_ns] = {lg: {"khong_cong": {"req2": round(a[lg][0], 4), "req4": round(a[lg][1], 4)},
                                                 "co_cong": {"req2": round(b[lg][0], 4), "req4": round(b[lg][1], 4)}} for lg in ("vi", "en")}
    return so


def lap_card(tn, ng, bo_qua, th, so, rtf, n_oof, n_k104) -> dict:
    kich = sum(os.path.getsize(os.path.join(W_DIR, f)) for f in os.listdir(W_DIR))
    bn = so["tep_that_bi_bao_ngoai_doi"]
    return {
        "ten": "cong01_v1", "lane": "P2", "ngay": time.strftime("%Y-%m-%d"), "trang_thai": "THU NGHIEM — so OOF GPU fp32, chua phai so nop (int8 CPU do P0 chay khi ghep)",
        "dau": {"cong01": "xac suat ca tep «co dau vet sua» (02 / 03) so voi tep that (01)"},
        "cho_cam": "K7 (P0): luat tam cau 8 — p < nguong[lang][fold] va nhan 02 / 03 -> 01, bo dong; 04 giu nguyen",
        "dau_vao": "diem khung 6 kenh (ghep, xoa, den, voi, spl, ttsr) + 3 dau ca tep (nen, giong, ttsf) cua san pham v9F; khong doc wav",
        "dac_trung": "moi kenh: logit max, logit trung binh 0,25 s cao nhat, logit trung vi, ti le khung > 0,5; log do dai; logit 3 dau (28 chieu); nhieu kenh am thanh -> max",
        "mo_hinh": "Linear(28, 64) -> GELU -> Dropout 0,2 -> Linear(64, 1); AdamW lr 1e-3 wd 1e-2, 30 vong, lo 256, BCE co trong so 1/sqrt(so tep o (nguon, ngon ngu, lop))",
        "ngon_ngu": ["vi", "en"],
        "du_lieu_hoc": {"tu_nhien": f"natvi / naten goc {len(tn.ids)} tep (sua {int(tn.y.sum())}), khong K1 04",
                        "ngoai_doi": f"scrapevi / scrapeen / p2x_caovi / p2x_caovisua {len(ng.ids)} tep (sua {int(ng.y.sum())}); bo {dict(bo_qua)}",
                        "nhom_giu_rieng": "khong hoc, khong danh gia (tap do chung P0)"},
        "fold": "tu nhien: Ctx9.fold (nguoi noi); ngoai doi: crc32(nhom kenh) % 5; mo hinh fold k hoc fold != k cua ca hai quan the",
        "seed": list(HC.SEEDS), "oof": {"tep": "oof_cong01.pkl", "n": n_oof, "k1_04_chi_du_doan": n_k104, "cot": ["cong01"]},
        "nguong": th, "so_do": so, "rtf": rtf, "bo_nho_trong_so_byte": kich,
        "phan_cung_hoc": "GPU fp32 (torch CUDA)", "phan_cung_cham": "CPU, numpy (scipy tuy chon), khong mang",
        "han_che": ["chua dat AUC 0,98",
                    f"vi tu nhien: cong bao {100 * so['tep_that_bi_bao_tu_nhien']['vi']:.1f} % tep that — tep that VSS (deu o fold 0) bi bao 39,5 %, nguon vi khac 6,0 %",
                    f"ngoai doi: cong bao {100 * bn['en']:.1f} % tep that en (157 tep), {100 * bn['vi']:.1f} % vi — nguong chi dat tren tep that tu nhien",
                    "nguong chi tu tep that tu nhien (cau hoi P0: co gop tep that ngoai doi?)",
                    "fold=None (khong dinh tuyen): ti le bao chi xap xi, xem so_do.nguong_khong_fold"],
    }


def lap_bao_cao(card: dict, kiem: dict) -> list[str]:
    so = card["so_do"]
    nk = so["nguong_khong_fold"]
    L = ["# Đóng gói cổng 01 bản 1 — THỬ NGHIỆM (GPU fp32, OOF)", "",
         "Sinh bởi `lanes/P2/cong01/dong_goi.py`. Gói: `experts/P2/cong01_v1/` (biến thể C). OOF trong gói tính bằng chính `score.py` (numpy).", "",
         "## Số đo", "", "| | vi | en |", "|---|---|---|"]
    for k in ("auc_tu_nhien", "auc_ngoai_doi", "tep_that_bi_bao_tu_nhien", "tep_that_bi_bao_ngoai_doi"):
        L.append(f"| {k} | {so[k]['vi']} | {so[k]['en']} |")
    for k in ("tep_that_bi_bao_tu_nhien", "tep_that_bi_bao_ngoai_doi"):
        L.append(f"| {k} — không fold (5 mô hình, ngưỡng `tat_ca`, lạc quan) | {nk[k]['vi']} | {nk[k]['en']} |")
    L += ["", "| ngân sách | ngôn ngữ | Req 2 không cổng | Req 2 có cổng | Req 4 không cổng | Req 4 có cổng |", "|---|---|---|---|---|---|"]
    for ns, d in so["he_thong_tu_nhien"].items():
        for lg, v in d.items():
            L.append(f"| {ns} | {lg} | {v['khong_cong']['req2']:.3f} | {v['co_cong']['req2']:.3f} | {100 * v['khong_cong']['req4']:.1f} % | {100 * v['co_cong']['req4']:.1f} % |")
    L += ["", "## Kiểm tra", "", f"- Lệch lớn nhất logit OOF torch (GPU) ↔ numpy, đủ {card['oof']['n']} tệp tự nhiên: {kiem['lech_torch_numpy']:.2e} (giới hạn {LECH_TOI_DA:g}).",
          f"- Đặc trưng `score.py` ↔ `hoc_cong.py`: tự nhiên {kiem['lech_dac_trung_tu_nhien']:.2e}, ngoài đời (giao diện nhiều kênh e2e) {kiem['lech_dac_trung_ngoai_doi']:.2e}.",
          f"- Tương quan hạng (Spearman) với OOF lượt `hoc_cong` (học lại, GPU không tất định): tự nhiên {kiem['tuong_quan_voi_oof_hoc_cong'][0]:.4f}, ngoài đời {kiem['tuong_quan_voi_oof_hoc_cong'][1]:.4f}.",
          f"- RTF (chỉ phần cổng, tệp 300 s): {card['rtf']}.", f"- Bộ nhớ trọng số: {card['bo_nho_trong_so_byte']} byte."]
    return L


def tao_mau(n_moi_o: int = 6, t_max: int = 1500) -> None:
    """tests/mau.pkl: tep tu nhien ngan (T <= t_max), moi o (ngon ngu, that / sua) n_moi_o tep, kem diem OOF trong goi
    va logit OOF torch (GPU) -> test kiem score.py tai tao OOF va khop torch doc lap."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
    with open(os.path.join(GOI, "oof_cong01.pkl"), "rb") as fh:
        H = pickle.load(fh)
    with open(OUT_TORCH, "rb") as fh:
        T = pickle.load(fh)
    if T["ids"] != H["ids"]:
        raise SystemExit("logit torch va OOF goi khong cung lan dong goi")
    pos = {i: n for n, i in enumerate(H["ids"])}
    rng = np.random.default_rng(0)
    mau = []
    for lg in ("vi", "en"):
        for real in (True, False):
            ung = [i for i in ctx.ids if ctx.lang[i] == lg and bool(ctx.items[i]["real"]) == real and len(ctx.PB[i]) <= t_max]
            for i in rng.choice(ung, n_moi_o, replace=False):
                mau.append({"id": str(i), "pb": ctx.PB[i].astype(np.float16), "pr": ctx.PR[i].astype(np.float16),
                            "head": dict(zip(("nen", "giong", "ttsf"), map(float, ctx.HP[i]))), "lang": lg, "that": real,
                            "fold": int(ctx.fold[i]), "p_oof": float(H["P"][pos[i], 0]), "logit_torch": float(T["logit_torch"][pos[i]])})
    os.makedirs(os.path.join(GOI, "tests"), exist_ok=True)
    with open(os.path.join(GOI, "tests", "mau.pkl"), "wb") as fh:
        pickle.dump(mau, fh)
    print("mau", len(mau), "tep ->", os.path.join(GOI, "tests", "mau.pkl"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mau":
        tao_mau()
    else:
        chay()
