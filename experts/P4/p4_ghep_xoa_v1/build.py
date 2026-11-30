# -*- coding: utf-8 -*-
"""Gói P4 `p4_ghep_xoa_v1` (30/11/2026, bản 1.1.0 = ứng viên FBGME3_W6B2M3 + A1R, CÓ MEPD) — kênh ghép (cột 0) và xoá (cột 1) của lane P4, dạng OOF theo hợp đồng H3 (`lanes/CHUNG.md` §4).

Thành phần (mọi tệp nguồn là OOF 5 fold theo người nói đã có trong `experts/P4/oof/`):
  - cột 0 GHÉP = cột 0 của `fbgme3_<nen>.pkl`: nền P0 + TR3 (Zipformer TR, 3 seed) + LoRA w2v-BERT `bg` (vi) / W + `bg` (en), gộp muộn tại đỉnh,
    + MEPD (đầu dò «mép kia» của dòng ghép, `experts/P4/n1116/ket_hop/kh.py mep`).
  - cột 1 XOÁ  = cột 1 của `h6w6b2m3_<nen>.pkl`: H6 (a2z, x1x, x1g) + TB logit 3 seed LoRA w2v-BERT đoạn 6 s `_w6b2` (âm khó B2).
  - giải mã: A2X (`experts/P4/n1111/q02_req10_en/wx.py giai_ma`) với bộ chọn mép A1 HỌC LẠI trên chính bound này (A1R,
    `experts/P4/cache/giai_ma_hoc_w6b2m3_<nen>_ns005.pkl`).
<nen> ∈ {vft4v, vft4vs1, vft4vs2}: 3 nền (3 seed của chồng nền FT-4v). Nộp chính: vft4v; hai nền kia để đo độ ổn định.

  python experts/P4/p4_ghep_xoa_v1/build.py oof   [--nen vft4v vft4vs1 vft4vs2]   -> oof_p4_ghep_xoa_v1[_<nen>].pkl (cạnh tệp này)
  python experts/P4/p4_ghep_xoa_v1/build.py kiem  [--nen ...]                     -> kiểm hợp đồng H3 trên tệp đã dựng
  python experts/P4/p4_ghep_xoa_v1/build.py so    --md M [--B 500]               -> bảng chỉ tiêu P0 (req_check) kèm bootstrap
  python experts/P4/p4_ghep_xoa_v1/build.py a1r                                    -> chép 3 mô hình A1R vào weights/
  python experts/P4/p4_ghep_xoa_v1/build.py trong_so                               -> chép trọng số bản toàn bộ dữ liệu + xuất hằng số -> weights/, MANIFEST.json
"""
from __future__ import annotations

import argparse
import os
import pickle
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OOF = os.path.join(KHO, "experts", "P4", "oof")
NEN = ("vft4v", "vft4vs1", "vft4vs2")
TEN = "p4_ghep_xoa_v1"


def ghep_cot(g: dict, x: dict) -> dict:
    """{id: (T, 2) float16} = [cột 0 của g, cột 1 của x], cắt về độ dài ngắn hơn (hàm thuần)."""
    out = {}
    for i in g:
        if i not in x:
            continue
        a, b = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(a), len(b))
        out[i] = np.c_[a[:m], b[:m]].astype(np.float16)
    return out


def kiem_h3(d: dict, can: set) -> list:
    """Danh sách lỗi hợp đồng H3 (rỗng = đạt): đủ id cần, mảng (T, 2) float16, giá trị trong [0, 1], T > 0 (hàm thuần)."""
    loi = []
    thieu = can - set(d)
    if thieu:
        loi.append(f"thieu {len(thieu)} id, vd {sorted(thieu)[:3]}")
    for i, v in d.items():
        v = np.asarray(v)
        if v.ndim != 2 or v.shape[1] != 2 or v.dtype != np.float16 or len(v) == 0:
            loi.append(f"{i}: dang {v.shape} {v.dtype}"); break
        if not (np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1):
            loi.append(f"{i}: gia tri ngoai [0, 1]"); break
    return loi


def ten_tep(nen: str) -> str:
    return os.path.join(HERE, f"oof_{TEN}.pkl" if nen == "vft4v" else f"oof_{TEN}_{nen}.pkl")


def id_can() -> set:
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    return {i for i, it in C.items_nat().items() if it["set"] in C.NAT and it["cfg"] == "goc"}


def oof(a) -> None:
    for s in a.nen:
        g, x = (pickle.load(open(os.path.join(OOF, f"{n}_{s}.pkl"), "rb")) for n in ("fbgme3", "h6w6b2m3"))
        d = ghep_cot(g, x); p = ten_tep(s); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(f"{s}: {len(d)} id -> {p}", flush=True)


def kiem(a) -> None:
    can = id_can(); ok = True
    for s in a.nen:
        d = pickle.load(open(ten_tep(s), "rb")); loi = kiem_h3(d, can); ok &= not loi
        print(f"{s}: {len(d)} id (can {len(can)} natvi / naten goc): {'DAT' if not loi else loi}", flush=True)
    sys.exit(0 if ok else 1)


def a1r(a) -> None:
    os.makedirs(os.path.join(HERE, "weights"), exist_ok=True)
    for s in NEN:
        src = os.path.join(KHO, "experts", "P4", "cache", f"giai_ma_hoc_w6b2m3_{s}_ns005.pkl")
        dst = os.path.join(HERE, "weights", f"a1r_{s}.pkl"); shutil.copy2(src, dst); print(src, "->", dst)


# (ten trong weights/, nguon (tuong doi KHO), vai tro) — trong so BAN HOC TOAN BO DU LIEU (fold 5 / cuoi) do lane hoc, can de cham tep moi
TS = [(f"xoa_w6b2_s{k}_f5.pt", f"experts/P4/cache/n1118_vong/ft8/m_w6b2{t}_f5.pt",
       f"cot xoa: LoRA w2v-BERT 2.0 doan 6 s '_w6b2' seed {k} (n1118/vong/ssl_ft8.py --fold 5)") for k, t in ((0, ""), (1, "_s1"), (2, "_s2"))] + [
      ("ghep_bg_f5.pt", "experts/P4/cache/n1116_ft_ben/m_bg_f5.pt", "cot ghep: LoRA w2v-BERT 2.0 'bg' (n1129/cuoi/bg_cuoi.py hoc --cot ghep --tag bg --folds 5)"),
      ("ghep_mepd_d24_cuoi.pt", "experts/P4/cache/n1129_cuoi/mep_d24_cuoi.pt", "cot ghep: MEPD _d24, dau tren 4 tang w2v-BERT dong bang (n1129/cuoi/mep_cuoi.py cuoi)")] + [
      (f"ghep_tr_s{k}_f5.pt", f"experts/P4/cache/n1115_tr_zip/zc/m_s{k}_f5.pt", f"cot ghep vi: Zipformer TR seed {k} (n1115/tr_zip)") for k in range(3)] + [
      ("hs_tr3.json", "experts/P4/cache/n1116_thuc_te/hs_tr3.json", "hang so G6 TR3 theo fold 0-5 (5 = san pham; n1116/thuc_te/tt.py hs)")]
NGOAI = ["experts/P4/h6i8_v1/weights", "experts/P4/verify_v1/weights"]   # trong so goi cu dung lai (zip rieng)
NEN_HF = [  # mo hinh nen HF: P0 TU TAI dung revision (khong nam trong zip)
    {"repo": "facebook/w2v-bert-2.0", "revision": "da985ba0987f70aaeb84a80f2851cfac8c697a7b", "license": "MIT",
     "dung_cho": "LoRA xoa _w6b2 x 3, LoRA ghep bg, dac trung MEPD (tang 6/10/14/18 dong bang)", "cach": "AutoModel.from_pretrained(repo, revision=..., cache_dir=$HF_HOME/hub)"},
    {"repo": "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", "revision": "f7050b586236dc910d1157f430def2d0647b02b4", "license": "Apache-2.0",
     "dung_cho": "XLS-R 12 tang dau (h6i8_v1/weights/xlsr12/model.pt): nen FT-4v / FT-2 / verify / H6", "cach": "python experts/P4/h6i8_v1/lay_xlsr12.py (tensor trung ban da dung, script tu kiem MA_TENSOR)"},
    {"repo": "openai/whisper-small", "revision": "973afd24965f72e36ca33b3055d56a652f456b4d", "license": "Apache-2.0",
     "dung_cho": "chi khi HOC LAI A1 (n1111/m01_nen_vi/a1.py); luc cham, config da o h6i8_v1/weights/whisper_small, trong so A1 nam trong a1_m*_f5.pt", "cach": "khong can de cham"},
    {"repo": "zzasdf/viet_iter3_pseudo_label (VietASR Zipformer-vi)", "revision": "pretrained.pt sha256 trong 'nen_hoc_lai'", "license": "Apache-2.0",
     "dung_cho": "chi khi HOC LAI Zipformer (a2z / x1 / TR); trong so tinh chinh day du da o a2z_m*_f5 / x1_m_f5 / ghep_tr_s*_f5", "cach": "khong can de cham"}]


def _sha(p: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def hs_ft(ra: str) -> None:
    """hang so z cot ft (TB logit 3 seed W6B2) theo fold 0-5 = thuc_te/ft.py hs (ban do chi tinh fold 0-4) them fold 5 (ref = moi fold).
    Kiem: fold 0-4 phai TRUNG cache/n1116_thuc_te/hs_ft_w6b2m3.json. Ghi tep MOI (os.replace), khong ghi de qua link cung."""
    import json
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    oof_ = lambda n: pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))  # noqa: E731
    tab = pickle.load(open(os.path.join(C.P4, "cache", "n1113_h6i8", "ung.pkl"), "rb")); n = len(tab["id"])
    ft = np.load(os.path.join(C.P4, "cache", "n1118_vong", "ft8", "oof_ft_w6b2m3.npy"))[:n]
    lay = lambda v: np.array([float(v[i][t, 1]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])  # noqa: E731
    pv, pd_ = lay(oof_("q06i8d_zw_vft4vq")), lay(oof_("q06i8d_vft4v")); lv, ld = X0.lg(pv), X0.lg(pd_)
    R = {"vi": tab["real"] & (pv >= X0.SAN) & tab["vi"] & ~tab["vss"], "en": tab["real"] & (pd_ >= X0.SAN) & ~tab["vi"]}
    H = {lg: {str(f): [float(np.percentile(l_[r], 99) - np.median(l_[r])), float(np.median(ft[r])), float(np.percentile(ft[r], 99))]
              for f in range(6) for r in [R[lg] & (tab["fold"] != f) & ~np.isnan(ft)]} for lg, l_ in (("vi", lv), ("en", ld))}
    cu = json.load(open(os.path.join(C.P4, "cache", "n1116_thuc_te", "hs_ft_w6b2m3.json")))
    d = max(abs(x - y) for lg in cu for f in cu[lg] for x, y in zip(cu[lg][f], H[lg][f])); assert d == 0.0, d
    json.dump(H, open(ra + ".tmp", "w"), indent=1); os.replace(ra + ".tmp", ra)
    print(f"hs_ft: fold 0-4 trung ban cu (max|d| {d}), them fold 5 -> {ra}", flush=True)


def trong_so(a) -> None:
    import json
    W = os.path.join(HERE, "weights"); a1r(a)
    for ten, src, _ in TS:
        dst = os.path.join(W, ten)
        if os.path.exists(dst):
            os.remove(dst)
        try:
            os.link(os.path.join(KHO, src), dst)             # cung o dia: link cung, khong ton quota
        except OSError:
            shutil.copy2(os.path.join(KHO, src), dst)
    hs_ft(os.path.join(W, "hs_ft_w6b2m3.json"))
    sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ghep_en"))
    import ge as GE                                        # hang so bg nhu ge.tt_bang: vi = kh.hang_so, en = ge.hs_en (nen vft4vh)
    t6 = GE.tab(); w0 = np.load(GE.BG["vft4v"])[: len(t6["id"])]
    json.dump({"vi": GE.K.hang_so(w0), "en": GE.hs_en(w0, "vft4vh")[0], "lam": GE.LAM,
               "ghi_chu": "{fold 0-5: [sv, trung vi bg, p99 bg]}; 5 = san pham; z = sv * (bg - trung vi) / (p99 - trung vi), cong LAM * z tai dinh"},
              open(os.path.join(W, "hs_bg.json"), "w"), indent=1)
    vt = {t: v for t, _, v in TS}; vt.update({f"a1r_{s}.pkl": f"giai ma: A1R nen {s} (models['khong_ft']['full'] cho ban nop)" for s in NEN})
    vt["hs_bg.json"] = "hang so LoRA ghep bg vi / en theo fold 0-5 (build.py trong_so)"
    vt["hs_ft_w6b2m3.json"] = "hang so LoRA xoa W6B2 x 3 seed vi / en theo fold 0-5 (build.py hs_ft; 0-4 trung cache/n1116_thuc_te/hs_ft_w6b2m3.json)"
    nguon = {t: s for t, s, _ in TS}; nguon.update({f"a1r_{s}.pkl": f"experts/P4/cache/giai_ma_hoc_w6b2m3_{s}_ns005.pkl" for s in NEN})
    tep = [{"tep": f"weights/{t}", "byte": os.path.getsize(os.path.join(W, t)), "sha256": _sha(os.path.join(W, t)), "nguon": nguon.get(t, "build.py trong_so"), "vai_tro": vt[t]}
           for t in sorted(os.listdir(W)) if t != "MANIFEST.json"]
    ngoai = [{"tep": os.path.relpath(os.path.join(r, f), KHO), "byte": os.path.getsize(os.path.join(r, f)), "sha256": _sha(os.path.join(r, f))}
             for d in NGOAI for r, _, fs in sorted(os.walk(os.path.join(KHO, d))) for f in sorted(fs)]
    for x in ngoai:                                        # 12 tang dau XLS-R: P0 tu dung tu nen HF (khong trong zip)
        if x["tep"].endswith("xlsr12/model.pt"):
            x.update(trong_zip=False, dung="python experts/P4/h6i8_v1/lay_xlsr12.py", kiem="MA_TENSOR trong lay_xlsr12.py (sha256 tep se khac: torch.save ghi ten tep)")
    pt = os.path.join(KHO, "experts", "P4", "cache", "n1111_m01_nen_vi", "a2z", "pretrained.pt")
    json.dump({"goi": TEN, "trong_goi": tep, "goi_cu_dung_lai": ngoai, "nen_hf": NEN_HF,
               "nen_hoc_lai": [{"tep": os.path.relpath(pt, KHO), "byte": os.path.getsize(pt), "sha256": _sha(pt)}]},
              open(os.path.join(W, "MANIFEST.json"), "w"), indent=1, ensure_ascii=False)
    for x in tep:
        print(f"{x['tep']:40s} {x['byte'] / 1e6:9.1f} MB  {x['sha256'][:12]}", flush=True)
    print(f"goi cu dung lai: {len(ngoai)} tep, {sum(x['byte'] for x in ngoai) / 1e9:.2f} GB", flush=True)


def so(a) -> None:
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); sys.path.insert(0, KHO)
    import on_dinh as OD
    import s5b
    from v6.natural import req_check as RC
    rng = np.random.default_rng(0); K = ("7a", "7b", "10", "11", "10P4", "11P4", "4")
    CT = {"7a": (0.80, 1), "7b": (0.65, 1), "10": (0.78, 1), "11": (0.80, 1), "10P4": (0.78, 1), "11P4": (0.80, 1), "4": (0.03, -1)}
    L = [f"# `{TEN}` — chỉ tiêu P0 theo `v6/natural/req_check` (thước cuối: A2X + A1R, phân vị higher, tách dòng xoá, 0,5 % / kênh)", "",
         f"vi = natvi (b) không VSS, en = naten. TB 3 nền + nền thấp nhất; bootstrap tệp {a.B} lần (tệp thật / sửa lấy riêng, ngưỡng giữ nguyên). "
         "«10P4» = Req 10 chỉ trên thao tác ghép + xoá; «11P4» = Req 11 chỉ trên ghép. Mã: `build.py so`.", ""]
    for lg in ("vi", "en"):
        R = []
        for s in NEN:
            b = f"gt_p4_w6b2m3_{s}_ns005"; o = OD.ghi_rec(b, OD.za1(b)); R.append([o[0.005][i] for i in o["sets"][lg]])
        real = np.array([r["expected"] == "01" for r in R[0]]); ir, ie = np.where(real)[0], np.where(~real)[0]
        g = [s5b.chi(r) for r in R]; bs = {k: np.zeros(a.B) for k in K}
        for b in range(a.B):
            j = np.r_[rng.choice(ir, len(ir)), rng.choice(ie, len(ie))]
            m = [s5b.chi([r[x] for x in j]) for r in R]
            for k in K:
                bs[k][b] = np.mean([q[k] for q in m])
        L += [f"## {lg} — {len(ir)} tệp thật, {len(ie)} tệp sửa", "", "| chỉ tiêu | cần | TB 3 nền | " + " | ".join(NEN) + " | KTC 90 % | P(đạt) |", "|---|---|---|---|---|---|---|---|"]
        for k in K:
            c, sg = CT[k]; x = bs[k]; fm = (lambda z: f"{100 * z:.2f} %") if k == "4" else (lambda z: f"{z:.4f}")
            L.append(f"| {s5b.TEN[k]} | {'≤' if sg < 0 else '≥'} {fm(c)} | **{fm(np.mean([q[k] for q in g]))}** | " + " | ".join(fm(q[k]) for q in g)
                     + f" | [{fm(np.quantile(x, .05))}; {fm(np.quantile(x, .95))}] | {np.mean(sg * (x - c) >= 0):.2f} |")
        L.append(""); print(lg, "xong", flush=True)
    open(a.md, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["oof", "kiem", "so", "a1r", "trong_so"])
    ap.add_argument("--nen", nargs="+", default=list(NEN)); ap.add_argument("--md", default=os.path.join(HERE, "so_chi_tieu.md")); ap.add_argument("--B", type=int, default=500)
    a = ap.parse_args(); {"oof": oof, "kiem": kiem, "so": so, "a1r": a1r, "trong_so": trong_so}[a.cmd](a)
