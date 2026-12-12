# -*- coding: utf-8 -*-
"""05/12 (thu P0 05/12 §4): XOA TIENG VIET — dac trung hoc sau HAI BEN KHOANG GIUA TU + bo phan biet nho. Cong dat truoc: dem/N1205_XOA_KHE.md.
Ung vien = khoang giua hai tu tu can chinh CTC (n1204/khe_asr khe(), k >= 2 khung 20 ms). Nhan: 1 = co moi xoa trong [dau - 0,1 s, cuoi + 0,1 s],
2 = mep ghep (moi ghep trong cung khoang noi; van la am), 0 = am. Tep goc natvi vi, BO VSS. Fold = items[i]["fold"] (person_fold).
Dac trung moi khoang [a, b] tren khung F (T, D) (z = PCA 64 cua h12 — san pham da tinh; h12 PCA 256 o b1):
  L / R = TB 0,5 s truoc a / sau b, G = TB chinh khoang, EL / ER = 3 khung sat mep; vec = [L, R, |L-R|, G, |EL-ER|] + [cos(L,R), cos 1 s, cos(EL,ER),
  |L-R|, |L-R| 1 s, |EL-ER|, do dai]. Cot san co (chi nhanh CHONG / COLH): max cot xoa h6w6b2m3 +-0,25 / +-0,5 s, tai tam; max cot ghep fbgme3 +-0,25 s.
Nhanh: COL (max cot xoa +-0,25 s, khong hoc) | COLH (MLP tren cot) | SAU (MLP tren dac trung sau) | CHONG (sau + cot). MLP 64 an, trong so duong 10.
  b0                 (CPU) z (xlsr_frames)            -> cache/n1205_xoa_khe/b0.pkl + dem/N1205_XOA_KHE_B0.md
  trich [--lim n]    (GPU) h12 (XLS-R 12 tang san pham, fp32) natvi vi + S3 vi; CTC S3 vi; z S3; kiem z vs xlsr_frames -> cache/n1205_xoa_khe/h12.pkl, s3.pkl
  b1                 (CPU) h12 PCA 256 + cong I3 tren S3 (p4_xacnhan_ngoai, CHI CHAM) -> dem/N1205_XOA_KHE_B1.md
  rtf                (CPU 4 luong) CTC wav2vec2-base-vi tren 300 s (fp32 / int8 dong)  -> dem/N1205_XOA_KHE_RTF.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1204", "khe_asr"))
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1205_xoa_khe")
DT, KMIN, TOL = 0.02, 2, 5            # TOL khung = 0,1 s
Q = 0.005                              # ngan sach tep 0,5 %
S3 = "p4_xacnhan_ngoai"
CTC_VI = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
# 05/12 17:25 (TRUOC khi co so nao): HGB qua cham khi CPU 156 bi tranh (load 62 / 40 nhan; HGB 1k hang x 327 cot ~30 s / fold) -> doi sang
# MLP nho (class MLP); am thuong rut 25 % (trong so x4 de giu ti le), giu MOI duong + MOI mep ghep. PCA h12 256 -> 128. HGB duoi day khong con dung.
HGB = dict(max_iter=int(os.environ.get("XK_ITER", 150)), learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
           early_stopping=False, random_state=0)
W_DUONG, RUT_AM = 10.0, 0.25
NPCA = 128


# ---------------------------------------------------------------- ung vien + dac trung
def ung_vien(am, blank, ws) -> list:
    import khe as K
    return K.khe(np.asarray(am).astype(int), blank, ws, KMIN)


def _cs(F: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, F.shape[1]), np.float64), np.cumsum(F.astype(np.float64), 0)])


def _tb(cs, s, e):
    s, e = max(s, 0), min(e, len(cs) - 1)
    return (cs[e] - cs[s]) / (e - s) if e - s >= 2 else np.full(cs.shape[1], np.nan)


def _cos(u, v) -> float:
    if np.isnan(u).any() or np.isnan(v).any():
        return np.nan
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))


def _nrm(u) -> float:
    return np.nan if np.isnan(u).any() else float(np.linalg.norm(u))


def gop(cs, a: int, b: int) -> dict:
    """TB khung cua cac vung quanh khoang [a, b] (khung, gom ca hai dau)."""
    return {"L": _tb(cs, a - 25, a), "R": _tb(cs, b + 1, b + 26), "L10": _tb(cs, a - 50, a), "R10": _tb(cs, b + 1, b + 51),
            "G": _tb(cs, a, b + 1), "EL": _tb(cs, a - 3, a), "ER": _tb(cs, b + 1, b + 4)}


def vec(g: dict, glen: int) -> np.ndarray:
    L, R, EL, ER = g["L"], g["R"], g["EL"], g["ER"]
    return np.r_[L, R, np.abs(L - R), g["G"], np.abs(EL - ER),
                 [_cos(L, R), _cos(g["L10"], g["R10"]), _cos(EL, ER), _nrm(L - R), _nrm(g["L10"] - g["R10"]), _nrm(EL - ER), glen]].astype(np.float32)


def cot(c1: np.ndarray, c0: np.ndarray, a: int, b: int) -> list:
    mx = lambda c, s, e: float(c[max(s, 0):max(min(e, len(c)), max(s, 0) + 1)].max()) if len(c) else 0.0  # noqa: E731
    return [mx(c1, a - 12, b + 13), mx(c1, a - 25, b + 26), float(c1[min((a + b) // 2, len(c1) - 1)]), mx(c0, a - 12, b + 13)]


def bang_nat(items: dict, ctc: dict, O1: dict, O0: dict) -> dict:
    """Bang ung vien natvi vi goc khong VSS: rows (id, a, b, lab, fold, real, col4), khop moc xoa -> hang."""
    ids = sorted(i for i in ctc if items.get(i, {}).get("set") == "v6natvi" and items[i]["cfg"] == "goc"
                 and str(items[i]["meta"].get("source")) != "vss" and i in O1 and i in O0)
    R = {k: [] for k in ("id", "a", "b", "lab", "fold", "real", "col")}; J = []
    for i in ids:
        c = ctc[i]; K = ung_vien(c["am"], c["blank"], c["ws"]); g, x = C.joints2(items[i]["meta"])
        c1, c0 = np.asarray(O1[i], np.float32)[:, 1], np.asarray(O0[i], np.float32)[:, 0]; n0 = len(R["id"])
        for a, b in K:
            hx = any(a - TOL <= t / DT <= b + 1 + TOL for t in x); hg = any(a - TOL <= t / DT <= b + 1 + TOL for t in g)
            R["id"].append(i); R["a"].append(a); R["b"].append(b); R["lab"].append(1 if hx else 2 if hg else 0)
            R["fold"].append(items[i]["fold"]); R["real"].append(bool(items[i]["real"])); R["col"].append(cot(c1, c0, a, b))
        for t in x:
            f = t / DT; w = c1[max(0, int(f) - 25):int(f) + 26]
            rows = [n0 + k for k, (a, b) in enumerate(K) if a - TOL <= f <= b + 1 + TOL]
            J.append({"id": i, "t": t, "khong": bool((w.max() if len(w) else 0) < 0.02), "rows": rows, "fold": items[i]["fold"]})
    R = {k: np.asarray(v) for k, v in R.items()}; R["col"] = R["col"].astype(np.float32)
    return {"R": R, "J": J, "ids": ids}


# ---------------------------------------------------------------- do
def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float); pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.r_[pos, neg], kind="mergesort"), kind="mergesort") + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ngan_sach(S: np.ndarray, R: dict, q: float = Q) -> dict:
    """{fold: nguong} = phan vi higher 1 - q cua diem max moi tep THAT cac fold khac."""
    fm = {}
    for s, i, f, re in zip(S, R["id"], R["fold"], R["real"]):
        if re:
            fm[i] = (max(fm.get(i, (-np.inf, f))[0], s), f)
    v = np.array([m for m, _ in fm.values()]); fo = np.array([f for _, f in fm.values()])
    return {k: float(np.quantile(v[fo != k], 1 - q, method="higher")) if (fo != k).any() else np.inf for k in sorted(set(R["fold"].tolist()))}


def bat(S: np.ndarray, J: list, th: dict) -> tuple:
    tot = [0, 0, 0, 0]            # bat moi, moi, bat khong ung vien, khong ung vien
    for j in J:
        ok = bool(j["rows"]) and max(S[r] for r in j["rows"]) > th[j["fold"]]
        tot[0] += ok; tot[1] += 1; tot[2] += ok and j["khong"]; tot[3] += j["khong"]
    return tuple(tot)


class MLP:
    """Bo phan biet NHO: chuan hoa (TB / do lech tren tap hoc, NaN -> 0) + MLP 1 lop an 64 (GELU, dropout 0,1), BCE trong so duong, Adam 1e-3, 15 vong."""

    def __init__(self, mu, sd, net):
        self.mu, self.sd, self.net = mu, sd, net

    def predict_proba(self, X):
        import torch
        Z = np.nan_to_num((X - self.mu) / self.sd).astype(np.float32); out = []
        with torch.no_grad():
            for s in range(0, len(Z), 65536):
                out.append(torch.sigmoid(self.net(torch.from_numpy(Z[s:s + 65536]))).numpy()[:, 0])
        p = np.concatenate(out) if out else np.zeros(0, np.float32)
        return np.c_[1 - p, p]


def hoc_mlp(X, y, w):
    import torch
    torch.manual_seed(0); rng = np.random.default_rng(0)
    mu = np.nanmean(X, 0); sd = np.nanstd(X, 0) + 1e-6; mu, sd = np.nan_to_num(mu), np.nan_to_num(sd, nan=1.0)
    Z = torch.from_numpy(np.nan_to_num((X - mu) / sd).astype(np.float32)); Y = torch.from_numpy(y.astype(np.float32)); W = torch.from_numpy(w.astype(np.float32))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(int(os.environ.get("XK_EP", 15))):
        net.train()
        for idx in np.array_split(rng.permutation(len(Z)), max(1, len(Z) // 512)):
            t = torch.from_numpy(idx); opt.zero_grad()
            l = torch.nn.functional.binary_cross_entropy_with_logits(net(Z[t])[:, 0], Y[t], weight=W[t]); l.backward(); opt.step()
    net.eval()
    return MLP(mu, sd, net)


def oof_hgb(X: np.ndarray, R: dict) -> tuple:
    """OOF 5 fold nguoi noi (ten giu tu ban HGB; nay la MLP nho — xem ghi chu 17:20)."""
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
    y = (R["lab"] == 1).astype(int); rut = np.random.default_rng(0).random(len(y)) < RUT_AM
    giu = (R["lab"] != 0) | rut; w = np.where(y == 1, W_DUONG, np.where(R["lab"] == 2, 1.0, 1.0 / RUT_AM)); S = np.full(len(y), np.nan); M = {}
    for k in sorted(set(R["fold"].tolist())):
        tr = (R["fold"] != k) & giu; te = R["fold"] == k; t0 = time.time()
        m = hoc_mlp(X[tr], y[tr], w[tr] / w[tr].mean()); S[te] = m.predict_proba(X[te])[:, 1]; M[k] = m
        print(f"    mlp fold {k}: hoc {int(tr.sum())} hang ({int(y[tr].sum())} duong), {X.shape[1]} cot, {time.time() - t0:.0f} s", flush=True)
    return S, M


def bao_nhanh(ten: str, S: np.ndarray, B: dict) -> tuple:
    R, J = B["R"], B["J"]; pos, neg, gh = R["lab"] == 1, R["lab"] != 1, R["lab"] == 2
    kh_rows = sorted({r for j in J if j["khong"] for r in j["rows"]})
    out = []
    for q in (0.005, 0.01):
        th = ngan_sach(S, R, q); out.append(bat(S, J, th))
    a_all, a_kh, a_gh = auc(S[pos], S[neg]), auc(S[kh_rows], S[neg]), auc(S[pos], S[gh])
    (b5, n5, k5, nk5), (b1, _, k1, _) = out
    return (f"| {ten} | {a_all:.3f} | {a_kh:.3f} | {a_gh:.3f} | {b5} / {n5} ({b5 / max(n5, 1):.1%}) | {k5} / {nk5} | {b1} ({b1 / max(n5, 1):.1%}) | {k1} |",
            {"auc": a_all, "auc_khong": a_kh, "auc_ghep": a_gh, "bat05": b5, "bat10": b1, "bat05_khong": k5})


HDR = ["| nhánh | AUC mối / âm | AUC mối không ứng viên / âm | AUC mối / mép ghép | bắt @ 0,5 % tệp | trong đó không ứng viên | bắt @ 1 % | không ứng viên @ 1 % |",
       "|---|---|---|---|---|---|---|---|"]


# ---------------------------------------------------------------- b0: z
def b0(a) -> None:
    items = C.items_nat(); ctc = pickle.load(open(os.path.join(C.P4, "cache", "n1204_khe", "ctc_vi.pkl"), "rb"))
    O1 = pickle.load(open(os.path.join(C.OOF_DIR, "h6w6b2m3_vft4v.pkl"), "rb")); O0 = pickle.load(open(os.path.join(C.OOF_DIR, "fbgme3_vft4v.pkl"), "rb"))
    t0 = time.time(); B = bang_nat(items, ctc, O1, O0); R = B["R"]
    if a.lim:
        keep = set(B["ids"][::max(1, len(B["ids"]) // a.lim)]); m = np.array([i in keep for i in R["id"]]); idx = np.flatnonzero(m); remap = {o: n for n, o in enumerate(idx)}
        B["R"] = R = {k: v[m] for k, v in R.items()}; B["J"] = [dict(j, rows=[remap[r] for r in j["rows"]]) for j in B["J"] if j["id"] in keep]
    print(f"bang: {len(R['id'])} khoang, duong {int((R['lab'] == 1).sum())}, mep ghep {int((R['lab'] == 2).sum())}, moi {len(B['J'])}, {time.time() - t0:.0f} s", flush=True)
    t1 = time.time(); X = np.zeros((len(R["id"]), 64 * 5 + 7), np.float32); giay = 0.0; cur = None
    for n, (i, a_, b_) in enumerate(zip(R["id"], R["a"], R["b"])):
        if i != cur:
            cur = i; F = C.frames(i); cs = _cs(F); giay += len(F) * DT
        X[n] = vec(gop(cs, int(a_), int(b_)), int(b_ - a_ + 1))
    t_dac = time.time() - t1
    print(f"dac trung z: {X.shape}, {t_dac:.0f} s cho {giay / 3600:.2f} h am (RTF gop {t_dac / max(giay, 1):.5f})", flush=True)
    Xc = R["col"]; dong, ket = [], {}
    S_col = Xc[:, 0].astype(float); d, ket["COL"] = bao_nhanh("COL", S_col, B); dong.append(d)
    S, _ = oof_hgb(Xc, R); d, ket["COLH"] = bao_nhanh("COLH", S, B); dong.append(d); OO = {"COL": S_col, "COLH": S}
    t2 = time.time(); S, Msau = oof_hgb(X, R); t_hoc = time.time() - t2; d, ket["SAU"] = bao_nhanh("SAU (z)", S, B); dong.append(d); OO["SAU"] = S
    t3 = time.time(); _ = Msau[0].predict_proba(X[:20000]); t_du = (time.time() - t3) / 20000          # giay / khoang
    S, Mch = oof_hgb(np.c_[X, Xc], R); d, ket["CHONG"] = bao_nhanh("CHONG (z + cột)", S, B); dong.append(d); OO["CHONG"] = S
    os.makedirs(CD, exist_ok=True)
    pickle.dump({"R": R, "J": B["J"], "OOF": OO, "M_sau": Msau, "M_chong": Mch, "ket": ket}, open(os.path.join(CD, f"b0{'_lim' if a.lim else ''}.pkl"), "wb"))
    nthat = len({i for i, re in zip(R["id"], R["real"]) if re}); s_that = sum(len(C.frames(i)) * DT for i in {i for i, re in zip(R["id"], R["real"]) if re})
    mat = int((R["real"]).sum()) / max(s_that, 1)
    I1 = ket["SAU"]["auc"] >= 0.80 and ket["SAU"]["auc_khong"] >= 0.75; I2 = ket["CHONG"]["bat05"] - ket["COLH"]["bat05"] >= 40
    col_ti = ket["COL"]["bat05"] / max(len(B["J"]), 1)
    L = [f"# N1205 xoá vi — bước 0 (z = PCA 64 của h12, có sẵn) {'[THỬ --lim]' if a.lim else ''}", "",
         f"Natvi vi tệp gốc không VSS: {len(B['ids'])} tệp ({nthat} thật), {len(R['id'])} khoảng giữa từ (k ≥ {KMIN}), "
         f"dương {int((R['lab'] == 1).sum())}, mép ghép {int((R['lab'] == 2).sum())}; mối xoá {len(B['J'])} "
         f"(không có khoảng nào khớp: {sum(not j['rows'] for j in B['J'])}; «không ứng viên» {sum(j['khong'] for j in B['J'])}). "
         f"Khoảng / giây tệp thật {mat:.2f}. OOF 5 fold người nói, nền vft4v, cột `h6w6b2m3_vft4v` / ghép `fbgme3_vft4v`.", "",
         "Ngưỡng «ngân sách tệp» q: phân vị higher 1 − q của điểm max mỗi tệp thật các fold khác; «bắt» = một khoảng khớp mối vượt ngưỡng fold.", ""] + HDR + dong + [
        "", "## Cổng trung gian (đặt trước, dem/N1205_XOA_KHE.md)", "",
        f"- Kiểm tỉ lệ thước: COL bắt {col_ti:.1%} @ 0,5 % (kỳ vọng 30–38 %; 10x vi nền 0,347) — {'✅' if 0.30 <= col_ti <= 0.38 else '⚠️ lệch, đọc thận trọng'}",
        f"- **I1** SAU AUC mối {ket['SAU']['auc']:.3f} (≥ 0,80), không ứng viên {ket['SAU']['auc_khong']:.3f} (≥ 0,75) ⇒ {'ĐẠT ✅' if I1 else 'TRƯỢT ❌'}",
        f"- **I2** CHONG − COLH @ 0,5 %: {ket['CHONG']['bat05']} − {ket['COLH']['bat05']} = {ket['CHONG']['bat05'] - ket['COLH']['bat05']:+d} mối (≥ +40) ⇒ {'ĐẠT ✅' if I2 else 'TRƯỢT ❌'}",
        "", f"RTF thêm (CPU, một luồng numpy): gộp đặc trưng z {t_dac / max(giay, 1):.5f}; MLP dự đoán {t_du * 1e6:.1f} µs / khoảng × {mat:.2f} khoảng/s = "
        f"{t_du * mat:.6f}. Học 5 fold SAU: {t_hoc:.0f} s. (Chưa gồm căn chỉnh CTC — xem N1205_XOA_KHE_RTF.md.)"]
    ra = os.path.join(C.DEM, f"N1205_XOA_KHE_B0{'_lim' if a.lim else ''}.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- trich (GPU): h12 natvi vi + S3 vi
def items_s3() -> dict:
    from v6.boundary import detect as D
    out = {}
    for e in json.load(open(os.path.join(KHO, "data_labels", "v6", S3, "manifest.json"), encoding="utf-8")):
        if e["meta"].get("lang") == "vi":
            out[e["id"]] = {"wav": os.path.normpath(os.path.join(D.V4, e["wav"])), "meta": e["meta"], "kind": e["kind"]}
    return out


def trich(a) -> None:
    import torch
    sys.path.insert(0, os.path.join(C.P4, "h6i8_v1")); import score as S  # noqa: E401
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    hub = os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2)
    m, fx = S.xlsr(); m = m.to(dev).eval()
    if dev == "cuda":
        giu = torch.empty(int(1.0e9) // 4, device=dev); del giu                                    # chiem VRAM ngay (bo cap phat giu lai)
    W64 = np.load(os.path.join(C.P4, "h6i8_v1", "weights", "pca64.npz"))["W"].astype(np.float32)
    pr = Wav2Vec2Processor.from_pretrained(CTC_VI, cache_dir=hub); mc = Wav2Vec2ForCTC.from_pretrained(CTC_VI, cache_dir=hub).to(dev).eval()
    mc = mc.half() if dev == "cuda" else mc
    tk = pr.tokenizer; blank, ws = tk.pad_token_id, tk.convert_tokens_to_ids(tk.word_delimiter_token)

    def h12(x: np.ndarray) -> np.ndarray:
        acc = []
        for s0, a_, b_ in S.khuc(len(x)):
            seg = x[s0:s0 + int(S.CHUNK_S * S.SR)].astype(np.float32)
            with torch.no_grad():
                h = m(fx(seg, sampling_rate=S.SR, return_tensors="pt").input_values.to(dev), output_hidden_states=True).hidden_states[0]
                for layer in m.encoder.layers[:12]:
                    o = layer(h); h = o[0] if isinstance(o, tuple) else o
            acc.append(h[0].float().cpu().numpy()[a_:b_])
        return np.concatenate(acc)

    items = C.items_nat(); ctc = pickle.load(open(os.path.join(C.P4, "cache", "n1204_khe", "ctc_vi.pkl"), "rb"))
    nat = sorted(i for i in ctc if items.get(i, {}).get("set") == "v6natvi" and items[i]["cfg"] == "goc" and str(items[i]["meta"].get("source")) != "vss")
    s3 = items_s3(); s3ids = sorted(s3)
    if a.lim:
        nat, s3ids = nat[:a.lim], s3ids[:a.lim]
    os.makedirs(CD, exist_ok=True); rng = np.random.default_rng(0)
    out = {"nat": {}, "s3": {}, "kiem_z": []}; mau = []; t0 = time.time(); giay = 0.0; vmax = 0
    for bo, ids in (("nat", nat), ("s3", s3ids)):
        for n, i in enumerate(ids):
            x = doc_wav(items[i]["wav"] if bo == "nat" else s3[i]["wav"]); giay += len(x) / 16000
            H = h12(x)
            if bo == "nat":
                c = ctc[i]; am, bl, w_ = c["am"], c["blank"], c["ws"]
            else:
                v = pr(x, sampling_rate=16000, return_tensors="pt").input_values.to(dev)
                with torch.no_grad():
                    am = mc(v.half() if dev == "cuda" else v).logits[0].float().argmax(-1).cpu().numpy().astype(np.int16)
                bl, w_ = blank, ws
            z = ((H - np.median(H, axis=0, keepdims=True)) @ W64).astype(np.float16)
            if bo == "nat" and n < 40:
                zr = C.frames(i); k = min(len(zr), len(z)); d = np.abs(zr[:k] - z[:k].astype(np.float32))
                out["kiem_z"].append((i, len(zr), len(z), float(d.max()), float(np.median(d)), float(np.corrcoef(zr[:k].ravel(), z[:k].astype(np.float32).ravel())[0, 1])))
            if len(mau) < 120000 and bo == "nat":
                mau.append(H[rng.choice(len(H), size=min(len(H), 40), replace=False)].astype(np.float16))
            cs = _cs(H); K = ung_vien(am, bl, w_); rec = []
            for a_, b_ in K:
                g = gop(cs, a_, b_)
                rec.append((a_, b_, np.stack([g[k] for k in ("L", "R", "G", "EL", "ER", "L10", "R10")]).astype(np.float16)))
            out[bo][i] = {"K": rec, "T": len(H)}
            if bo == "s3":
                out[bo][i].update({"am": am, "blank": bl, "ws": w_, "z": z})
            vmax = max(vmax, torch.cuda.max_memory_reserved() // 2 ** 20) if dev == "cuda" else 0
            if n % 300 == 0:
                print(f"  {bo} {n}/{len(ids)} tep, {giay / 3600:.2f} h am, {time.time() - t0:.0f} s, VRAM dinh {vmax} MiB", flush=True)
    M = np.concatenate(mau).astype(np.float32); mu = M.mean(0); _, sv, Vt = np.linalg.svd(M - mu, full_matrices=False)
    out["pca256"] = {"mu": mu.astype(np.float32), "W": Vt[:NPCA].T.astype(np.float32), "ev": float((sv[:NPCA] ** 2).sum() / (sv ** 2).sum())}
    p = os.path.join(CD, f"h12{'_lim' if a.lim else ''}.pkl"); pickle.dump(out, open(p + ".tmp", "wb"), protocol=4); os.replace(p + ".tmp", p)
    kz = np.array([r[3:] for r in out["kiem_z"]]) if out["kiem_z"] else np.zeros((1, 3))
    print(f"trich: nat {len(out['nat'])} + s3 {len(out['s3'])} tep, {giay / 3600:.2f} h am, {time.time() - t0:.0f} s (RTF GPU {(time.time() - t0) / max(giay, 1):.4f}), "
          f"VRAM dinh {vmax} MiB; PCA{NPCA} giu {out['pca256']['ev']:.3f} phuong sai; kiem z vs xlsr_frames ({len(out['kiem_z'])} tep): "
          f"max|d| p50 {np.median(kz[:, 0]):.3f}, trung vi |d| p50 {np.median(kz[:, 1]):.4f}, corr p50 {np.median(kz[:, 2]):.4f} -> {p}", flush=True)


# ---------------------------------------------------------------- b1: h12 PCA 256 + I3 tren S3
def _vec_h(P: np.ndarray, pca: dict, glen: int) -> np.ndarray:
    """P (7, 1024) f16 [L, R, G, EL, ER, L10, R10] -> vec nhu b0 tren PCA NPCA (cos / chuan tren 1024 chieu day du)."""
    Pf = P.astype(np.float32); Z = (Pf - pca["mu"]) @ pca["W"]
    g = dict(zip(("L", "R", "G", "EL", "ER", "L10", "R10"), Pf)); L, R_, EL, ER = Z[0], Z[1], Z[3], Z[4]
    return np.r_[L, R_, np.abs(L - R_), Z[2], np.abs(EL - ER), [_cos(g["L"], g["R"]), _cos(g["L10"], g["R10"]), _cos(g["EL"], g["ER"]),
                 _nrm(g["L"] - g["R"]), _nrm(g["L10"] - g["R10"]), _nrm(g["EL"] - g["ER"]), glen]].astype(np.float32)


def b1(a) -> None:
    from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
    sf = "_lim" if a.lim else ""; B = pickle.load(open(os.path.join(CD, f"b0{sf}.pkl"), "rb")); R = B["R"]; Hh = pickle.load(open(os.path.join(CD, f"h12{sf}.pkl"), "rb")); pca = Hh["pca256"]
    look = {(i, int(a_), int(b_)): P for i, v in Hh["nat"].items() for a_, b_, P in v["K"]}
    X = np.full((len(R["id"]), pca["W"].shape[1] * 5 + 7), np.nan, np.float32); thieu = 0
    for n, (i, a_, b_) in enumerate(zip(R["id"], R["a"], R["b"])):
        P = look.get((i, int(a_), int(b_)))
        if P is None:
            thieu += 1; continue
        X[n] = _vec_h(P, pca, int(b_ - a_ + 1))
    Bb = {"R": R, "J": B["J"]}; dong, ket = [], {}
    S, Mh = oof_hgb(X, R); d, ket["SAU_H"] = bao_nhanh(f"SAU (h12 PCA {NPCA})", S, Bb); dong.append(d)
    S2, Mhc = oof_hgb(np.c_[X, R["col"]], R); d, ket["CHONG_H"] = bao_nhanh("CHONG (h12 + cột)", S2, Bb); dong.append(d)
    # S3: am / duong tren chinh tep S3 vi (CHI CHAM). z S3 = cong thuc san pham tu h12 GPU.
    s3 = items_s3(); rows_z, rows_h, lab, kind = [], [], [], []
    for i, v in Hh["s3"].items():
        g, x = C.joints2(s3[i]["meta"]); cs = _cs(v["z"].astype(np.float32))
        for a_, b_, P in v["K"]:
            hx = any(a_ - TOL <= t / DT <= b_ + 1 + TOL for t in x); hg = any(a_ - TOL <= t / DT <= b_ + 1 + TOL for t in g)
            rows_z.append(vec(gop(cs, a_, b_), b_ - a_ + 1)); rows_h.append(_vec_h(P, pca, b_ - a_ + 1)); lab.append(1 if hx else 2 if hg else 0)
            kind.append(s3[i]["meta"]["edits"][0]["tool"] if s3[i]["meta"].get("edits") else "-")
    lab, kind = np.array(lab), np.array(kind); Xz, Xh = np.array(rows_z), np.array(rows_h)
    Msau = B["M_sau"]; pz = np.mean([m.predict_proba(Xz)[:, 1] for m in Msau.values()], 0); ph = np.mean([m.predict_proba(Xh)[:, 1] for m in Mh.values()], 0)
    nm = int((lab == 1).sum()); nj = sum(len(C.joints2(s3[i]["meta"])[1]) for i in Hh["s3"])
    L = ["# N1205 xoá vi — bước 1 (h12 đầy đủ, PCA 128) + cổng I3 trên bộ xác nhận mới S3", "",
         f"h12: XLS-R 12 tầng của sản phẩm (fp32 GPU; sản phẩm dùng int8 CPU), gộp như b0, chiếu PCA {NPCA} (giữ {pca['ev']:.3f} phương sai; cos / chuẩn trên 1 024 chiều). "
         f"Khoảng natvi thiếu h12: {thieu}. Kiểm z (công thức sản phẩm) vs xlsr_frames: {len(Hh['kiem_z'])} tệp, "
         f"corr trung vị {np.median([r[5] for r in Hh['kiem_z']]) if Hh['kiem_z'] else float('nan'):.4f}.", ""] + HDR + [
        next(x for x in open(os.path.join(C.DEM, f"N1205_XOA_KHE_B0{sf}.md"), encoding="utf-8") if x.startswith("| SAU (z)")).rstrip(),
        next(x for x in open(os.path.join(C.DEM, f"N1205_XOA_KHE_B0{sf}.md"), encoding="utf-8") if x.startswith("| CHONG (z")).rstrip()] + dong + [
        "", f"## I3 — S3 `{S3}` vi (CHỈ CHẤM; {len(Hh['s3'])} tệp, {len(lab)} khoảng, dương {nm} / {nj} mối xoá, mép ghép {int((lab == 2).sum())})", "",
        "| mô hình (TB 5 fold, học natvi) | AUC mối / âm | AUC mối / mép ghép | s3_tay | s3_khop | AUC OOF natvi | I3 (≥ 0,75 và tụt ≤ 0,05) |", "|---|---|---|---|---|---|---|"]
    for ten, p, ref in (("SAU (z)", pz, B["ket"]["SAU"]["auc"]), ("SAU (h12)", ph, ket["SAU_H"]["auc"])):
        au = auc(p[lab == 1], p[lab != 1]); ok = au >= 0.75 and au >= ref - 0.05
        tt = [auc(p[(lab == 1) & (kind == k)], p[lab != 1]) for k in ("s3_tay", "s3_khop")]
        L.append(f"| {ten} | {au:.3f} | {auc(p[lab == 1], p[lab == 2]):.3f} | {tt[0]:.3f} | {tt[1]:.3f} | {ref:.3f} | {'ĐẠT ✅' if ok else 'TRƯỢT ❌'} |")
    I1 = ket["SAU_H"]["auc"] >= 0.80 and ket["SAU_H"]["auc_khong"] >= 0.75; I2 = ket["CHONG_H"]["bat05"] - B["ket"]["COLH"]["bat05"] >= 40
    L += ["", f"- **I1 (h12)** {'ĐẠT ✅' if I1 else 'TRƯỢT ❌'}; **I2 (h12)** CHONG_H − COLH = {ket['CHONG_H']['bat05'] - B['ket']['COLH']['bat05']:+d} ⇒ {'ĐẠT ✅' if I2 else 'TRƯỢT ❌'}"]
    pickle.dump({"OOF_SAU_H": S, "OOF_CHONG_H": S2, "M_sau_h": Mh, "M_chong_h": Mhc, "ket": ket, "s3": {"lab": lab, "kind": kind, "pz": pz, "ph": ph}},
                open(os.path.join(CD, f"b1{sf}.pkl"), "wb"))
    ra = os.path.join(C.DEM, f"N1205_XOA_KHE_B1{sf}.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------- rtf CTC (CPU)
def rtf(a) -> None:
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    torch.set_num_threads(4); hub = os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None
    items = C.items_nat(); ids = sorted(i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and it.get("wav"))
    x = np.concatenate([doc_wav(items[i]["wav"]) for i in ids[:60]])[: 300 * 16000].astype(np.float32); dur = len(x) / 16000
    pr = Wav2Vec2Processor.from_pretrained(CTC_VI, cache_dir=hub); m = Wav2Vec2ForCTC.from_pretrained(CTC_VI, cache_dir=hub).eval()
    L = ["# N1205 xoá vi — RTF căn chỉnh CTC (wav2vec2-base-vietnamese-250h), CPU 4 luồng", "",
         f"Âm thanh {dur:.0f} s (nối tệp natvi), khúc 30 s. Tải máy lúc đo (loadavg): {open('/proc/loadavg').read().split()[:3]} / {os.cpu_count()} nhân — "
         "máy chung đang tải nặng nên số này BI QUAN so với máy rỗng của P0.", "",
         "| bản | giây | RTF |", "|---|---|---|"]
    for ten, mm in (("fp32", m), ("int8 động", torch.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8))):
        t0 = time.time()
        with torch.no_grad():
            for s in range(0, len(x), 30 * 16000):
                mm(pr(x[s:s + 30 * 16000], sampling_rate=16000, return_tensors="pt").input_values)
        dt = time.time() - t0; L.append(f"| {ten} | {dt:.1f} | {dt / dur:.4f} |")
    ra = os.path.join(C.DEM, "N1205_XOA_KHE_RTF.md"); open(ra, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["b0", "trich", "b1", "rtf"]); ap.add_argument("--lim", type=int, default=0)
    a = ap.parse_args(); {"b0": b0, "trich": trich, "b1": b1, "rtf": rtf}[a.cmd](a)
