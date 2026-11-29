# -*- coding: utf-8 -*-
"""m03_xoa_tinhieu (n1111): ENTROPY CTC am vi tai moi lam cot HGB kenh XOA (lanes/P4/nghien_cuu_1111/m03_xoa_tinhieu.md §6-§8).
Mo hinh: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0; ban vi NC chi de do, KHONG dung o day). Cua so +-0,5 s quanh ung vien.
Cot: B_ent (entropy +-2 khung - trung vi cua so), B_js (JS posterior 80 ms trai / phai), B_conf_dip. Chi hang kenh xoa (c == 1).
  selftest
  s0     (GPU) trich CTC cho moi ung vien xoa nen ft4v + ft4vs1 -> buoc 0: AUC ung vien LR [logit s] -> [+3 cot], bootstrap nguoi noi
         CONG 0 (dat truoc): vi Δ dai cao >= +0,02 va P(>0) > 0,95; en Δ dai cao >= 0. DAT -> tu xep 10_ (f2 -> ext2 -> cong); BAI -> CONTEXT
  f2     (CPU) dac trung 44 cot nen ft4vs2 (khong co san)
  ext2   (GPU) trich CTC con thieu (nen ft4vs2)
  cong   (CPU) 3 nen x {base, ctc, ctc_vi}; thuoc Ctx9 nhu k05 (vi (b), en (b1)) @0,5 % + dai 0,2-2 %; RTF; CONG §8 -> DAT: 30_ chinh thuc
Cot ghep giu nguyen v<nen>. Thuoc / khung / HGB dung lai k05_xoa_vi (import, khong sua)."""
from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import sys
import time

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, BASE)
from experts.P4 import cham_bo_moi as CB  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1011.k05_xoa_vi import k05 as K5  # noqa: E402

K = "m03_xoa_tinhieu"
CD = os.path.join(C.P4, "cache", f"n1111_{K}")
MD = os.path.join(C.DEM, "N1111_M03_XOA_TINHIEU.md")
CHO = os.path.join(C.DEM, "hang", "cho")
MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
SR, DT, HALF = 16000, 0.02, 0.5
COLS = ("B_ent", "B_js", "B_conf_dip")
NEN = {"ft4v": "vft4v", "ft4vs1": "vft4vs1", "ft4vs2": "vft4vs2"}
QS = (0.002, 0.005, 0.0075, 0.01, 0.02)
Q0 = 0.005
CACHE = os.path.join(CD, "ctc_nat.pkl")


# ---------------------------------------------------------------- CTC
def dac_trung(P: np.ndarray) -> dict:
    """P (n_khung, V) posterior cua cua so 1 s; ung vien o khung giua."""
    k = min(len(P) - 1, int(HALF / DT))
    ent = -(P * np.log(P + 1e-9)).sum(1)
    L, R = P[max(0, k - 4):k].mean(0), P[k + 1:k + 5].mean(0)
    M = (L + R) / 2
    js = 0.5 * ((L * np.log((L + 1e-9) / (M + 1e-9))).sum() + (R * np.log((R + 1e-9) / (M + 1e-9))).sum())
    loc = slice(max(0, k - 2), k + 3)
    mx = P.max(1)
    return {"B_ent": float(ent[loc].mean() - np.median(ent)), "B_js": float(js), "B_conf_dip": float(np.median(mx) - mx[loc].min())}


class Ctc:
    def __init__(self, dev: str):
        import torch
        from transformers import Wav2Vec2ForCTC
        self.t, self.dev = torch, dev
        self.m = Wav2Vec2ForCTC.from_pretrained(MODEL).eval().to(dev)

    def cua_so(self, x: np.ndarray, t: int) -> np.ndarray:
        h = int(HALF * SR); c = int((t + 0.5) * DT * SR) + h
        s = np.pad(x, (h, h))[c - h:c + h]
        return ((s - s.mean()) / (s.std() + 1e-7)).astype(np.float32)

    def __call__(self, W: list) -> list:
        with self.t.no_grad():
            P = self.t.softmax(self.m(self.t.from_numpy(np.stack(W)).to(self.dev)).logits.float(), -1).cpu().numpy()
        return [dac_trung(p) for p in P]


def doc_wav(p: str) -> np.ndarray:
    import soundfile as sf
    x = sf.read(p, dtype="float32")[0]
    return x.mean(1) if x.ndim > 1 else x


def nap_F(nen: str, items: dict | None = None) -> dict:
    """44 cot natvi / naten tren p6 --p6-tron nen: cache k05 / k01 / cua m03; khong co thi tinh (n_jobs 1) vao cache m03."""
    for d in (K5.CD, K5.K01, CD):
        p = os.path.join(d, f"feat_{nen}_nat.pkl")
        if os.path.exists(p):
            return pickle.load(open(p, "rb"))
    items = items or C.items_nat()
    CB.P6_OV.clear(); CB.P6_OV["nat"] = pickle.load(open(os.path.join(C.OOF_DIR, f"fu_{nen}.pkl"), "rb"))
    F = CB.dac_trung_nat(CB.surprise_folds(items), 1, CB.V.file_feats)
    os.makedirs(CD, exist_ok=True)
    p = os.path.join(CD, f"feat_{nen}_nat.pkl")
    pickle.dump(F, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    return F


def trich(nens: list, dev: str, bs: int = 32) -> None:
    import torch
    torch.set_num_threads(1)
    os.makedirs(CD, exist_ok=True)
    items = C.items_nat()
    cache = pickle.load(open(CACHE, "rb")) if os.path.exists(CACHE) else {}
    keys = sorted({(i, int(t)) for n in nens for i, o in nap_F(n, items).items() for t, c in zip(o["t"], o["c"]) if c == 1} - set(cache))
    print(f"trich {nens}: {len(keys)} ung vien thieu (cache {len(cache)})", flush=True)
    E = Ctc(dev); t0 = time.time(); cur, W, kk = (None, None), [], []
    for n, (i, t) in enumerate(keys):
        if cur[0] != i:
            cur = (i, doc_wav(items[i]["wav"]))
        W.append(E.cua_so(cur[1], t)); kk.append((i, t))
        if len(W) == bs or n == len(keys) - 1:
            cache.update(zip(kk, E(W))); W, kk = [], []
        if n % 2000 == 0:
            print(n, f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(cache, open(CACHE + ".tmp", "wb")); os.replace(CACHE + ".tmp", CACHE)
    print(f"xong {len(keys)} trong {time.time() - t0:.0f}s -> {CACHE}", flush=True)


# ---------------------------------------------------------------- buoc 0
def _lr_oof(X, y, fold):
    from sklearn.linear_model import LogisticRegression
    p = np.zeros(len(y))
    for f in np.unique(fold):
        p[fold == f] = LogisticRegression(C=0.3, max_iter=2000).fit(X[fold != f], y[fold != f]).decision_function(X[fold == f])
    return p


def buoc0_so(rows: list, M: np.ndarray, nb: int = 300) -> dict:
    """rows: dict y / s / fold / person; M (n, k) cot moi. ΔAUC va Δ dai cao (am s >= p80 am) LR theo fold, bootstrap nguoi noi."""
    from sklearn.metrics import roc_auc_score as A
    y = np.array([r["y"] for r in rows]); s = np.array([r["s"] for r in rows]); fold = np.array([r["fold"] for r in rows])
    per = np.array([str(r["person"]) for r in rows])
    lg = K5._lg(s)
    Z = np.nan_to_num((M - np.nanmean(M, 0)) / (np.nanstd(M, 0) + 1e-9))
    p0, p1 = _lr_oof(lg[:, None], y, fold), _lr_oof(np.c_[lg, Z], y, fold)
    hi = s >= np.quantile(s[y == 0], 0.8)
    ups = np.unique(per); rng = np.random.default_rng(0); d, dh = [], []
    for _ in range(nb):
        b = np.concatenate([np.flatnonzero(per == u) for u in rng.choice(ups, len(ups))]); bh = b[hi[b]]
        d.append(A(y[b], p1[b]) - A(y[b], p0[b])); dh.append(A(y[bh], p1[bh]) - A(y[bh], p0[bh]))
    return dict(n=len(y), duong=int(y.sum()), am=int((1 - y).sum()), auc0=A(y, p0), auc1=A(y, p1), d=A(y, p1) - A(y, p0), se=float(np.std(d)),
                p=float(np.mean(np.array(d) > 0)), dh=A(y[hi], p1[hi]) - A(y[hi], p0[hi]), seh=float(np.std(dh)), ph=float(np.mean(np.array(dh) > 0)),
                rieng={c: A(y, M[:, j]) for j, c in enumerate(COLS)})


def dat0(R: dict) -> tuple[bool, str]:
    """CONG 0 (dat truoc trong m03_xoa_tinhieu.md §6): vi Δ dai cao >= +0,02 va P > 0,95; en Δ dai cao >= 0."""
    dk = [("vi Δ dai cao >= 0,02", R["vi"]["dh"] >= 0.02), ("vi P(Δ dai cao > 0) > 0,95", R["vi"]["ph"] > 0.95), ("en Δ dai cao >= 0", R["en"]["dh"] >= 0)]
    return all(b for _, b in dk), ", ".join(f"{a}: {'dat' if b else 'TRUOT'}" for a, b in dk)


JOBS1 = {
    "10_m03_xoa_tinhieu_a_f2": ("# ETA: 20\n# GPU: 0\n", "f2"),
    "10_m03_xoa_tinhieu_b_ext2": ("# ETA: 8\n# GPU: 3000\n# DEP: test -e experts/P4/dem/hang/xong/10_m03_xoa_tinhieu_a_f2.job\n", "ext2"),
    "10_m03_xoa_tinhieu_c_cong": ("# ETA: 60\n# GPU: 0\n# DEP: test -e experts/P4/dem/hang/xong/10_m03_xoa_tinhieu_b_ext2.job\n", "cong"),
}
JOB30 = """# ETA: 60
# GPU: 0
# m03_xoa_tinhieu chinh thuc (tu tao boi cong §8 DAT): ghep_thu @0,5 % 3 seed + bao_3_dong (b) / bao_3_dong_en (b1) -> N1111_M03_XOA_TINHIEU.md + CONTEXT
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash experts/P4/n1111/m03_xoa_tinhieu/chinh_thuc.sh
"""


def ghi_context(muc: str, tom: str, noi: str) -> None:
    subprocess.run([sys.executable, os.path.join(C.DEM, "ghi_context.py"), muc, tom], input=noi, text=True, cwd=BASE, check=False)


def ghi_job(ten: str, dau: str, buoc: str) -> None:
    open(os.path.join(CHO, ten + ".job"), "w").write(
        dau + f"# m03_xoa_tinhieu buoc {buoc} (tu tao)\nset -euo pipefail\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\n"
        f"export HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf\n"
        f"nice -n 19 .venv/bin/python -X utf8 -B experts/P4/n1111/m03_xoa_tinhieu/m03.py {buoc}\n")


def s0() -> None:
    import torch
    trich(["ft4v", "ft4vs1"], "cuda" if torch.cuda.is_available() else "cpu")
    items = C.items_nat(); F = nap_F("ft4v", items); cache = pickle.load(open(CACHE, "rb"))
    g = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    R, L = {}, [f"# N1111 M03_XOA_TINHIEU — entropy CTC âm vị (espeak, Apache-2.0) tại mối, cột HGB kênh xoá ({time.strftime('%d/%m %H:%M')}, tự ghi)", "",
                "Thiết kế + cổng đặt trước: `lanes/P4/nghien_cuu_1111/m03_xoa_tinhieu.md` §6–§8. Mô hình vi NC (wav2vec2-base-vietnamese-250h) chỉ dùng để đo ở đợt nghiên cứu.", "",
                "## Bước 0 — AUC mức ứng viên (nền ft4v; dương = ứng viên xoá y = 1, âm = ứng viên trên tệp thật; vi bỏ VSS; LR theo fold [logit s] → [+3 cột]; bootstrap người nói 300)", "",
                "| ngôn ngữ | n (dương / âm) | AUC riêng B_ent / B_js / B_conf_dip | AUC s → s+CTC | ΔAUC (SE, P>0) | Δ dải cao (SE, P>0) |", "|---|---|---|---|---|---|"]
    for lang in ("vi", "en"):
        rows, M = [], []
        for i, o in F.items():
            it = items[i]; m = it["meta"]
            if m.get("lang") != lang or (lang == "vi" and str(m.get("source")) == "vss"):
                continue
            P = np.asarray(g[i], np.float32)
            for t, c, y in zip(o["t"], o["c"], o["y"]):
                if c == 1 and (y == 1 or it["real"]):
                    rows.append(dict(y=int(y), s=float(P[min(int(t), len(P) - 1), 1]), fold=it["fold"], person=m.get("person")))
                    M.append([cache[(i, int(t))][k] for k in COLS])
        r = R[lang] = buoc0_so(rows, np.array(M, float))
        L.append(f"| {lang} | {r['n']} ({r['duong']} / {r['am']}) | " + " / ".join(f"{r['rieng'][k]:.3f}" for k in COLS)
                 + f" | {r['auc0']:.3f} → {r['auc1']:.3f} | {r['d']:+.4f} ({r['se']:.4f}, {r['p']:.2f}) | {r['dh']:+.4f} ({r['seh']:.4f}, {r['ph']:.2f}) |")
        print(L[-1], flush=True)
    L.append("\nĐối chiếu (mô hình NC, đợt nghiên cứu): vi ΔAUC +0,0067 (P 0,94), Δ dải cao +0,0404 (P 0,99); AUC riêng B_ent 0,659.\n")
    ok, s = dat0(R)
    L += [f"**Cổng 0: {'ĐẠT' if ok else 'TRƯỢT'}** — {s}", ""]
    if ok:
        for ten, (dau, b) in JOBS1.items():
            ghi_job(ten, dau, b)
        L.append("→ đã xếp `10_m03_xoa_tinhieu_a_f2` → `_b_ext2` → `_c_cong` (cổng §8).")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    if not ok:
        ghi_context("§34 m03_xoa_tinhieu cổng 0 TRƯỢT (tự ghi)", "entropy CTC espeak (Apache) ở kênh xoá: bước 0 trượt — xem N1111_M03_XOA_TINHIEU.md",
                    "\n".join(L[-8:]))
    print("\n".join(L[-4:]), flush=True)


# ---------------------------------------------------------------- cong §8
def them_cot(F: dict, cache: dict, items: dict, vi_only: bool) -> dict:
    out = {}
    for i, o in F.items():
        A = np.full((len(o["t"]), len(COLS)), np.nan, np.float32)
        if not (vi_only and items[i]["meta"].get("lang") != "vi"):
            for r, (t, c) in enumerate(zip(o["t"], o["c"])):
                if c == 1 and (i, int(t)) in cache:
                    A[r] = [cache[(i, int(t))][k] for k in COLS]
        out[i] = A
    return out


def chay(F: dict, extra: dict | None, fold: dict) -> dict:
    """OOF p HGB kenh xoa {id: (n_xoa,)} nhu cham_bo_moi.hoc_fold (can lop, 300 vong, lr 0,06)."""
    from sklearn.ensemble import HistGradientBoostingClassifier as HGB
    X = lambda i: np.hstack([F[i]["X"], extra[i]]) if extra is not None else F[i]["X"]  # noqa: E731
    out = {}
    for f in range(5):
        tr = [i for i in F if fold[i] != f]
        k = [F[i]["c"] == 1 for i in tr]
        m = HGB(max_iter=300, learning_rate=0.06, random_state=0, class_weight="balanced").fit(
            np.vstack([X(i)[kk] for i, kk in zip(tr, k)]), np.concatenate([F[i]["y"][kk] for i, kk in zip(tr, k)]))
        for i in F:
            if fold[i] == f:
                kk = F[i]["c"] == 1
                out[i] = m.predict_proba(X(i)[kk])[:, 1] if kk.any() else np.zeros(0)
    return out


def rtf(F: dict, items: dict) -> tuple[float, float, float]:
    """(cpu-s / ung vien, ung vien xoa / s tren tep that vi, RTF 1 luong) — CPU, process_time, 20 cua so."""
    import torch
    torch.set_num_threads(1)
    E = Ctc("cpu"); x = np.random.default_rng(0).standard_normal(SR * 3).astype(np.float32)
    E([E.cua_so(x, 50)])
    t0 = time.process_time()
    for _ in range(20):
        E([E.cua_so(x, 50)])
    per = (time.process_time() - t0) / 20
    that = [i for i in F if items[i]["real"] and items[i]["meta"].get("lang") == "vi"]
    rate = sum(int((F[i]["c"] == 1).sum()) for i in that) / max(sum(F[i]["T"] * C.DT for i in that), 1)
    return per, rate, per * rate


def dat_cong(R: dict, rtf1: float) -> tuple[bool, str, bool]:
    """CONG §8 (dat truoc; @0,5 % theo yeu cau 11/11 thay cho 0,4 %): bien the 'ctc' vs 'base' cung nen, 3 nen.
    1 tb Δ7b vi (b) @0,5 % >= +0,02 va > 0 o >= 2/3 nen; 2 tb Δ dai >= +0,015 va >= 10/15 o duong; 3 vu oan (b) +<= 1 moi nen;
    4 Δ7a vi >= -0,005 moi nen; 5 en: 'ctc' giu cho en neu tb Δ7b en (b1) >= +0,02, khong thi en dung 'ctc_vi' va can tb Δ >= -0,02; 6 RTF <= 0,03."""
    N = list(R)
    d5 = [R[n]["ctc"]["vi"][Q0]["7b"] - R[n]["base"]["vi"][Q0]["7b"] for n in N]
    dd = [R[n]["ctc"]["vi"][q]["7b"] - R[n]["base"]["vi"][q]["7b"] for n in N for q in QS]
    dfa = [R[n]["ctc"]["vi"][Q0]["fa"] - R[n]["base"]["vi"][Q0]["fa"] for n in N]
    d7a = [R[n]["ctc"]["vi"][Q0]["7a"] - R[n]["base"]["vi"][Q0]["7a"] for n in N]
    den = [R[n]["ctc"]["en"]["7b"] - R[n]["base"]["en"]["7b"] for n in N]
    denv = [R[n]["ctc_vi"]["en"]["7b"] - R[n]["base"]["en"]["7b"] for n in N]
    en_ctc = np.mean(den) >= 0.02
    dk = [("tb Δ7b@0,5 >= 0,02", np.mean(d5) >= 0.02), (">0 o >= 2/3 nen", sum(x > 0 for x in d5) >= 2),
          ("tb Δ dai >= 0,015", np.mean(dd) >= 0.015), (">= 10/15 o duong", sum(x > 0 for x in dd) >= 10),
          ("vu oan +<= 1", max(dfa) <= 1), ("Δ7a >= -0,005", min(d7a) >= -0.005),
          ("en", en_ctc or np.mean(denv) >= -0.02), ("RTF <= 0,03", rtf1 <= 0.03)]
    s = (f"Δ7b vi @0,5 {['%+.3f' % x for x in d5]} · tb dai {np.mean(dd):+.3f} ({sum(x > 0 for x in dd)}/15 duong) · Δvu oan {dfa} · "
         f"Δ7a {['%+.3f' % x for x in d7a]} · Δ7b en ctc {['%+.3f' % x for x in den]} / ctc_vi {['%+.3f' % x for x in denv]} · RTF {rtf1:.4f} · "
         + ", ".join(f"{a}: {'dat' if b else 'TRUOT'}" for a, b in dk))
    return all(b for _, b in dk), s, en_ctc


def cong() -> None:
    items = C.items_nat(); cache = pickle.load(open(CACHE, "rb"))
    L = ["", f"## Cổng §8 — 3 nền × {{base, ctc, ctc_vi}}, thước Ctx9 như k05 (vi (b) ngưỡng không VSS; en (b1)), @0,5 % + dải ({time.strftime('%d/%m %H:%M')})", "",
         "Đối chiếu chính thức @0,5 % (`CHINH_THUC_NS005.md`): vi (b) 7b 0,356 / 0,310 / 0,364; en (b1) 0,383 / 0,467 / 0,508 (vft4v / s1 / s2).", ""]
    R = {}
    for nen, ban in NEN.items():
        t0 = time.time()
        F = nap_F(nen, items); fold = {i: items[i]["fold"] for i in F}
        ref = pickle.load(open(os.path.join(C.OOF_DIR, f"{ban}.pkl"), "rb"))
        S = {"base": chay(F, None, fold), "ctc": chay(F, them_cot(F, cache, items, False), fold), "ctc_vi": chay(F, them_cot(F, cache, items, True), fold)}
        cols = {b: {i: K5.khung(F[i], S[b][i], 0.5) for i in F} for b in S}
        lech = max(float(np.abs(cols["base"][i] - np.asarray(ref[i], np.float32)[:F[i]["T"], 1]).max()) for i in F if i in ref)
        thieu = sum(int(np.isnan(them_cot({i: F[i]}, cache, items, False)[i][F[i]["c"] == 1, 0]).sum()) for i in F)
        tv, te = K5.Thuoc(f"gt_p4_{ban}_ns005", "v6natvi"), K5.Thuoc(f"gt_p4_{ban}_ns005", "v6naten")
        R[nen] = {}
        L += [f"### nền {nen} (cột ghép {ban}): tái lập base vs {ban} max |lệch| cột xoá {lech:.3g}; ứng viên xoá thiếu CTC {thieu}", "",
              "| biến thể | 7b vi (b) @0,2 / 0,5 / 0,75 / 1 / 2 % | 7a vi @0,5 | vu oan vi (b) @0,5 | 7b en (b1) @0,5 | 7a en | vu oan en thô / đã xử lý |", "|---|---|---|---|---|---|---|"]
        for b in ("base", "ctc", "ctc_vi"):
            tv.dat(cols[b]); te.dat(cols[b])
            r = R[nen][b] = {"vi": {q: tv.do(q, q) for q in QS}, "en": te.do(Q0, Q0)}
            v, e = r["vi"][Q0], r["en"]
            L.append(f"| {b} | " + " / ".join(f"{r['vi'][q]['7b']:.3f}" for q in QS) + f" | {v['7a']:.3f} | {v['fa']}/{v['n']} | {e['7b']:.3f} | {e['7a']:.3f} | {e['fa'] - e['fa_xl']} / {e['fa_xl']} |")
            print(L[-1], f"({time.time() - t0:.0f}s)", flush=True)
        L.append("")
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"{ban}.pkl"), "rb"))
        for b in ("ctc", "ctc_vi"):
            o = {}
            for i in F:
                P = np.asarray(g[i], np.float32).copy(); P[:, 1] = cols[b][i][:len(P)]; o[i] = P
            C.save_oof(f"{K}_{b}_{nen}", o)
        del tv, te
    per, rate, r1 = rtf(nap_F("ft4v", items), items)
    L += [f"RTF (CPU 1 luồng, process_time, máy đang tải {os.getloadavg()[0]:.0f}): {per:.3f} cpu-s / ứng viên × {rate:.3f} ứng viên xoá / s (tệp thật vi) = **{r1:.4f}**", ""]
    ok, s, en_ctc = dat_cong(R, r1)
    L += [f"**Cổng §8: {'ĐẠT' if ok else 'TRƯỢT'}** — {s}", ""]
    if ok:
        open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bien_en.txt"), "w").write("ctc" if en_ctc else "ctc_vi")
        open(os.path.join(CHO, "30_m03_xoa_tinhieu_chinhthuc.job"), "w").write(JOB30)
        L.append(f"→ đã xếp `30_m03_xoa_tinhieu_chinhthuc` (biến thể {'ctc' if en_ctc else 'ctc_vi'}).")
    open(MD, "a", encoding="utf-8").write("\n".join(L) + "\n")
    if not ok:
        ghi_context("§34 m03_xoa_tinhieu cổng §8 TRƯỢT (tự ghi)", "entropy CTC espeak ở kênh xoá, 3 seed @0,5 %: trượt — xem N1111_M03_XOA_TINHIEU.md", s)
    print("\n".join(L[-3:]), flush=True)


# ---------------------------------------------------------------- selftest
def selftest() -> None:
    V = 40
    P = np.full((49, V), 1e-3); P[:, 0] = 1; P /= P.sum(1, keepdims=True)
    o = dac_trung(P)
    assert abs(o["B_ent"]) < 1e-9 and o["B_js"] < 1e-9 and abs(o["B_conf_dip"]) < 1e-9, o
    Q = P.copy(); Q[23:28] = 1 / V                                       # giua cua so dan trai -> entropy tang, tin tut
    o = dac_trung(Q); assert o["B_ent"] > 1 and o["B_conf_dip"] > 0.5, o
    Q = P.copy(); Q[26:30] = np.roll(P[26:30], 5, 1)                     # trai / phai khac nhau -> JS > 0
    assert dac_trung(Q)["B_js"] > 0.3
    rng = np.random.default_rng(0)
    rows = [dict(y=int(j % 3 == 0), s=float(1 / (1 + np.exp(-rng.normal() - (j % 3 == 0)))), fold=j % 5, person=j % 40) for j in range(400)]
    M = np.array([[2 * r["y"] + rng.normal(), rng.normal(), rng.normal()] for r in rows])
    r = buoc0_so(rows, M, nb=20); assert r["d"] > 0 and r["dh"] > 0, r
    assert dat0({"vi": dict(dh=0.03, ph=0.99), "en": dict(dh=0.0)})[0] and not dat0({"vi": dict(dh=0.03, ph=0.9), "en": dict(dh=0.1)})[0]
    mk = lambda b7, fa=6: {"vi": {q: {"7b": b7, "7a": 0.7, "fa": fa} for q in QS}, "en": {"7b": 0.4}}  # noqa: E731
    R = {n: {"base": mk(0.30), "ctc": mk(0.33), "ctc_vi": mk(0.33)} for n in NEN}
    assert dat_cong(R, 0.02)[0] and not dat_cong(R, 0.05)[0]
    R["ft4v"]["ctc"] = mk(0.33, fa=8); assert not dat_cong(R, 0.02)[0]
    W = Ctc.cua_so(None, np.arange(SR * 2, dtype=np.float32), 0); assert len(W) == SR and abs(W.mean()) < 1e-4
    print("m03 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["selftest", "s0", "f2", "ext2", "cong"])
    a = ap.parse_args()
    if a.buoc == "f2":
        nap_F("ft4vs2"); print("f2 xong")
    elif a.buoc == "ext2":
        import torch
        trich(["ft4vs2"], "cuda" if torch.cuda.is_available() else "cpu")
    else:
        {"selftest": selftest, "s0": s0, "cong": cong}[a.buoc]()
