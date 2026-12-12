# -*- coding: utf-8 -*-
"""05/12 (thu P0 05/12 §2, §5): RTF tep ~300 s + tep ngan va RAM dinh THEO THANH PHAN cua ban 1.1
(= goi p4_ghep_xoa_v1 score.py, BO MEPD, 1 seed LoRA xoa: bo = ("mep", "w6_1")). Thuoc P0: «RTF CPU 4 nhan» (lanes/CHUNG.md dong 15).
KHONG sua score.py / h6i8_v1: chi goi + boc ham (nhan tang cho bo do RSS) + thay khung() bang ket qua hai dau FT-4v da do rieng.
Tang P0 (than XLS-R chung: hs0, 12 tang int8 dong -> FT-2 / z) do rieng de tach phan cua lane P4.
Moi lap: cho may yen (nhan trong affinity ban < 50 %, toi da 5 phut), ghi tai CPU nguoi khac tren cac nhan do trong luc do.
  python do_rtf.py tep --lg vi|en [--lap 3]   -> cache/n1205_rtf/tep_<lg>.json
  python do_rtf.py ngan [--n 10] [--lap 3]    -> cache/n1205_rtf/ngan.json   (n tep that vi + n en, 5-10 s, natvi / naten goc khong VSS)
  python do_rtf.py luoi [--giay 60] [--lap 3] -> cache/n1205_rtf/luoi.json   (luoi codec 4 gia thuyet: ma_tran_gpu chay tren CPU, khong sua luoi_gpu.py)
  python do_rtf.py bao                         -> experts/P4/dem/N1205_RTF_RAM.md"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import resource
import statistics as st
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402

OD = os.environ.get("RTF_OD") or os.path.join(C.P4, "cache", "n1205_rtf")
BO11 = ("mep", "w6_1")
LUONG = 4
TEP_VI = ("p4_dd_tepdai_vi", "p4ddv_that_yt_Ndzg_k4nRVQ_l00", os.path.join(KHO, "data/scrape/cao_dd_vi/wav/yt_Ndzg_k4nRVQ_l00.wav"))
P0_TANG = ("p0_hs0", "p0_dong_ft2_z")


# ================================================================ RSS + tai CPU
class Ram:
    def __init__(s):
        s.ps = os.sysconf("SC_PAGE_SIZE"); s.lab = "khac"; s.pk = {}; s.on = True
        threading.Thread(target=s._chay, daemon=True).start()

    def rss(s) -> int:
        return int(open("/proc/self/statm").read().split()[1]) * s.ps

    def _chay(s):
        while s.on:
            r, lab = s.rss(), s.lab
            if r > s.pk.get(lab, 0):
                s.pk[lab] = r
            time.sleep(0.01)


R_ = Ram()
GB = 1024 ** 3


def proc_stat(cores) -> dict:
    out = {}
    for ln in open("/proc/stat"):
        if ln.startswith("cpu") and ln[3].isdigit():
            f = ln.split(); c = int(f[0][3:])
            if c in cores:
                v = list(map(int, f[1:9])); out[c] = (sum(v), v[3] + v[4])
    return out


def ban(cores, giay: float = 3.0) -> float:
    a = proc_stat(cores); time.sleep(giay); b = proc_stat(cores)
    return float(np.mean([1 - (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1) for c in cores]))


def cho_yen(cores, tran: float = 0.5, toi_da: float = float(os.environ.get("RTF_CHO", 300))) -> dict:
    t0 = time.time(); b = ban(cores)
    while b >= tran and time.time() - t0 < toi_da:
        time.sleep(10); b = ban(cores)
    return {"ban_truoc": round(b, 3), "cho_s": round(time.time() - t0, 1), "yen": b < tran, "loadavg": os.getloadavg()[0]}


class DoTai:
    """CPU NGUOI KHAC tren cac nhan affinity trong khoang do = (ban tong - CPU cua tien trinh nay) / (wall x so nhan)."""
    def __init__(s, cores):
        s.cores = cores; s.a = proc_stat(cores); s.c0 = time.process_time(); s.t0 = time.perf_counter()

    def xong(s) -> dict:
        b = proc_stat(s.cores); hz = os.sysconf("SC_CLK_TCK"); wall = time.perf_counter() - s.t0
        ban_s = sum((b[c][0] - s.a[c][0]) - (b[c][1] - s.a[c][1]) for c in s.cores) / hz; minh = time.process_time() - s.c0
        return {"nguoi_khac_nhan": round(max(ban_s - minh, 0) / max(wall, 1e-9), 2), "minh_nhan": round(minh / max(wall, 1e-9), 2)}


# ================================================================ nap + kich thuoc thanh phan
def nbytes(o) -> int:
    import torch
    if isinstance(o, torch.Tensor):
        return o.numel() * o.element_size()
    if isinstance(o, (tuple, list)):
        return sum(nbytes(v) for v in o)
    if isinstance(o, dict):
        return sum(nbytes(v) for v in o.values())
    return 0


def kt(m) -> int:
    """byte trong state_dict (ca Linear int8 dong: _packed_params)."""
    import torch
    if isinstance(m, (list, tuple)):
        return sum(kt(v) for v in m)
    if isinstance(m, torch.nn.Module):
        return sum(nbytes(v) for v in m.state_dict().values())
    if hasattr(m, "layers") and hasattr(m, "tcn"):          # FTHead (khong phai nn.Module)
        return kt(m.layers) + kt(m.ln) + kt(m.proj) + kt(m.tcn)
    return 0


def nap() -> tuple:
    """-> (SC, S, R, thong tin nap: thoi gian, RSS tang dan, kich thuoc thanh phan)."""
    import torch
    torch.set_num_threads(LUONG)
    info = {"rss_import_gb": 0.0}
    t0 = time.time(); r0 = R_.rss()
    sys.path.insert(0, os.path.join(C.P4, "p4_ghep_xoa_v1"))
    import score as SC
    S = SC.S; info["rss_import_gb"] = R_.rss() / GB
    t1 = time.time(); S.xlsr(); info["rss_xlsr_fp32_gb"] = R_.rss() / GB
    S.dau_xlsr_int8(); info["rss_dau_xlsr_int8_gb"] = R_.rss() / GB
    R = SC.nap(5, "cpu"); info["rss_sau_nap_gb"] = R_.rss() / GB; info["nap_s"] = time.time() - t1; info["import_s"] = t1 - t0
    M, Mg, W = R["M"], R["Mg"], R["w2b"]
    for p in R["d"]["bg"] + R["d"]["w6"][:1]:
        W.dau(p)
    info["rss_sau_lora_gb"] = R_.rss() / GB
    m, _ = S.xlsr(); q, _ = S.dau_xlsr_int8()
    info["kt_gb"] = {k: v / GB for k, v in {
        "P0: XLS-R 12 tang fp32 (S.xlsr, giu trong lru_cache)": kt(m), "P0: dau XLS-R int8 -> hs0": kt(q),
        "P0: 12 tang int8 dong (z)": kt(M["dong"]), "P0: FT-2 int8": kt(M["H2"]),
        "P4: FT-4v dau ghep fp32 (Hh)": kt(M["Hh"]), "P4: FT-4v dau xoa int8 (Hq)": kt(M["Hq"]),
        "P4: whisper A1 x3 (TR3 ghep vi)": kt(M["a1"]), "P4: Zipformer TR x3 (TR3 ghep vi)": kt(Mg["zf"]),
        "P4: Zipformer a2z seed 0 (H6 xoa vi)": kt(M["zf"][:1]), "P4: Zipformer a2z seed 1-2 (KHONG dung)": kt(M["zf"][1:]),
        "P4: X1 (H6 xoa vi)": kt(M["x1"]), "P4: w2v-BERT 2.0 18 tang fp32 (than bg + LoRA xoa)": kt(W.m),
        "P4: LoRA + dau bg / W6B2 s0": sum(nbytes(W._nap[p][0]) + kt(W._nap[p][1]) for p in W._nap)}.items()}
    info["rss_tang_gb"] = R_.rss() / GB - r0 / GB
    return SC, S, R, info


# ================================================================ mot tep (do theo tang)
class Tang:
    def __init__(s, cores):
        s.T = {}; s.cores = cores

    def chay(s, lab, f, *a, **k):
        if R_.lab != "khac":                                   # long nhau: tang ngoai giu nhan
            return f(*a, **k)
        R_.lab = lab; r0 = R_.rss(); R_.pk[lab] = r0; t0 = time.perf_counter(); c0 = time.process_time()
        try:
            return f(*a, **k)
        finally:
            d = s.T.setdefault(lab, {"s": 0.0, "cpu_s": 0.0, "ram_them_gb": 0.0})
            d["s"] += time.perf_counter() - t0; d["cpu_s"] += time.process_time() - c0
            d["ram_them_gb"] = max(d["ram_them_gb"], (R_.pk.get(lab, r0) - r0) / GB); R_.lab = "khac"


def dong(S, x, H0, M):
    """= h6i8 dau_khung phan P0: 12 tang int8 dong -> FT-2 (tu hs[6]) + z (hs12 PCA64)."""
    import torch
    K = S.khuc(len(x)); f2, h12 = [], []
    with torch.no_grad():
        for (s0, a, b), h0 in zip(K, H0):
            h = h0.float()
            for li, layer in enumerate(M["dong"]):
                if li == 6:
                    h6 = h
                o = layer(h); h = o[0] if isinstance(o, tuple) else o
            f2.append(M["H2"].chunk_probs(h6)[a:b]); h12.append(h[0].numpy()[a:b])
    h12 = np.concatenate(h12).astype(np.float32)
    return S.HT.FTHead.smooth_cols(np.concatenate(f2)), S.f16((h12 - np.median(h12, axis=0, keepdims=True)) @ M["W"])


def dau(S, x, H0, Hd):
    import torch
    K = S.khuc(len(x)); acc = []
    with torch.no_grad():
        for (s0, a, b), h0 in zip(K, H0):
            acc.append(Hd.chunk_probs(h0.float())[a:b])
    return S.HT.FTHead.smooth_cols(np.concatenate(acc))


def mot_tep(SC, S, R, x, fu, lang, cores, kiem: bool = False) -> dict:
    """mot lan cham ban 1.1 theo tang. kiem -> them: (a) chay score.py doc lap (khong thay khung) va so dau ra; (b) hai dau FT-4v o 4 luong + |Δ|."""
    import torch
    M, W = R["M"], R["w2b"]; tg = Tang(cores); dt = DoTai(cores)
    goc = {k: getattr(S, k) for k in ("verify", "cot_ghep", "cot_xoa", "tv_x1", "tv_zf")}; ll0 = W.logit_lora; kh0 = SC.khung
    nhan = {"verify": "p4_verify", "cot_ghep": "p4_tr3_hoac_W_en", "cot_xoa": "p4_h6_xoa", "tv_x1": "p4_h6_xoa", "tv_zf": "p4_h6_xoa"}
    nt = torch.get_num_threads(); torch.set_num_threads(1)                     # nen + hai dau: 1 luong nhu score.py (int8 dong theo so luong)
    try:
        H0 = tg.chay("p0_hs0", S.hs0_khuc, x, {})
        ft2, z = tg.chay("p0_dong_ft2_z", dong, S, x, H0, M)
        h = tg.chay("p4_ft4v_ghep_fp32", dau, S, x, H0, M["Hh"])
        q = tg.chay("p4_ft4v_xoa_int8", dau, S, x, H0, M["Hq"])
    finally:
        torch.set_num_threads(nt)
    for k, f in goc.items():
        setattr(S, k, (lambda f, lab: lambda *a, **kw: tg.chay(lab, f, *a, **kw))(f, nhan[k]))
    W.logit_lora = lambda x_, ts, paths, g, *a, **kw: tg.chay("p4_lora_bg" if g is SC.BG else "p4_lora_w6b2_s0", ll0, x_, ts, paths, g, *a, **kw)
    SC.khung = lambda *a, **kw: {"ft4h": h, "ft4q": q}
    ti = {}; t_sf = time.perf_counter()
    try:
        out = SC.score_file(x, {"fuse1": fu, "lang": lang, "ft2": ft2, "z": z}, 5, "cpu", trung_gian=ti, bo=BO11)
    finally:
        for k, f in goc.items():
            setattr(S, k, f)
        W.logit_lora = ll0; SC.khung = kh0
    t_sf = time.perf_counter() - t_sf
    tg.T["p4_khac"] = {"s": t_sf - sum(v["s"] for k, v in tg.T.items() if k.startswith("p4_") and not k.startswith("p4_ft4v")), "cpu_s": float("nan"), "ram_them_gb": float("nan")}
    res = {"tang": tg.T, "tai": dt.xong(), "giay_score": ti.get("giay"), "dinh_ghep": int(len(SC.P.dinh(ti["verify0"]))),
           "dinh_xoa": int(len(SC.P.dinh_x(ti["verify1"])))}
    if kiem:
        r1 = SC.score_file(x, {"fuse1": fu, "lang": lang}, 5, "cpu", bo=BO11)          # doc lap (khung that) -> phai trung
        res["kiem_doc_lap_max_delta"] = {k: float(np.abs(out[k] - r1[k]).max()) for k in out}
        torch.set_num_threads(LUONG)
        try:
            t0 = time.perf_counter(); h4 = dau(S, x, H0, M["Hh"]); t1 = time.perf_counter(); q4 = dau(S, x, H0, M["Hq"]); t2 = time.perf_counter()
        finally:
            torch.set_num_threads(nt)
        res["dau_4_luong"] = {"ghep_fp32_s": t1 - t0, "xoa_int8_s": t2 - t1,
                              "ghep_max_delta": float(np.abs(h4 - h).max()), "xoa_max_delta": float(np.abs(q4 - q).max()),
                              "ghep_max_delta_dinh": float(np.abs(h4 - h)[h.max(1) > 0.05].max()) if (h.max(1) > 0.05).any() else 0.0,
                              "xoa_max_delta_dinh": float(np.abs(q4 - q)[q.max(1) > 0.05].max()) if (q.max(1) > 0.05).any() else 0.0}
    return res


# ================================================================ lenh
def tep_dai(lg: str) -> tuple:
    """vi: tep 302 s cua do 04/12 (rtf_tang); en: tep p4_tepdai_dev_en gan 300 s nhat (= tt.tep_bo, viet lai de khong import 'score' cua h6i8)."""
    if lg == "vi":
        return TEP_VI
    from v6.boundary import detect as D
    bo = "p4_tepdai_dev_en"; f1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))
    recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))
    tb = {r["id"]: (os.path.normpath(os.path.join(D.V4, r["wav"])), r["kind"]) for r in recs if not r["meta"].get("lockbox") and r["id"] in f1}
    d, i = min((abs(len(f1[i]) * 0.02 - 300), i) for i in tb)
    return bo, i, tb[i][0]


def cmd_tep(a) -> None:
    import torch
    cores = sorted(os.sched_getaffinity(0)); SC, S, R, info = nap()
    bo, i, w = tep_dai(a.lg); f1 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))[i]
    x = S.doc_wav(w); am = S.n_frames(len(x)) * SC.DT
    print(f"tep {i} ({bo}) {am:.1f} s; nhan {cores}; nap {info['nap_s']:.0f} s, RSS sau nap {info['rss_sau_lora_gb']:.2f} GB", flush=True)
    lap = []
    for k in range(a.lap):
        y = cho_yen(cores); r = mot_tep(SC, S, R, x, f1, a.lg, cores, kiem=(k == 0)); r["yen"] = y; lap.append(r)
        tong = sum(v["s"] for v in r["tang"].values())
        print(f"lap {k}: {tong:.0f} s (RTF {tong / am:.3f}); yen {y}; tai {r['tai']}; " +
              ", ".join(f"{t} {v['s']:.1f}" for t, v in r["tang"].items()), flush=True)
    out = {"tep": i, "bo": bo, "am_s": am, "nhan": cores, "luong": LUONG, "torch": torch.__version__, "nap": info, "lap": lap,
           "ru_maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB}
    os.makedirs(OD, exist_ok=True); json.dump(out, open(os.path.join(OD, f"tep_{a.lg}.json"), "w"), indent=1, default=float)
    print(f"-> {OD}/tep_{a.lg}.json; ru_maxrss {out['ru_maxrss_gb']:.2f} GB", flush=True)


def ds_ngan(n: int) -> list:
    it = C.items_nat(); f = C.fuse1(); out = []
    for st_, lg in (("v6natvi", "vi"), ("v6naten", "en")):
        L = sorted(i for i, v in it.items() if v["set"] == st_ and v.get("real") and v.get("cfg") == "goc" and str(v["meta"].get("source")) != "vss"
                   and v.get("wav") and i in f and 5.0 <= len(f[i]) * 0.02 <= 10.0)
        rng = np.random.default_rng(20261205); out += [(str(i), lg, it[str(i)]["wav"], f[str(i)]) for i in sorted(rng.choice(L, n, replace=False))]
    return out


def cmd_ngan(a) -> None:
    cores = sorted(os.sched_getaffinity(0)); SC, S, R, info = nap(); D = ds_ngan(a.n)
    i, lg, w, fu = D[0]; mot_tep(SC, S, R, S.doc_wav(w), fu, lg, cores)                  # khoi dong (khong tinh)
    X = [(i, lg, S.doc_wav(w), fu) for i, lg, w, fu in D]; lap = []
    for k in range(a.lap):
        y = cho_yen(cores); rr = []
        for i, lg, x, fu in X:
            r = mot_tep(SC, S, R, x, fu, lg, cores, kiem=(k == 0)); r.update(id=i, lg=lg, am_s=S.n_frames(len(x)) * SC.DT); rr.append(r)
        am = sum(r["am_s"] for r in rr); tong = sum(sum(v["s"] for v in r["tang"].values()) for r in rr)
        print(f"lap {k}: {len(rr)} tep {am:.0f} s am, {tong:.0f} s (RTF gop {tong / am:.3f}); yen {y}", flush=True); lap.append({"yen": y, "tep": rr})
    out = {"nhan": cores, "luong": LUONG, "nap": info, "lap": lap, "ru_maxrss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB}
    os.makedirs(OD, exist_ok=True); json.dump(out, open(os.path.join(OD, "ngan.json"), "w"), indent=1, default=float)
    print(f"-> {OD}/ngan.json", flush=True)


def cmd_luoi(a) -> None:
    import torch
    torch.set_num_threads(LUONG)
    sys.path.insert(0, os.path.join(C.P4, "n1205", "luoi_codec"))
    import luoi as L
    import luoi_gpu as LG                                                          # chi import (khong sua; 91_lc_* dang dung)
    import soundfile as sf
    cores = sorted(os.sched_getaffinity(0)); x, sr = sf.read(TEP_VI[2], dtype="float64"); x = x[: int(a.giay * sr)]; lap = []
    for k in range(a.lap):
        y = cho_yen(cores); dt = DoTai(cores); r = {}
        for rate, N in LG.H:
            t0 = time.perf_counter(); xu = L.len_tan(x, rate); t1 = time.perf_counter()
            q = LG.ma_tran_gpu(xu, rate, N, dev="cpu", lo=8192); t2 = time.perf_counter(); L.z_cat(q); t3 = time.perf_counter()
            r[f"{rate}/{N}"] = {"len_tan_s": t1 - t0, "ma_tran_s": t2 - t1, "z_cat_s": t3 - t2}
        lap.append({"yen": y, "tai": dt.xong(), "gia_thuyet": r})
        tong = sum(sum(v.values()) for v in r.values())
        print(f"lap {k}: {tong:.1f} s cho {a.giay:.0f} s am (RTF {tong / a.giay:.3f}); yen {y}; " + ", ".join(f"{h} {sum(v.values()):.1f}" for h, v in r.items()), flush=True)
    os.makedirs(OD, exist_ok=True); json.dump({"giay": a.giay, "nhan": cores, "luong": LUONG, "lap": lap}, open(os.path.join(OD, "luoi.json"), "w"), indent=1)


# ================================================================ bao cao
def med(L):
    L = [v for v in L if v == v]
    return st.median(L) if L else float("nan")


TEN = {"p0_hs0": "P0 · hs[0] thân XLS-R int8", "p0_dong_ft2_z": "P0 · 12 tầng int8 động → FT-2 + z",
       "p4_ft4v_ghep_fp32": "P4 · FT-4v đầu GHÉP fp32 (12 tầng)", "p4_ft4v_xoa_int8": "P4 · FT-4v đầu XOÁ int8 (12 tầng)",
       "p4_verify": "P4 · verify (ridge)", "p4_tr3_hoac_W_en": "P4 · TR3 ghép vi (whisper A1 ×3 + Zipformer TR ×3) / W en",
       "p4_lora_bg": "P4 · LoRA bg (w2v-BERT, đoạn 3 s quanh đỉnh)", "p4_h6_xoa": "P4 · H6 xoá vi (a2z s0 + X1) / X0 en",
       "p4_lora_w6b2_s0": "P4 · LoRA xoá W6B2 seed 0 (w2v-BERT, đoạn 6 s)", "p4_khac": "P4 · còn lại (gộp, đỉnh, chép)"}


def bang_tep(J: dict) -> tuple:
    am = J["am_s"]; T = {}
    for lap in J["lap"]:
        for k, v in lap["tang"].items():
            T.setdefault(k, {"s": [], "cpu": [], "ram": []}); T[k]["s"].append(v["s"]); T[k]["cpu"].append(v["cpu_s"]); T[k]["ram"].append(v["ram_them_gb"])
    rows = []; p0 = p4 = 0.0
    for k in TEN:
        if k not in T:
            continue
        s_ = med(T[k]["s"]); rows.append((k, s_, s_ / am, med(T[k]["cpu"]) / am, max([r for r in T[k]["ram"] if r == r] or [float("nan")])))
        if k.startswith("p0_"):
            p0 += s_
        else:
            p4 += s_
    return rows, p0 / am, p4 / am


def viet(od: str, md: str) -> None:
    L = ["# N1205 — RTF và RAM theo thành phần của bản 1.1 (bỏ MEPD, 1 seed LoRA xoá) — CPU 4 nhân\n",
         "Thước P0: «RTF CPU 4 nhân» (`lanes/CHUNG.md` dòng 15; cả hệ thống ≤ 0,6, lane P4 ≤ 0,06 theo thư 04/12 — P0 chưa chốt), RAM cả hệ thống ≤ 8 GB.",
         "Đo bằng `experts/P4/n1205/rtf/do_rtf.py` (gọi `p4_ghep_xoa_v1/score.py` KHÔNG sửa, `bo=(\"mep\", \"w6_1\")`; thay `khung()` bằng hai đầu FT-4v đo riêng),",
         "máy gpu156 (Xeon Silver 4210, AVX-512 VNNI), torch 4 luồng, ghim 4 nhân; thân XLS-R + hai đầu FT-4v + verify chạy 1 luồng như `score.py`",
         "(int8 động đổi kết quả theo số luồng). Mỗi số = trung vị 3 lần; trước mỗi lần chờ máy yên (nhân < 50 %, tối đa 15 phút — RTF_CHO=900).",
         "«P0 ·» = thân chung P0 sẽ đưa qua `ctx` (không tính vào lane); «P4 ·» = phần lane P4. RAM «thêm» = RSS đỉnh trong tầng trừ RSS lúc vào tầng.\n"]
    for lg in ("vi", "en"):
        p = os.path.join(od, f"tep_{lg}.json")
        if not os.path.exists(p):
            L.append(f"## Tệp dài {lg}: CHƯA ĐO\n"); continue
        J = json.load(open(p)); rows, p0, p4 = bang_tep(J); l0 = J["lap"][0]
        L.append(f"## Tệp dài {lg}: `{J['tep']}` ({J['am_s']:.0f} s, bộ `{J['bo']}`)\n")
        L.append("| thành phần | giây | RTF (wall) | RTF CPU | RAM thêm (GB) |\n|---|---|---|---|---|")
        for k, s_, r, rc, ram in rows:
            L.append(f"| {TEN[k]} | {s_:.1f} | {r:.4f} | {rc:.4f} | {ram:.2f} |")
        L.append(f"| **lane P4 (P0 đưa hs0 / FT-2 / z qua ctx)** | | **{p4:.3f}** | | |")
        L.append(f"| **tự chạy cả thân (không ctx)** | | **{p0 + p4:.3f}** | | |\n")
        tai = [l["tai"] for l in J["lap"]]; yen = [l["yen"] for l in J["lap"]]
        L.append(f"Tải trong lúc đo (CPU người khác trên 4 nhân, theo lần): {[t['nguoi_khac_nhan'] for t in tai]}; máy yên trước lần đo: {[y['yen'] for y in yen]}. "
                 f"Đỉnh: ghép {l0['dinh_ghep']}, xoá {l0['dinh_xoa']}. Kiểm đường ctx = score.py tự chạy: max |Δ| {l0.get('kiem_doc_lap_max_delta')}.")
        d4 = l0.get("dau_4_luong")
        if d4:
            g1 = med([l["tang"]["p4_ft4v_ghep_fp32"]["s"] for l in J["lap"]]); x1 = med([l["tang"]["p4_ft4v_xoa_int8"]["s"] for l in J["lap"]])
            L.append(f"Hai đầu FT-4v ở **4 luồng** (1 lần): ghép {d4['ghep_fp32_s']:.1f} s (1 luồng {g1:.1f}), xoá {d4['xoa_int8_s']:.1f} s (1 luồng {x1:.1f}); "
                     f"max |Δ| so 1 luồng: ghép {d4['ghep_max_delta']:.2e} (khung có p > 0,05: {d4['ghep_max_delta_dinh']:.2e}), xoá {d4['xoa_max_delta']:.2e} ({d4['xoa_max_delta_dinh']:.2e}).")
        n = J["nap"]
        L.append(f"Nạp mô hình {n['nap_s']:.0f} s; RSS: sau import {n['rss_import_gb']:.2f} GB → + XLS-R fp32 {n['rss_xlsr_fp32_gb']:.2f} → + đầu int8 {n['rss_dau_xlsr_int8_gb']:.2f} → "
                 f"sau nạp đủ {n['rss_sau_nap_gb']:.2f} → + LoRA {n['rss_sau_lora_gb']:.2f} GB; **RAM đỉnh tiến trình (ru_maxrss) {J['ru_maxrss_gb']:.2f} GB**.\n")
    p = os.path.join(od, "ngan.json")
    if os.path.exists(p):
        J = json.load(open(p)); L.append("## Tệp ngắn (5–10 s, tệp thật natvi / naten gốc, không VSS)\n")
        for lg in ("vi", "en"):
            gop, tb, T = [], [], {}
            for lap in J["lap"]:
                rr = [r for r in lap["tep"] if r["lg"] == lg]; am = sum(r["am_s"] for r in rr)
                gop.append(sum(sum(v["s"] for k, v in r["tang"].items() if k.startswith("p4_")) for r in rr) / am)
                tb.append(np.mean([sum(v["s"] for v in r["tang"].values()) / r["am_s"] for r in rr]))
                for r in rr:
                    for k, v in r["tang"].items():
                        T.setdefault(k, [0.0] * len(J["lap"]))[J["lap"].index(lap)] += v["s"] / am
            L.append(f"**{lg}** ({len(rr)} tệp, {am:.0f} s âm): lane P4 RTF gộp {med(gop):.3f}; tự chạy cả thân, TB theo tệp {med(tb):.3f}.\n")
            L.append("| thành phần | RTF |\n|---|---|")
            for k in TEN:
                if k in T:
                    L.append(f"| {TEN[k]} | {med(T[k]):.4f} |")
            L.append("")
        dl = [r.get("kiem_doc_lap_max_delta") for r in J["lap"][0]["tep"]]
        L.append(f"Kiểm đường ctx = score.py tự chạy (lần 0, mọi tệp): max |Δ| ghép {max(d['ghep'] for d in dl):.2e}, xoá {max(d['xoa'] for d in dl):.2e}. "
                 f"RAM đỉnh tiến trình {J['ru_maxrss_gb']:.2f} GB.\n")
    p = os.path.join(od, "tep_vi.json")
    if os.path.exists(p):
        n = json.load(open(p))["nap"]
        L.append("## RAM mô hình theo thành phần (byte trong state_dict, fp32 / int8)\n\n| thành phần | GB |\n|---|---|")
        for k, v in n["kt_gb"].items():
            L.append(f"| {k} | {v:.2f} |")
        p4 = sum(v for k, v in n["kt_gb"].items() if k.startswith("P4") and "KHONG" not in k)
        L.append(f"| **P4 cần (bỏ a2z seed 1-2 không dùng)** | **{p4:.2f}** |\n")
    p = os.path.join(od, "luoi.json")
    if os.path.exists(p):
        J = json.load(open(p)); g = J["giay"]; H = J["lap"][0]["gia_thuyet"].keys()
        L.append(f"## Lưới codec (MULCQG) trên CPU 4 luồng — {g:.0f} s đầu tệp vi 302 s, `ma_tran_gpu(dev=\"cpu\")` (mã GPU chạy CPU, không sửa)\n")
        L.append("| giả thuyết | resample s | ma trận s | z_cat s | RTF |\n|---|---|---|---|---|")
        tong = 0.0
        for h in H:
            v = {k: med([l["gia_thuyet"][h][k] for l in J["lap"]]) for k in ("len_tan_s", "ma_tran_s", "z_cat_s")}; t = sum(v.values()); tong += t
            L.append(f"| {h} | {v['len_tan_s']:.2f} | {v['ma_tran_s']:.2f} | {v['z_cat_s']:.2f} | {t / g:.4f} |")
        L.append(f"| **4 giả thuyết** | | | | **{tong / g:.3f}** |\n")
        L.append(f"Tải người khác: {[l['tai']['nguoi_khac_nhan'] for l in J['lap']]}. GPU (đo 05/12, `luoi_gpu.py kiem`): RTF 0,056 cho 4 giả thuyết (gồm resample + z_cat CPU).\n")
    db = os.path.join(HERE, "DON_BAY.md")
    if os.path.exists(db):
        L.append(open(db, encoding="utf-8").read())
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"-> {md}")


def cmd_bao(a) -> None:
    viet(OD, os.path.join(C.P4, "dem", "N1205_RTF_RAM.md"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("tep"); p.add_argument("--lg", default="vi"); p.add_argument("--lap", type=int, default=3)
    p = sp.add_parser("ngan"); p.add_argument("--n", type=int, default=10); p.add_argument("--lap", type=int, default=3)
    p = sp.add_parser("luoi"); p.add_argument("--giay", type=float, default=60.0); p.add_argument("--lap", type=int, default=3)
    sp.add_parser("bao")
    a = ap.parse_args(); {"tep": cmd_tep, "ngan": cmd_ngan, "luoi": cmd_luoi, "bao": cmd_bao}[a.cmd](a)
