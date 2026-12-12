# -*- coding: utf-8 -*-
"""P4 p4_ghep_xoa_v1 1.2.0 — score.py: wav -> {"ghep": (T,), "xoa": (T,)} float32, khung 20 ms (hop dong lanes/CHUNG.md §4).

ctx (nhu experts/P4/h6i8_v1/score.py):
  "fuse1" (T, 6) BAT BUOC — diem khung he thong P0 (ghep, xoa, khu on, doi giong, doan ghep, giong may);
  "lang"  "vi" / "en" BAT BUOC — gop muon theo ngon ngu (khac -> chi verify + MEPD);
  "hidden_states" / "hs0_khuc" (tuy chon) — hs[0] cua than XLS-R int8 chung (thieu -> tu tinh).
Chuoi (README goi §2; moi buoc chep dung ham da kiem phat lai OOF):
  nen h6i8_v1: hs[0] -> FT-4v / FT-2 -> fuse1' -> verify_v1  => v0 (ghep), v1 (xoa)
  COT 0 GHEP: vi  TR3 = gop(v0, dinh, 0,5 z(whisper A1 x3) + 0,5 z(Zipformer TR x3))            (thuc_te/tt.py + h6i8 cot_ghep)
                  + bg: cot0_moi(v0, TR3, 0,5 z(bg))                                              (ket_hop/kh.py cot0_moi)
              en  W   = h6i8 cot_ghep en; + bg: gop(W, dinh(W), 0,5 z(bg), cong 0,1)                  (ghep_en/ge.py nat)
              + MEPD _d24 tai moi dinh: P(khong) < 0,5 -> dinh phu 0,5 p o lech argmax                   (ket_hop/kh.py mep)
  COT 1 XOA:  vi  gop(v1, dinh_x(v1), nanmean z(a2z, x1x, x1g, ft), cong 0)                            (thuc_te/ft.py ftbe)
              en  X0 = h6i8 cot_xoa en; gop(X0, dinh_x(X0), z(ft), cong 0)
              ft = TB logit 3 seed LoRA w2v-BERT 2.0 doan 6 s '_w6b2' tai dinh
LoRA bg / W6B2 cham tren DOAN QUANH DINH (bg 3,015 s, W6B2 6,015 s; dinh o giua doan). Luc hoc / OOF tam lech ngau nhien
(bg U[1, 2] s, W6B2 U[3 +- 0,75] s, co dinh theo hang) -> diem san pham KHONG trung bit OOF o hai cot LoRA (README §4).
MEPD: w2v-BERT ca tep (khuc 30 s chong 4 s khi tep dai hon 30 s; OOF trich ca tep).
fold 5 = trong so hoc toan bo du lieu (weights/ cua goi + h6i8_v1/weights); fold k 0-4 = mo hinh fold k trong cache kho (CHI de kiem khop;
MEPD khong co mo hinh fold -> dung ban cuoi).
Mo hinh nen HF (P0 tu tai): facebook/w2v-bert-2.0 @ da985ba (HF_HOME); XLS-R 12 tang: h6i8_v1/lay_xlsr12.py.
1.2.0 (11/12, CONTEXT #589a): + LUOI KHUNG CODEC (luoi.py, khong mo hinh, chay TRUOC khi nap mo hinh): MULCQG cong vao cot xoa vi tai dinh xoa
(z doi pha 4 gia thuyet, Z0 theo fold, bo neu cot ghep P4 truoc MEPD +-0,5 s >= nguong ghep vi); su kien LEN (vi LEN7V-R1 / en LEN2) tinh o day,
DONG them SAU giai ma qua luoi.len_dong (P0 goi; README §6). ctx["luoi"] = luoi.truoc(...) da tinh (tuy chon) -> khong tinh lai.
Cat RAM (khong doi diem): khong nap a2z seed 1-2 (bo "tr" khoi BO), bo XLS-R fp32 12 tang khoi lru_cache sau khi dung dau int8 + nap.
Ban 1.1 giu o score_v11.py.
W45 (12/12, CONTEXT #592): cot ghep vi cong g = G_VI = 0 (bo "w4" -> 0,1 = 1.2.0); out["g6"] = G6 day (logit, vi; bo "g6" -> khong tinh) cho
luoi.mk1 sau len_dong; A1R = weights/a1r_<nen>.pkl hoc tren bound W4 (cu: a1r_<nen>_w6b2m3.pkl).
  python experts/P4/p4_ghep_xoa_v1/score.py <wav> --lang vi --id <id kho de lay fuse1>     python .../score.py selftest"""
from __future__ import annotations

import functools
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WD = os.path.join(HERE, "weights")
KHO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
CACHE = os.path.join(KHO, "experts", "P4", "cache")
REPO, REV = "facebook/w2v-bert-2.0", "da985ba0987f70aaeb84a80f2851cfac8c697a7b"
HUB = os.path.join(os.environ["HF_HOME"], "hub") if os.environ.get("HF_HOME") else None   # chot LUC IMPORT: v6.common.setup_env ghi de HF_HOME
SR, DT, HW = 16000, 0.02, 25
LAM, G_CONG = 0.5, 0.1                              # thanh_vien.LAM; cong G1
G_VI = 0.0                                          # 1.2.0 W45 (CONTEXT #589/#592): W4 = cong gop muon cot ghep VI g = 0 (TR3 + bg); en giu G_CONG
HOP_G6 = 2 * 16000                                  # G6 day = ssl_ft8.day FT8_HOP=2
ALPHA, PMIN, DMIN = 0.5, 0.5, 3                     # mep_ghep/doi.py (dat truoc)
LORA = ("self_attn.linear_q", "self_attn.linear_k", "self_attn.linear_v", "self_attn.linear_out",
        "ffn1.intermediate_dense", "ffn1.output_dense", "ffn2.intermediate_dense", "ffn2.output_dense")
# (K tang dong bang, so khung doan FR, do dai doan L mau, tam doan s): ssl_ft (bg) / ssl_ft8 FT8_DOAN=6 (W6B2)
BG = dict(K=12, FR=150, L=48240, TAM=1.5)
W6 = dict(K=6, FR=300, L=400 + (2 * 300 - 1) * 160, TAM=3.0)
MEP_L, MEP_KHUC, MEP_CHONG = (6, 10, 14, 18), 30.0, 4.0


def _nap_mod(ten: str, p: str):
    sp = importlib.util.spec_from_file_location(ten, p); m = importlib.util.module_from_spec(sp); sys.modules[ten] = m; sp.loader.exec_module(m)
    return m


S = _nap_mod("p4_h6i8_score", os.path.join(KHO, "experts", "P4", "h6i8_v1", "score.py"))   # nen + verify + thanh vien (khong sua)
P = S.P
LU = _nap_mod("p4_ghep_xoa_luoi", os.path.join(HERE, "luoi.py"))                         # luoi codec MULCQG + LEN (1.2.0)


# ================================================================ ham thuan
def off(dmax: int = 24) -> list:
    return [d for d in range(-dmax, dmax + 1) if abs(d) >= DMIN]


def doan(x: np.ndarray, s0: int, L: int) -> np.ndarray:
    c = x[s0:s0 + L]
    return np.pad(c, (0, L - len(c))) if len(c) < L else c


def vi_tri(t: int, n: int, g: dict) -> tuple:
    """(s0 mau, p khung tam trong doan) cho dinh khung t: tam = (t + 0,5) * 20 ms (= ssl_lon.tam), dinh o giua doan (ham thuan)."""
    c = int((t + 0.5) * DT * SR); s0 = int(np.clip(c - g["TAM"] * SR, 0, max(n - g["L"], 0)))
    return s0, min(int((c - s0) / 320), g["FR"] - 1)


def cot0_moi(c0: np.ndarray, cu: np.ndarray, w: dict, c: list, g: float = G_CONG) -> np.ndarray:
    """= ket_hop/kh.py cot0_moi: tai dinh(c0) p = sigma(lg cu + 0,5 z(bg)); dinh c0 < 0,1, cu == c0 (TR3 khong doi) hay thieu bg -> giu c0."""
    c0 = np.asarray(c0, np.float32); cu = np.asarray(cu, np.float32); D = P.dinh(c0); add = np.full(len(D), np.nan)
    for j, t in enumerate(D):
        if c0[t] < g or cu[t] == c0[t] or int(t) not in w or np.isnan(w[int(t)]):
            continue
        add[j] = P.lg_x(np.array([cu[t]]))[0] - P.lg_x(np.array([c0[t]]))[0] + LAM * S.zs(w[int(t)], c)
    return S.gop(c0, D, add, g)


def tr3(v0: np.ndarray, x: np.ndarray, lang: str, Mg: dict, g: float) -> np.ndarray:
    """h6i8 cot_ghep voi cong g (vi W4: g = 0 -> gop tai MOI dinh; = n1211/wg/w4tt.py cot)."""
    g0 = S.G_CONG; S.G_CONG = g
    try:
        return S.f16(S.cot_ghep(v0, x, lang, Mg))
    finally:
        S.G_CONG = g0


def mep_ap(c0: np.ndarray, Pm: dict, OFF: list) -> np.ndarray:
    """= ket_hop/kh.py mep: Pm {dinh: (1 + len(OFF),) softmax}; P(khong) < PMIN -> dinh phu ALPHA * c0[t] o t + lech argmax (+-1 khung * 0,7)."""
    c0 = np.asarray(c0, np.float32); nc = c0.copy(); T = len(c0)
    for t in P.dinh(c0):
        p = Pm.get(int(t))
        if p is None or p[0] >= PMIN:
            continue
        q = int(t) + OFF[int(np.argmax(p[1:]))]; v0 = ALPHA * c0[t]
        for d, f in ((0, 1.0), (-1, .7), (1, .7)):
            if 0 <= q + d < T and abs(q + d - t) > 1:
                nc[q + d] = max(nc[q + d], f * v0)
    return nc


def gop_xoa(c1: np.ndarray, D, Z: np.ndarray) -> np.ndarray:
    """nanmean cac z thanh vien tai dinh, lam 1, cong 0 (= ft.ftbe / h6i8 cot_xoa vi)."""
    with np.errstate(all="ignore"):
        add = np.where(np.isnan(Z).all(0), np.nan, np.nanmean(Z, 0)) if len(D) else np.zeros(0)
    return S.gop(np.asarray(c1, np.float32).copy(), D, add, 0.0)


# ================================================================ mo hinh w2v-BERT dung chung (LoRA bat / tat theo tang)
def _dau_lora(NL: int = 4, D: int = 1024):
    """= ssl_lon.dau (dau LoRA bg / W6B2)."""
    import torch
    nn = torch.nn

    class Dau(nn.Module):
        def __init__(s):
            super().__init__()
            s.w = nn.Parameter(torch.zeros(NL)); s.ln = nn.LayerNorm(D); s.p = nn.Linear(D, 128)
            s.c = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
            s.a = nn.Linear(128, 1); s.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))

        def forward(s, x):
            h = (torch.softmax(s.w, 0)[None, :, None, None] * x).sum(1)
            h = s.c(s.p(s.ln(h)).transpose(1, 2)).transpose(1, 2)
            at = torch.softmax(s.a(h), 1); mid = h[:, HW - 2:HW + 3].mean(1)
            return s.o(torch.cat([(at * h).sum(1), mid], 1))[:, 0]
    return Dau()


def _dau_mep(OFF: list, NL: int = 4, D: int = 1024):
    """= mep_ghep/doi.py dau."""
    import torch
    nn = torch.nn

    class Dau(nn.Module):
        def __init__(s):
            super().__init__()
            s.w = nn.Parameter(torch.zeros(NL)); s.ln = nn.LayerNorm(D); s.p = nn.Linear(D, 128)
            s.c = nn.Sequential(nn.Conv1d(128, 128, 5, padding=2), nn.GELU(), nn.Dropout(0.2), nn.Conv1d(128, 128, 5, padding=2), nn.GELU())
            s.f = nn.Linear(256, 1); s.a = nn.Linear(128, 1); s.o = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 1))
            s.idx = torch.tensor([HW + d for d in OFF])

        def forward(s, x):
            h = (torch.softmax(s.w, 0)[None, :, None, None] * x).sum(1)
            h = s.c(s.p(s.ln(h)).transpose(1, 2)).transpose(1, 2)
            mid = h[:, HW - 1:HW + 2].mean(1)
            fr = s.f(torch.cat([h[:, s.idx], mid[:, None].expand(-1, len(OFF), -1)], 2))[..., 0]
            at = torch.softmax(s.a(h), 1); k0 = s.o(torch.cat([(at * h).sum(1), mid], 1))
            return torch.cat([k0, fr], 1)
    return Dau()


class W2B:
    """w2v-BERT 2.0 18 tang, LoRA r16 boc tang 6-17 (bat / tat theo tang), nap LoRA + dau theo yeu cau."""

    def __init__(s, dev: str = "cpu"):
        import torch
        from transformers import AutoFeatureExtractor, AutoModel
        nn = torch.nn
        s.dev, s.dt = dev, (torch.float16 if dev.startswith("cuda") else torch.float32)
        s.fx = AutoFeatureExtractor.from_pretrained(REPO, revision=REV, cache_dir=HUB)
        m = AutoModel.from_pretrained(REPO, revision=REV, dtype=s.dt, cache_dir=HUB).eval()
        m.encoder.layers = m.encoder.layers[:18]; s.m = m; s.layers = m.encoder.layers

        class Lora(nn.Module):                                              # = ssl_ft8.lora_wrap (r 16, alpha 32), them co 'on'
            def __init__(z, lin, r=16, al=32):
                super().__init__()
                z.lin = lin; z.A = nn.Parameter(torch.zeros(r, lin.in_features)); z.B = nn.Parameter(torch.zeros(lin.out_features, r)); z.k = al / r; z.on = False

            def forward(z, x):
                y = z.lin(x)
                return y + (x @ z.A.t().to(x.dtype) @ z.B.t().to(x.dtype)) * z.k if z.on else y
        for li in range(6, 18):
            for t in LORA:
                par, nm = t.split(".")
                setattr(getattr(s.layers[li], par), nm, Lora(getattr(getattr(s.layers[li], par), nm)))
        s.m.to(dev); s.mep_dau = None; s._nap = {}

    def lora(self, st: dict | None, start: int) -> None:
        """nap LoRA 'L.<j>.<par>.<nm>.<A|B>' vao tang start + j va BAT tang do; moi tang khac TAT. st None -> tat het."""
        import torch
        on = set()
        if st is not None:
            with torch.no_grad():
                for k, v in st.items():
                    if k.startswith("L."):
                        j, par, nm, ab = k[2:].split(".")
                        mod = getattr(getattr(self.layers[start + int(j)], par), nm); getattr(mod, ab).copy_(v.to(mod.A.dtype)); on.add(start + int(j))
        for li in range(6, 18):
            for t in LORA:
                par, nm = t.split(".")
                getattr(getattr(self.layers[li], par), nm).on = li in on

    def dau(self, p: str):
        """(state LoRA, dau ssl_lon.dau da nap) cua tep p (luu dem)."""
        import torch
        if p not in self._nap:
            st = torch.load(p, map_location="cpu", weights_only=True); h = _dau_lora()
            h.load_state_dict({k[2:]: v for k, v in st.items() if k.startswith("H.")}); self._nap[p] = (st, h.to(self.dev).eval())
        return self._nap[p]

    def feats(self, segs: list):
        import torch
        inp = self.fx(segs, sampling_rate=SR, return_tensors="pt")
        return {k: (v.to(self.dev, self.dt) if v.dtype == torch.float32 else v.to(self.dev)) for k, v in inp.items()}

    def hs_K(self, segs: list, K: int):
        """hs[K] (B, FR, D) cua than dong bang tang 1..K (= ssl_ft8.day: m.encoder.layers = [:K], hidden_states[K])."""
        import torch
        full = self.m.encoder.layers; self.m.encoder.layers = full[:K]
        try:
            with torch.no_grad():
                return self.m(**self.feats(segs), output_hidden_states=True).hidden_states[K]
        finally:
            self.m.encoder.layers = full

    def tren(self, h, K: int):
        """= ssl_ft8.chay_tren tren tang K..17 -> [hs12, hs14, hs16, hs18]."""
        import torch
        out = [h] if K == 12 else []
        with torch.no_grad():
            for j, ly in enumerate(self.layers[K:18]):
                h = ly(h, attention_mask=None, relative_position_embeddings=None, conv_attention_mask=None)[0]
                if K + j + 1 in (12, 14, 16, 18):
                    out.append(h)
        return out

    def logit_lora(self, x: np.ndarray, ts, paths: list, g: dict, bs: int = 8, vt: list | None = None, tung: bool = False) -> np.ndarray:
        """(len(ts),) TB logit cac tep LoRA trong paths (cung hinh hoc g) tai dinh ts; than dong bang tinh mot lan / lo.
        vt [(s0, p)] (chi kiem khop): vi tri doan cua hang bang hoc thay cho dinh o giua doan; tung -> tra (len(paths), len(ts))."""
        import torch
        ts = [int(t) for t in ts]
        if not ts:
            return np.zeros((len(paths), 0)) if tung else np.zeros(0)
        vt = vt or [vi_tri(t, len(x), g) for t in ts]; out = np.zeros((len(paths), len(ts)))
        for b in range(0, len(ts), bs):
            V = vt[b:b + bs]; self.lora(None, 0)                                # than dong bang: MOI LoRA tat (tang 6-11 nam trong than bg)
            h = self.hs_K([doan(x, s0, g["L"]).astype(np.float32) for s0, _ in V], g["K"])
            for k, p in enumerate(paths):
                st, head = self.dau(p); self.lora(st, g["K"]); hs = self.tren(h, g["K"])
                H = torch.nn.functional.pad(torch.stack(hs, 1), (0, 0, HW, HW))
                X = torch.stack([H[i, :, q:q + 2 * HW + 1] for i, (_, q) in enumerate(V)])
                with torch.no_grad():
                    out[k, b:b + bs] = head(X.float()).float().cpu().numpy()
        self.lora(None, 0)
        return out if tung else out.mean(0)

    def day(self, x: np.ndarray, p: str, g: dict = W6, hop: int = HOP_G6, bs: int = 8) -> np.ndarray:
        """(T,) logit f16 DAY = ssl_ft8.day: doan L buoc hop (+ doan cuoi), moi khung chan cham o doan co tam gan nhat, lap 2 khung."""
        import torch
        st_, head = self.dau(p); n = len(x); L, FR = g["L"], g["FR"]
        st = [0] if n <= L else list(range(0, n - L, hop)) + [n - L]
        Tn = int(round(n / SR / DT)); gr = np.arange(0, Tn, 2); cen = np.array(st) / 320 + FR / 2; kk = np.abs(gr[:, None] - cen[None]).argmin(1)
        pp = np.clip(np.round(gr - np.array(st)[kk] / 320).astype(int), 0, FR - 1); sc = np.zeros(len(gr), np.float32)
        for b in range(0, len(st), bs):
            self.lora(None, 0); h = self.hs_K([doan(x, s0, L).astype(np.float32) for s0 in st[b:b + bs]], g["K"])
            self.lora(st_, g["K"]); H = torch.nn.functional.pad(torch.stack(self.tren(h, g["K"]), 1), (0, 0, HW, HW))
            for j in range(b, min(b + bs, len(st))):
                w = np.flatnonzero(kk == j)
                if len(w):
                    with torch.no_grad():
                        sc[w] = head(torch.stack([H[j - b, :, q:q + 2 * HW + 1] for q in pp[w]]).float()).float().cpu().numpy()
        self.lora(None, 0)
        return np.repeat(sc, 2)[:Tn].astype(np.float16)

    def mep(self, x: np.ndarray, ts, p: str) -> dict:
        """{t: softmax (1 + len(OFF),)} MEPD tai dinh ts: hs[6, 10, 14, 18] cua than (LoRA tat), cua so +-25 khung quanh t."""
        import torch
        ts = [int(t) for t in ts]
        if not ts:
            return {}
        if self.mep_dau is None:
            S_ = torch.load(p, map_location="cpu", weights_only=False); self.OFF = list(S_["OFF"]); h = _dau_mep(self.OFF, S_["NL"], S_["D"])
            h.load_state_dict(S_["state"]); h.idx = h.idx.to(self.dev); self.mep_dau = h.to(self.dev).eval()
        self.lora(None, 0); H = self._hs_tep(x)                                          # (4, T', D)
        Hp = torch.nn.functional.pad(H, (0, 0, HW, HW)); out = {}
        with torch.no_grad():
            for t in ts:
                f = min(t, Hp.shape[1] - 2 * HW - 1)
                out[t] = torch.softmax(self.mep_dau(Hp[None, :, f:f + 2 * HW + 1].float()).float(), 1)[0].cpu().numpy()
        return out

    def _hs_tep(self, x: np.ndarray):
        """hs[6, 10, 14, 18] ca tep (= ssl_ghep.trich); tep > 30 s: khuc 30 s chong 4 s, giu nua giua phan chong."""
        import torch
        full = self.m.encoder.layers
        L, ov = int(MEP_KHUC * SR), int(MEP_CHONG * SR)
        st = [0] if len(x) <= L else list(range(0, len(x) - ov, L - ov))
        parts = []
        with torch.no_grad():
            for ci, s0 in enumerate(st):
                hs = self.m(**self.feats([x[s0:s0 + L].astype(np.float32)]), output_hidden_states=True).hidden_states
                h = torch.stack([hs[l][0] for l in MEP_L])
                a = 0 if ci == 0 else int(ov / 2 / SR / DT); b = None if ci == len(st) - 1 else int((L - ov / 2) / SR / DT)
                parts.append(h[:, a:b])
        self.m.encoder.layers = full
        return torch.cat(parts, 1)


# ================================================================ nap theo fold
def duong(fold: int) -> dict:
    if fold == 5:
        return {"tr": [os.path.join(WD, f"ghep_tr_s{s}_f5.pt") for s in range(3)], "bg": [os.path.join(WD, "ghep_bg_f5.pt")],
                "w6": [os.path.join(WD, f"xoa_w6b2_s{s}_f5.pt") for s in range(3)], "mep": os.path.join(WD, "ghep_mepd_d24_cuoi.pt"),
                "g6": os.path.join(WD, "ghep_g6_f5.pt")}
    return {"tr": [os.path.join(CACHE, "n1115_tr_zip", "zc", f"m_s{s}_f{fold}.pt") for s in range(3)],
            "bg": [os.path.join(CACHE, "n1116_ft_ben", f"m_bg_f{fold}.pt")],
            "w6": [os.path.join(CACHE, "n1118_vong", "ft8", f"m_w6b2{t}_f{fold}.pt") for t in ("", "_s1", "_s2")],
            "mep": os.path.join(WD, "ghep_mepd_d24_cuoi.pt"), "g6": os.path.join(CACHE, "n1118_vong", "ft8", f"m_g6_f{fold}.pt")}


def _tra_ram() -> None:
    """tra bo nho heap da giai phong ve he dieu hanh (glibc malloc_trim; khong co glibc -> bo qua). Do 11/12: sau nap tra 0,66 GB."""
    import ctypes
    import gc
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


@functools.lru_cache(maxsize=1)
def nap(fold: int = 5, dev: str = "cpu") -> dict:
    import torch
    if fold < 5 and not os.path.exists(S._duong(fold)["ft2"]):        # FT-2 theo fold da xoa 18/11: nap ban cuoi cho du dau; kiem khop phai dua
        g = S._duong                                                    # ctx["ft2"] = FT-2 OOF (.tmp_v6/cache/boundary_oof_ft2_f{k}.pkl)
        S._duong = lambda f, g=g: {**g(f), "ft2": g(5)["ft2"]} if f < 5 else g(f)
    g0 = S._duong                                                       # cat RAM 1.2: chi a2z seed 0 (cot_xoa / tv_zf seeds=(0,); TR3 dung Mg["zf"])
    S._duong = lambda f, g0=g0: {**g0(f), "zf": g0(f)["zf"][:1]}
    S.dau_xlsr_int8()                                                    # dung dau int8 -> hs[0] TRUOC khi bo ban fp32
    try:
        S.nap.cache_clear(); M = S.nap(fold)
    finally:
        S._duong = g0
    S.xlsr.cache_clear()                                                 # cat RAM 1.2: XLS-R fp32 12 tang chi dung de dung dau (nap / dau_xlsr_int8 da chep)
    _tra_ram()
    d = duong(fold); zt = []
    for p in d["tr"]:
        z = P.mo_hinh_z("cpu"); z.load_state_dict(torch.load(p, map_location="cpu", weights_only=True)); zt.append(z.eval())
    j = lambda n: json.load(open(os.path.join(WD, n), encoding="utf-8"))  # noqa: E731
    Mg = {**M, "zf": zt, "hs": {**M["hs"], "tv": {int(f): v for f, v in j("hs_tr3.json").items()}}}
    hb, hf = j("hs_bg.json"), j("hs_ft_w6b2m3.json")
    return {"M": M, "Mg": Mg, "d": d, "w2b": W2B(dev), "fold": fold,
            "bg": {lg: hb[lg][str(fold)] for lg in ("vi", "en")}, "ft": {lg: hf[lg][str(fold)] for lg in ("vi", "en")}}


# ================================================================ ca tep
def khung(x: np.ndarray, ctx: dict, M: dict) -> dict:
    """= h6i8 dau_khung; ctx co SAN ca "ft2" lan "z" (than XLS-R dung chung cua P0) -> bo 12 tang int8 'dong', chi chay hai dau FT-4v
    (nhu experts/P4/n1116/thuc_te/tt.py khung). Ket qua dau FT-4v y het."""
    if ctx.get("ft2") is None or ctx.get("z") is None:
        return S.dau_khung(x, ctx, M)
    import torch
    K, H0 = S.khuc(len(x)), S.hs0_khuc(x, ctx); acc = {"ft4h": [], "ft4q": []}
    with torch.no_grad():
        for (s0, a, b), h0 in zip(K, H0):
            h0 = h0.float(); acc["ft4h"].append(M["Hh"].chunk_probs(h0)[a:b]); acc["ft4q"].append(M["Hq"].chunk_probs(h0)[a:b])
    return {k: S.HT.FTHead.smooth_cols(np.concatenate(v)) for k, v in acc.items()}


BO = ("mep", "bg", "w6", "w6_1", "luoi", "w4", "g6")   # w4 -> cong vi 0,1 (= cot 0 ban 1.2.0 luoi); g6 -> khong tinh G6 day; thanh phan tat duoc (do RTF / bang cat 04/12); w6_1 = LoRA xoa chi seed 0 (hang so z van cua TB 3 seed)
BO11 = ("mep", "w6_1")                     # ban 1.1 da do (bo MEPD, 1 seed LoRA xoa); "luoi" -> tat MULCQG (= cot 1.1); "tr" (1.1) bo tu 1.2: a2z s1-2 khong nap


def score_file(wav, ctx: dict, fold: int = 5, dev: str = "cpu", trung_gian: dict | None = None, bo: tuple = ()) -> dict:
    """wav: duong dan hoac mang 16 kHz mono. trung_gian (dict) -> ghi them cac tang giua + "giay" thoi gian tung tang.
    bo: thanh phan TAT (trong BO); mac dinh () = ung vien day du (ban nop)."""
    import torch
    assert set(bo) <= set(BO), bo
    x = S.doc_wav(wav) if isinstance(wav, str) else np.asarray(wav, np.float32); lang = str(ctx.get("lang") or "")[:2]
    t_l = time.perf_counter(); L = ctx.get("luoi") or LU.truoc(x, lang, fold); t_l = time.perf_counter() - t_l   # luoi TRUOC khi nap mo hinh
    R = nap(fold, dev); M, Mg, W = R["M"], R["Mg"], R["w2b"]; T0 = S.n_frames(len(x))
    G = {"luoi": t_l}; t0 = time.perf_counter(); nl = {}

    def moc(k):
        nonlocal t0
        t1 = time.perf_counter(); G[k] = G.get(k, 0.0) + t1 - t0; t0 = t1
    nt = torch.get_num_threads(); torch.set_num_threads(1)              # int8 dong (fbgemm) doi ket qua theo so luong: OOF cham 1 luong
    try:
        fu = S.f16(ctx["fuse1"]); k = khung(x, ctx, M); moc("nen_xlsr")
        ft2 = S.f16(ctx["ft2"] if ctx.get("ft2") is not None else k["ft2"]); z = np.asarray(ctx["z"], np.float32) if ctx.get("z") is not None else k["z"]
        v = {}
        for chan, ft4, ver in ((0, k["ft4h"], M["ver_h"]), (1, k["ft4q"], M["ver_q"])):
            f1p = S.fuse1p(fu, ft2, S.f16(ft4)); n = min(len(fu), len(f1p)); p6 = fu[:n].copy(); p6[:, :2] = f1p[:n]
            v[chan] = S.verify(x, z, p6, ver, chans=(chan,))[:, chan]
        moc("verify")
    finally:
        torch.set_num_threads(nt)
    v0, v1 = v[0], v[1]
    # ---- cot 0 ghep
    gv = G_CONG if "w4" in bo else G_VI
    c = tr3(v0, x, lang, Mg, gv if lang == "vi" else G_CONG); c_tr3 = c; moc("tr3")   # TR3 (vi) / W (en); luu f16 nhu h32tr3
    if "bg" in bo:
        pass
    elif lang == "vi":
        D = [int(t) for t in P.dinh(v0) if v0[t] >= gv and c[t] != v0[t]]
        w = dict(zip(D, W.logit_lora(x, D, R["d"]["bg"], BG))); c = S.f16(cot0_moi(v0, c, w, R["bg"]["vi"], gv))
    elif lang == "en":
        D = [int(t) for t in P.dinh(c) if c[t] >= G_CONG and v0[min(int(t), len(v0) - 1)] > 2e-4]
        w = W.logit_lora(x, D, R["d"]["bg"], BG); Dall = P.dinh(c); wd = dict(zip(D, w))
        A = np.array([LAM * S.zs(wd[int(t)], R["bg"]["en"]) if int(t) in wd else np.nan for t in Dall])
        c = S.f16(S.gop(c, Dall, A, G_CONG))
    c_bg = c; moc("bg")
    if "mep" in bo:
        Pm, c0 = {}, c
    else:
        Dm = P.dinh(c); Pm = W.mep(x, Dm, R["d"]["mep"]); c0 = S.f16(mep_ap(c, Pm, W.OFF if Pm else off()))
    moc("mep")
    w6p = [] if "w6" in bo else R["d"]["w6"][:1] if "w6_1" in bo else R["d"]["w6"]
    # ---- cot 1 xoa
    if lang == "vi":
        D = P.dinh_x(v1); h = M["hs"]["h6"][R["fold"]]; xx, xg = S.tv_x1(M, x, D); a2z = S.tv_zf(M, x, D, seeds=(0,), ep16=False)[0]; moc("h6")
        Z = [S.zs(a2z, h["a2z"]), S.zs(xx, h["x1x"]), S.zs(xg, h["x1g"])]
        if w6p:
            Z.append(S.zs(W.logit_lora(x, D, w6p, W6), R["ft"]["vi"]))
        moc("w6"); c1 = S.f16(gop_xoa(v1, D, np.vstack(Z) if len(D) else np.zeros((len(Z), 0))))
        if "luoi" not in bo:                                              # MULCQG (= luoi_tt.tang, che do bo thuc te): cot ghep P4 truoc MEPD cho bo_ghep
            c1 = S.f16(LU.mulcqg(c1, D, L, c_bg, R["fold"], nl))
        moc("luoi_cong")
    elif lang == "en":
        x0 = S.f16(S.cot_xoa(v1, x, "en", M)); D = P.dinh_x(x0); moc("h6")
        c1 = S.f16(gop_xoa(x0, D, np.atleast_2d(S.zs(W.logit_lora(x, D, w6p, W6), R["ft"]["en"])) if len(D) else np.zeros((1, 0)))) if w6p else x0
        moc("w6")
    else:
        c1 = S.f16(v1)
    g6 = None
    if lang == "vi" and "g6" not in bo:                                  # G6 day (logit) cho MK1 sau giai ma (luoi.mk1, P0 goi; README §6)
        g6 = W.day(x, R["d"]["g6"])
    moc("g6")
    out = {}
    for ten, col in (("ghep", c0), ("xoa", c1)):
        s = np.zeros(T0, np.float32); m = min(T0, len(col)); s[:m] = col[:m]; out[ten] = s
    if g6 is not None:
        out["g6"] = g6                                                   # (T,) logit f16, KHONG phai diem [0, 1]: chi cho luoi.mk1
    if trung_gian is not None:
        trung_gian.update(verify0=v0, verify1=v1, ghep_tr3=c_tr3, ghep_bg=c_bg, mep=Pm, giay=G, luoi=L, luoi_dem=nl)
    return out


def selftest() -> None:
    assert vi_tri(0, 10 * SR, BG) == (0, 0) and vi_tri(250, 10 * SR, BG)[1] == 75          # dinh 5,01 s: doan bat dau 3,51 s, tam o khung 75
    assert vi_tri(250, 10 * SR, W6) == (int(5.01 * SR - 3 * SR), 150) and vi_tri(490, 10 * SR, BG)[0] == 10 * SR - BG["L"]
    assert len(off()) == 44 and off()[0] == -24 and 0 not in off()
    c0 = np.zeros(30, np.float32); c0[10] = 0.6; cu = c0.copy(); cu[10] = 0.8
    r = cot0_moi(c0, cu, {10: 1.0}, [2.0, 0.0, 4.0])                                         # add = lg 0,8 - lg 0,6 + 0,5 * 0,5
    want = 1 / (1 + np.exp(-(np.log(0.8 / 0.2) + 0.25))); assert abs(r[10] - want) < 1e-5
    assert cot0_moi(c0, c0, {10: 1.0}, [2.0, 0.0, 4.0])[10] == c0[10]                       # TR3 khong doi -> giu
    c0[10] = 0.05; cu[10] = 0.08                                                              # W4: dinh < 0,1 chi doi khi g = 0
    assert cot0_moi(c0, cu, {10: 1.0}, [2.0, 0.0, 4.0])[10] == c0[10] and cot0_moi(c0, cu, {10: 1.0}, [2.0, 0.0, 4.0], G_VI)[10] > c0[10]
    c0[10] = 0.6; cu[10] = 0.8
    p = np.zeros(1 + len(off()), np.float32); p[1 + off().index(8)] = 0.9; p[0] = 0.1
    m = mep_ap(c0, {10: p}, off()); assert abs(m[18] - 0.3) < 1e-6 and abs(m[17] - 0.21) < 1e-6 and m[10] == c0[10]
    p[0] = 0.6; assert (mep_ap(c0, {10: p}, off()) == c0).all()                               # P(khong) >= 0,5 -> khong doi
    LU.selftest()                                                                             # luoi: q nb == MDCT truc tiep, tang / bo_ghep, Viterbi LEN
    L0 = {"z": [], "len": []}; c1 = np.full(20, 0.3, np.float32)
    assert (LU.mulcqg(c1, [5], L0, c1) == c1).all() and set(BO11) <= set(BO) and "tr" not in BO   # khong co luoi (en / tep ngan) -> cot giu nguyen
    print("p4_ghep_xoa_v1.score selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); sys.exit()
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--fold", type=int, default=5); ap.add_argument("--lang", default="")
    ap.add_argument("--id", default="", help="id trong kho: fuse1 OOF + lang tu manifest (can kho)"); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dev", default="cpu")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    ctx = {"lang": a.lang}
    if a.id:
        sys.path.insert(0, KHO)
        from experts.P4 import common as C
        ctx["fuse1"] = C.fuse1()[a.id]; ctx["lang"] = ctx["lang"] or C.items_nat()[a.id]["meta"].get("lang")
    t0 = time.time(); r = score_file(a.wav, ctx, a.fold, a.dev); dt = time.time() - t0
    for k, v in r.items():
        pk = [t for t in np.flatnonzero(v > 0.05) if v[t] == v[max(0, t - 1):t + 2].max()]
        print(k, "T", len(v), "max %.3f" % v.max(), "dinh > 0,05:", [(int(t), round(float(v[t]), 3)) for t in pk][:12])
    print(f"{dt:.1f} s cho {len(r['ghep']) * DT:.1f} s am (RTF {dt / max(len(r['ghep']) * DT, 1e-9):.3f}, gom nap mo hinh)")
