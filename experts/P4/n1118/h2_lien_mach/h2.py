# -*- coding: utf-8 -*-
"""H2 (lanes/P4/NGHIEN_CUU_1811.md §2, BAO lanes/P4/moi_1116/BAO_h2_lien_mach.md): bo kiem chung «LIEN MACH» tu giam sat tren tieng THAT cao.
Siamese w2v-BERT 2.0 (LoRA r16 tang 13-18 nhu ssl_ft, than 1-12 dong bang): cua TRAI 1,5 s ket thuc o t - 50 ms, cua PHAI 1,5 s bat dau o t' + 50 ms,
ma hoa RIENG -> tron tang {12,14,16,18} -> pool (TB, do lech, 10 khung sat moi) -> e; dau so sanh [|eL-eR|, eL*eR, cos] -> MLP -> logit «KHONG lien mach».
Hoc online tren tep nguyen_ban cao (khong natvi / naten): nhom = cat tai a (trong lang 85 %), nhay coc toi b = a + k, k ~ [0,2; 3] s:
  duong (L_a, R_b) · am sinh doi (L_a, R_a) (cung cho ngat, khong cat) · am sinh doi (L_b, R_b).
  ds                : danh sach tep hoc + kiem trung nguoi / kenh / ban ghi voi natvi / naten / moi tap CHI CHAM -> cache/ds.json, ds_kiem.md
  hoc --seed S      : (GPU) hoc -> cache/m_s<S>.pt (checkpoint ck_s<S>.pt moi 500 buoc, tam roi doi ten)
  cham0             : (GPU) cong 0: diem tai moc xoa vs cho ngat tu nhien cung tep (catlang_A, natvi / naten, suatay_*) + rho voi ft -> --md, QUA0 / TRUOT0
  diem              : (CPU) dinh cot 1 >= 0,1 can cham (h6ftbe3 3 nen + h6ftbe_vft4v + bo thuc te FTBE) -> cache/diem.pkl
  cham --seed S     : (GPU) cham H2 tai moi diem -> cache/h2_s<S>.pkl
  gop --seeds --ra  : (CPU) cot 1 = h6ftbe3 voi p = sigma(lg c + 0,5 z(H2)) tai dinh c >= 0,1 -> oof/<ra>_<s>.pkl
  tt --seeds --md   : (CPU) bo thuc te bao_kv (v18 FBGE_FTBE, nen vft4v) + cong thuc te -> --md, cache/CONG_tt<tag>.json
  cong --arm --tag  : (CPU) thuoc cuoi + cong cuoi (dat truoc) -> --md, cache/QUA<tag> | TRUOT<tag>
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import sys
import time
import zlib

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO)
for p in ("experts/P4/n1116/ssl_lon", "experts/P4/n1116/vong_1118", "experts/P4/h6i8_v1"):
    sys.path.insert(0, os.path.join(KHO, p))
from experts.P4 import common as C  # noqa: E402
import ssl_lon as _SL_HUB  # noqa: E402,F401  dieu phoi 18/11 21:58: chot ssl_lon.HUB tu HF_HOME cua job TRUOC khi v6 setup_env ghi de (smoke lan 2 chet: Can't load feature extractor w2v-bert-2.0 trong ft_day)

CD = os.path.join(C.P4, "cache", "n1118_h2")
SR, W, GAP, EDGE = 16000, 1.5, 0.05, 10          # cua 1,5 s; bo +-50 ms quanh moi; 10 khung (200 ms) sat moi
LANG_P, KMIN, KMAX, MIN_LANG = 0.85, 0.2, 3.0, 0.10
TANG = (12, 14, 16, 18)
LAM, G = 0.5, 0.1
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
BO_HOC = ("p4_dd_tepdai_vi", "p4_dd_tepdai_en", "p4_dd_tepdai_en_earn", "p4_cao_vi_dai", "p4_cao_vi_hoithoai", "p4_cao_vi_hoithoai_dz",
          "p4_cao_vi_hoithoai_ngoaile", "p4_cao_vi_hoithoai_ngoaile_dz", "p4_hoc_tepdai_vi", "p4_cao_en_dai", "p4_cao_en_dai_d5")
CHI_CHAM = ("p4_that_ngoai_", "p4_tepdai_dev_", "p4_dieukien", "p4_vangtruoc", "p4_catlang_", "p4_xoakhop_mophong", "p4_suatay_", "p4_tachkenh",
            "amilong", "natvi", "naten", "p4_hn_vi")
KHOA = ("person", "speaker", "channel_id", "recording", "url", "nhom_nguoi", "nhom_kenh")
TRAN_H = 30.0                                     # tran gio moi ngon ngu (RAM ~3,5 GB / 30 h fp16)
BO_TT = ("p4_tepdai_dev_vi", "p4_tepdai_dev_en", "p4_vangtruoc", "p4_that_ngoai_yodas2", "p4_that_ngoai_vlsp2", "p4_that_ngoai_vlsp", "p4_that_ngoai_cvvi",
         "p4_that_ngoai_fosd", "p4_that_ngoai_fosd2", "p4_that_ngoai_datahive", "p4_that_ngoai_icsi", "p4_that_ngoai_cven", "p4_suatay_claude",
         "p4_suatay_mophong", "p4_dieukien_kenh", "p4_catlang_B", "p4_xoakhop_mophong", "p4_tachkenh")


def ghi(p: str, s: str) -> None:
    open(p + ".tmp", "w", encoding="utf-8").write(s); os.replace(p + ".tmp", p)


def dump(p: str, x) -> None:
    pickle.dump(x, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)


# ---------------------------------------------------------------- lang (VAD nang luong, nguong cua e2_sua_thuoc)
def khoang_lang(x: np.ndarray, min_s: float = MIN_LANG) -> np.ndarray:
    """(N, 2) giay: chuoi khung 10 ms < nguong_lang(e) (p5 + max(6 dB, 35 % dai dong)) dai >= min_s."""
    from experts.P4.e2_sua_thuoc import db10, nguong_lang
    e = db10(np.asarray(x, np.float32)); q = np.r_[False, e < nguong_lang(e), False].astype(np.int8)
    d = np.diff(q); s, t = np.where(d == 1)[0], np.where(d == -1)[0]; k = (t - s) / 100 >= min_s
    return np.c_[s[k], t[k]].astype(np.float64) / 100


def cat_nhom(rng, n: float, P: np.ndarray):
    """(a, b, trong_lang) — a, b giay; b - a ~ [KMIN, KMAX]; 85 % ca hai diem trong khoang lang (phan bo nguoi sua that), 15 % bat ky."""
    lang = rng.random() < LANG_P and len(P) >= 2
    for _ in range(30):
        if lang:
            A = P[rng.integers(len(P))]; a = rng.uniform(A[0] + 0.02, A[1] - 0.02)
            ok = P[(P[:, 1] - 0.02 > a + KMIN) & (P[:, 0] + 0.02 < a + KMAX)]
            if not len(ok):
                continue
            B = ok[rng.integers(len(ok))]; lo, hi = max(B[0] + 0.02, a + KMIN), min(B[1] - 0.02, a + KMAX)
            if hi <= lo:
                continue
            b = rng.uniform(lo, hi)
        else:
            a = rng.uniform(0.6, max(n - 0.6 - KMIN, 0.61)); b = a + rng.uniform(KMIN, KMAX)
        if a >= 0.6 and b <= n - 0.6:
            return a, b, lang
    return None


def cua(x: np.ndarray, t: float, trai: bool, w: float = W) -> np.ndarray:
    i = int(round(t * SR)); g, n = int(GAP * SR), int(w * SR)
    return x[max(0, i - g - n):max(0, i - g)] if trai else x[i + g:i + g + n]


# ---------------------------------------------------------------- 1. ds
def man(bo: str) -> list:
    d = os.path.join(C.BASE, "data_labels", "v6", bo)
    p = os.path.join(d, "manifest.json")
    return json.load(open(p if os.path.exists(p) else os.path.join(d, "manifest_da_gop.json"), encoding="utf-8"))


def ds(a) -> None:
    import soundfile as sf
    from v6 import common as VC
    v6 = os.path.join(C.BASE, "data_labels", "v6")
    cham = sorted(b for b in os.listdir(v6) if b.startswith(CHI_CHAM) and os.path.isdir(os.path.join(v6, b)) and
                  any(os.path.exists(os.path.join(v6, b, f)) for f in ("manifest.json", "manifest_da_gop.json")))
    assert not set(BO_HOC) & set(cham), set(BO_HOC) & set(cham)
    K = {k: set() for k in KHOA}; W_ = set()
    for b in cham:
        for r in man(b):
            for k in KHOA:
                if r["meta"].get(k):
                    K[k].add(str(r["meta"][k]))
            W_.add(os.path.realpath(os.path.join(VC.V4, r["wav"])))
    L = ["# H2 — danh sach tep hoc (`h2.py ds`)", "", f"Tap CHI CHAM / natvi / naten dem de kiem trung ({len(cham)}): {', '.join(cham)}", "",
         "| bo | nguyen_ban | lockbox | tam_loai | trung (khoa) | trung wav | giu | gio giu | nguoi giu |", "|---|---|---|---|---|---|---|---|---|"]
    out, seen = [], set()
    for b in BO_HOC:
        rs = [r for r in man(b) if r["kind"] == "nguyen_ban"]; dem = dict(lb=0, tl=0, tk=0, tw=0, dup=0); keep = []
        for r in rs:
            w = os.path.realpath(os.path.join(VC.V4, r["wav"])); m = r["meta"]
            if VC.is_lockbox(r, b):
                dem["lb"] += 1; continue
            if m.get("tam_loai"):
                dem["tl"] += 1; continue
            if any(m.get(k) and str(m[k]) in K[k] for k in KHOA):
                dem["tk"] += 1; continue
            if w in W_:
                dem["tw"] += 1; continue
            if w in seen:
                dem["dup"] += 1; continue
            seen.add(w); keep.append({"id": r["id"], "wav": w, "lang": m["lang"], "person": str(m.get("person") or m.get("speaker")), "bo": b,
                                      "dur": sf.info(w).duration})
        out += keep
        L.append(f"| {b} | {len(rs)} | {dem['lb']} | {dem['tl']} | {dem['tk']} | {dem['tw']} | {len(keep)} (trung lap {dem['dup']}) | "
                 f"{sum(x['dur'] for x in keep) / 3600:.2f} | {len({x['person'] for x in keep})} |")
    rng = np.random.default_rng(0); chon = []
    for lg in ("vi", "en"):                                              # tran TRAN_H gio / ngon ngu: xoay vong theo nguoi (da dang nguoi truoc)
        fs = [x for x in out if x["lang"] == lg]; rng.shuffle(fs); hang, by = {}, {}
        for x in fs:
            hang[x["id"]] = by.setdefault(x["person"], 0); by[x["person"]] += 1
        fs.sort(key=lambda x: hang[x["id"]]); h = 0.0
        for x in fs:
            if h >= TRAN_H * 3600:
                break
            chon.append(x); h += x["dur"]
    for x in chon:
        x["val"] = zlib.crc32(x["person"].encode()) % 12 == 0
    for lg in ("vi", "en"):
        c = [x for x in chon if x["lang"] == lg]
        for v in (False, True):
            cc = [x for x in c if x["val"] == v]
            L.append(f"\n- **{lg} {'val noi bo' if v else 'hoc'}**: {len(cc)} tep, {sum(x['dur'] for x in cc) / 3600:.2f} h, {len({x['person'] for x in cc})} nguoi / kenh")
    L += ["", f"Kiem trung: khoa {KHOA} + duong dan wav that (realpath) cua moi ban ghi trong tap CHI CHAM / natvi / naten; tep trung bi BO (khong bo ca bo).",
          "Trung lap: cung wav nguon xuat hien o nhieu bo (vd `_dz`) chi giu mot lan."]
    os.makedirs(CD, exist_ok=True); json.dump(chon, open(os.path.join(CD, "ds.json"), "w"), ensure_ascii=False)
    ghi(os.path.join(CD, "ds_kiem.md"), "\n".join(L) + "\n"); print("\n".join(L), flush=True)


# ---------------------------------------------------------------- mo hinh
def dau_mo_hinh():
    import torch
    nn = torch.nn

    class Dau(nn.Module):
        def __init__(s, d=1024, e=256):
            super().__init__()
            s.w = nn.Parameter(torch.zeros(len(TANG))); s.ln = nn.LayerNorm(d); s.pj = nn.Linear(3 * d, e)
            s.mlp = nn.Sequential(nn.Linear(2 * e + 1, e), nn.GELU(), nn.Linear(e, 1))

        def emb(s, hs, mask, trai):
            H = s.ln(sum(a * h.float() for a, h in zip(torch.softmax(s.w, 0), hs)))
            m = mask.float().unsqueeze(-1); n = m.sum(1).clamp(min=1); mu = (H * m).sum(1) / n
            sd = (((H - mu.unsqueeze(1)) ** 2 * m).sum(1) / n + 1e-5).sqrt()
            idx = torch.arange(H.shape[1], device=H.device)[None]; lv = mask.sum(1, keepdim=True)
            me = (torch.where(trai[:, None], (idx >= lv - EDGE) & (idx < lv), idx < EDGE) & mask.bool()).float().unsqueeze(-1)
            ed = (H * me).sum(1) / me.sum(1).clamp(min=1)
            return s.pj(torch.cat([mu, sd, ed], 1))

        def forward(s, hs, mask, trai, il, ir):
            e = s.emb(hs, mask, trai); a, b = e[il], e[ir]
            return s.mlp(torch.cat([(a - b).abs(), a * b, torch.nn.functional.cosine_similarity(a, b, 1)[:, None]], 1)).squeeze(1)
    return Dau()


def mo_hinh(dev: str, seed: int = 0, nap: str | None = None):
    """(fx, m, dau): w2v-BERT 18 tang fp16, LoRA (ssl_ft8.lora_wrap) tang 13-18, dau fp32. nap = tep m_s<S>.pt."""
    import torch
    import ssl_ft8 as F8
    import ssl_lon as SL
    fx, m = SL.nap_bb("w2vbert", dev); m.encoder.layers = m.encoder.layers[:max(TANG)]
    for p in m.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed); F8.lora_wrap(m.encoder.layers[12:18]); dau = dau_mo_hinh()
    m.to(dev).eval(); dau.to(dev)
    if nap:
        S = torch.load(nap, map_location=dev); hoc = dict(m.named_parameters())
        for k, v in S["lora"].items():
            hoc[k].data.copy_(v)
        dau.load_state_dict(S["dau"]); dau.eval()
    return fx, m, dau


def dac_trung(fx, wins) -> dict:
    return fx([np.asarray(w, np.float32) for w in wins], sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)


def tien(fx, m, dau, wins, trai, il, ir, dev):
    """wins: list cua (fx chay o day) hoac dict dac trung da tinh (fx chay trong worker DataLoader)."""
    import torch
    inp = wins if isinstance(wins, dict) or hasattr(wins, "keys") else dac_trung(fx, wins)
    x, mk = inp["input_features"].to(dev).half(), inp["attention_mask"].to(dev)
    with torch.autocast("cuda", torch.float16):
        hs = m(input_features=x, attention_mask=mk, output_hidden_states=True).hidden_states
        return dau([hs[k] for k in TANG], mk, torch.as_tensor(trai, device=dev), torch.as_tensor(il, device=dev), torch.as_tensor(ir, device=dev)).float()


def lora_hoc(m) -> dict:
    return {k: p for k, p in m.named_parameters() if p.requires_grad}


# ---------------------------------------------------------------- 2. hoc
class Lo:
    """lo hoc thu `buoc`: G nhom x 4 cua [L_a, R_a, L_b, R_b]; cap (0,3)=1, (0,1)=0, (2,3)=0. Tat dinh theo (seed, buoc)."""

    def __init__(s, X, Ps, files, seed, G_, cat_p=0.1):
        s.X, s.P, s.f, s.seed, s.G, s.cat_p, s.fx = X, Ps, files, seed, G_, cat_p, None
        s.by = {lg: [i for i, x in enumerate(files) if x["lang"] == lg] for lg in ("vi", "en")}
        s.pw = {lg: np.array([files[i]["dur"] for i in v]) / sum(files[i]["dur"] for i in v) for lg, v in s.by.items()}

    def __len__(s):
        return 10 ** 8

    def nhom(s, rng):
        lg = ("vi", "en")[rng.integers(2)]; k = s.by[lg][rng.choice(len(s.by[lg]), p=s.pw[lg])]
        x = s.X[k]; c = cat_nhom(rng, len(x) / SR, s.P[k])
        if c is None:
            return None
        a, b, _ = c; w = [W if rng.random() > s.cat_p else rng.uniform(0.5, W) for _ in range(4)]
        return [cua(x, a, True, w[0]), cua(x, a, False, w[1]), cua(x, b, True, w[2]), cua(x, b, False, w[3])]

    def __getitem__(s, buoc):
        rng = np.random.default_rng([s.seed, buoc]); wins = []
        while len(wins) < 4 * s.G:
            g = s.nhom(rng)
            if g is not None and min(len(u) for u in g) >= int(0.3 * SR):
                wins += g
        n = len(wins) // 4; o = 4 * np.arange(n)
        il, ir, y = np.r_[o, o, o + 2], np.r_[o + 3, o + 1, o + 3], np.r_[np.ones(n), np.zeros(2 * n)].astype(np.float32)
        return (dac_trung(s.fx, wins) if s.fx is not None else wins), np.tile([True, False, True, False], n), il, ir, y


def _giu(b):
    return b


def nap_am(files) -> tuple:
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    X, Ps = [], []
    for x in files:
        a = doc_wav(x["wav"]); X.append(a.astype(np.float16)); Ps.append(khoang_lang(a))
    return X, Ps


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s); k = ~np.isnan(s)
    return float(roc_auc_score(y[k], s[k])) if len(set(y[k].tolist())) == 2 else float("nan")


def hoc(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"; t0 = time.time()
    fs = json.load(open(os.path.join(CD, "ds.json"))); tr = [x for x in fs if not x["val"]]; va = [x for x in fs if x["val"]]
    if a.lim:
        rr = np.random.default_rng(0); tr = [tr[i] for i in rr.permutation(len(tr))[:a.lim]]
        va = [x for x in va if x["lang"] == "vi"][:2] + [x for x in va if x["lang"] == "en"][:2]
        assert {x["lang"] for x in tr} == {"vi", "en"}
    X, Ps = nap_am(tr); Xv, Pv = nap_am(va)
    print(f"nap am: hoc {len(tr)} tep {sum(len(x) for x in X) / SR / 3600:.2f} h, {sum(len(p) for p in Ps)} khoang lang; val {len(va)} tep "
          f"{sum(len(x) for x in Xv) / SR / 3600:.2f} h; {time.time() - t0:.0f}s; RAM am {sum(x.nbytes for x in X + Xv) / 2**30:.1f} GB", flush=True)
    D, Dv = Lo(X, Ps, tr, a.seed, a.G), Lo(Xv, Pv, va, 10 ** 6 + a.seed, a.G, 0.0)
    fx, m, dau = mo_hinh(dev, a.seed); L = lora_hoc(m); D.fx = fx                # fx (fbank) chay trong worker
    opt = torch.optim.AdamW([{"params": list(L.values()), "lr": a.lr}, {"params": list(dau.parameters()), "lr": 1e-3}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, 1e-3], total_steps=a.steps, pct_start=0.1); sc = torch.amp.GradScaler()
    ck, mf = os.path.join(CD, f"ck_s{a.seed}{a.tag}.pt"), os.path.join(CD, f"m_s{a.seed}{a.tag}.pt"); b0 = 0
    if os.path.exists(ck):
        S = torch.load(ck, map_location=dev)
        for k, v in S["lora"].items():
            L[k].data.copy_(v)
        dau.load_state_dict(S["dau"]); opt.load_state_dict(S["opt"]); sch.load_state_dict(S["sch"]); sc.load_state_dict(S["sc"]); b0 = S["buoc"]
        print(f"tiep tu checkpoint buoc {b0}", flush=True)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(D, range(b0, a.steps)), batch_size=None, num_workers=a.nw, prefetch_factor=4 if a.nw else None,
                                     collate_fn=_giu)
    pw = torch.tensor(2.0, device=dev)

    def danh_gia():
        dau.eval(); ys, ss, kk = [], [], []
        with torch.no_grad():
            for j in range(a.nval):
                wins, trai, il, ir, y = Dv[j]
                s_ = tien(fx, m, dau, wins, trai, il, ir, dev).cpu().numpy(); n = len(y) // 3
                ys.append(y); ss.append(s_); kk.append(np.r_[np.zeros(n), np.ones(n), 2 * np.ones(n)])
        dau.train(); y, s_, k = map(np.concatenate, (ys, ss, kk))
        return auc(y, s_), auc(y[k != 2], s_[k != 2]), auc(y[k != 1], s_[k != 1])

    def luu(p, buoc, full):
        S = {"lora": {k: v.detach().cpu() for k, v in L.items()}, "dau": dau.state_dict(), "buoc": buoc}
        if full:
            S.update(opt=opt.state_dict(), sch=sch.state_dict(), sc=sc.state_dict())
        torch.save(S, p + ".tmp"); os.replace(p + ".tmp", p)
    for mod in m.modules():                                              # chi dropout LoRA o che do hoc (than eval: khong layerdrop)
        if type(mod).__name__ == "Lora":
            mod.train()
    dau.train(); t1 = time.time(); st = 0
    for buoc, (wins, trai, il, ir, y) in enumerate(dl, start=b0):
        lo = torch.nn.functional.binary_cross_entropy_with_logits(tien(fx, m, dau, wins, trai, il, ir, dev), torch.from_numpy(y).to(dev), pos_weight=pw)
        opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(L.values()) + list(dau.parameters()), 1.0); sc.step(opt); sc.update(); sch.step(); st += 1
        if buoc % 100 == 0 or st <= 3:
            print(f"  buoc {buoc}/{a.steps} loss {lo.item():.4f} {time.time() - t1:.0f}s ({(time.time() - t1) / st:.3f} s/buoc) "
                  f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
        if (buoc + 1) % a.ck == 0 and buoc + 1 < a.steps:
            luu(ck, buoc + 1, True); print(f"  ck buoc {buoc + 1}; val AUC tat ca / vs (L_a,R_a) / vs (L_b,R_b): {np.round(danh_gia(), 4).tolist()}", flush=True)
    print(f"xong hoc {a.steps} buoc, {time.time() - t1:.0f}s; val AUC tat ca / vs (L_a,R_a) / vs (L_b,R_b): {np.round(danh_gia(), 4).tolist()}; "
          f"VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
    luu(mf, a.steps, False)
    if os.path.exists(ck):
        os.remove(ck)


# ---------------------------------------------------------------- cham diem (GPU)
def cham_diem(fx, m, dau, pts: list, dev: str, bs: int = 32) -> np.ndarray:
    """pts: [(wav, t giay)] -> logit H2 (NaN neu mot cua < 0,3 s)."""
    import torch
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    out = np.full(len(pts), np.nan, np.float32); by = {}
    for k, (w, t) in enumerate(pts):
        by.setdefault(w, []).append(k)
    q, t0 = [], time.time()

    def chay(q):
        wins = [u for _, l, r in q for u in (l, r)]; n = len(q); il, ir = 2 * np.arange(n), 2 * np.arange(n) + 1
        with torch.no_grad():
            s_ = tien(fx, m, dau, wins, np.tile([True, False], n), il, ir, dev).cpu().numpy()
        for (k, _, _), v in zip(q, s_):
            out[k] = v
    for j, (w, ks) in enumerate(by.items()):
        x = doc_wav(w)
        for k in ks:
            l, r = cua(x, pts[k][1], True), cua(x, pts[k][1], False)
            if min(len(l), len(r)) >= int(0.3 * SR):
                q.append((k, l, r))
            if len(q) >= bs:
                chay(q); q = []
        if j % 500 == 0:
            print(f"  cham {j}/{len(by)} tep, {time.time() - t0:.0f}s", flush=True)
    if q:
        chay(q)
    return out


# ---------------------------------------------------------------- 3. cong 0
def diem_tep(meta, wav_dur: float, x: np.ndarray) -> tuple[list, list]:
    """(moc xoa, cho ngat tu nhien): tam khoang lang >= 0,1 s cach moi bien sua >= 1 s, cach mep tep >= 0,6 s."""
    xo = C.joints2(meta)[1]; bien = [v for e in meta.get("edits", []) for v in (e.get("start"), e.get("end"), e.get("joint")) if v is not None]
    ng = [float((s + e) / 2) for s, e in khoang_lang(x) if 0.6 <= (s + e) / 2 <= wav_dur - 0.6 and all(abs((s + e) / 2 - b) >= 1.0 for b in bien)]
    return [float(t) for t in xo if 0.3 <= t <= wav_dur - 0.3], ng


def ft_day(bo: str, tep: dict) -> dict:
    """diem DAY LoRA ft seed 0 (n1116_ssl_ft, mo hinh fold theo nguoi) tren tep cua bo -> {id: (T,) logit}; cache cache/day_ft_<bo>.pkl."""
    sys.path.insert(0, os.path.join(C.P4, "n1116", "ssl_ft"))   # dieu phoi 18/11 21:50: smoke 9w2_02 chet ModuleNotFoundError ssl_ft
    import ssl_ft as SF
    p = os.path.join(CD, f"day_ft_{bo}.pkl")
    if os.path.exists(p):
        return pickle.load(open(p, "rb"))
    lk = os.path.join(CD, "ftlink"); os.makedirs(lk, exist_ok=True)
    for f in range(5):
        if not os.path.lexists(os.path.join(lk, f"m_f{f}.pt")):
            os.symlink(os.path.join(C.P4, "cache", "n1116_ssl_ft", f"m_f{f}.pt"), os.path.join(lk, f"m_f{f}.pt"))
    SF.CD = lk; SF.tap_day = lambda _a, tep=tep: tep
    SF.day(argparse.Namespace(lim=0, tag="", bo=bo)); os.replace(os.path.join(lk, f"day_ft_{bo}.pkl"), p)
    return pickle.load(open(p, "rb"))


def cham0(a) -> None:
    import torch
    from scipy.stats import spearmanr
    from v6 import common as VC
    from experts.P4.n1111.m01_nen_vi.a1 import doc_wav
    dev = "cuda"; torch.set_num_threads(2)
    items = C.items_nat()
    T = {}                                                               # bo -> {id: (wav, meta, fold)}
    T["natvi_naten"] = {i: (v["wav"], v["meta"], v["fold"]) for i, v in items.items() if v["set"] in C.NAT and v["cfg"] == "goc" and v.get("wav")
                        and len(C.joints2(v["meta"])[1])}
    for b in ("p4_catlang_A", "p4_suatay_claude", "p4_suatay_mophong", "p4_suatay_mp"):
        T[b] = {r["id"]: (os.path.normpath(os.path.join(VC.V4, r["wav"])), r["meta"], C.D.person_fold(r["meta"])) for r in man(b)
                if not VC.is_lockbox(r, b) and len(C.joints2(r["meta"])[1])}
    if a.lim:
        T = {b: dict(list(v.items())[:a.lim]) for b, v in T.items()}
    FT = {"natvi_naten": pickle.load(open(os.path.join(C.P4, "cache", "n1116_ssl_ft", "day_ft.pkl"), "rb"))}
    for b in T:
        if b != "natvi_naten":
            FT[b] = ft_day(b + ("_smoke" if a.lim else ""), {i: {"wav": v[0], "fold": v[2]} for i, v in T[b].items()})
    torch.cuda.empty_cache()
    pts, meta_pts = [], []
    for b, tp in T.items():
        for i, (w, me, f) in tp.items():
            x = doc_wav(w); mo, ng = diem_tep(me, len(x) / SR, x)
            lg = me.get("lang"); vss = me.get("source") == "vss"
            for t, y in [(t, 1) for t in mo] + [(t, 0) for t in ng]:
                pts.append((w, t)); meta_pts.append((b, i, lg, vss, y, t))
    fx, m, dau = mo_hinh(dev, 0, os.path.join(CD, f"m_s{a.seed}{a.tag}.pt"))
    s_ = cham_diem(fx, m, dau, pts, dev)
    R = {"pts": meta_pts, "h2": s_}; dump(os.path.join(CD, f"cham0_s{a.seed}{a.tag}.pkl"), R)
    rows, kq = [], {}
    for b in T:
        for lg, nv in (("vi", None), ("vi", False), ("en", None)):
            k = [j for j, q in enumerate(meta_pts) if q[0] == b and q[2] == lg and (nv is None or q[3] == nv)]
            if not k:
                continue
            y = np.array([meta_pts[j][4] for j in k]); s = s_[k]
            ft = np.array([(lambda d, t: float(np.max(np.asarray(d, np.float32)[max(int(t / C.DT) - 2, 0):int(t / C.DT) + 3])) if d is not None else np.nan)
                           (FT[b].get(meta_pts[j][1]), meta_pts[j][5]) for j in k])
            mo = (y == 1) & ~np.isnan(s) & ~np.isnan(ft)
            rho = float(spearmanr(s[mo], ft[mo])[0]) if mo.sum() >= 5 else float("nan")
            ten = f"{lg}{'' if nv is None else ' khong VSS'}"
            kq[(b, ten)] = (auc(y, s), rho, auc(y, ft))
            rows.append(f"| {b} | {ten} | {int((y == 1).sum())} / {int((y == 0).sum())} | {len(set(meta_pts[j][1] for j in k))} | {int(np.isnan(s).sum())} | "
                        f"**{kq[(b, ten)][0]:.3f}** | {kq[(b, ten)][2]:.3f} | {rho:.3f} |")
    a_cl, r_cl = kq.get(("p4_catlang_A", "vi"), (np.nan, np.nan, np.nan))[:2]
    a_nv, r_nv = kq.get(("natvi_naten", "vi khong VSS"), (np.nan, np.nan, np.nan))[:2]
    ok_cl, ok_nv = a_cl >= 0.75 and r_cl < 0.6, a_nv >= 0.75 and r_nv < 0.6
    qua = bool(ok_cl or ok_nv)
    L = [f"# N1118 H2 — bước 0 (cổng 0): H2 tại mốc xoá vs chỗ ngắt tự nhiên cùng tệp (seed {a.seed}{a.tag})", "",
         "Điểm H2 = logit «không liền mạch» (cửa trái 1,5 s kết thúc t − 50 ms, cửa phải 1,5 s bắt đầu t + 50 ms). Âm = tâm khoảng lặng ≥ 0,1 s "
         "(VAD năng lượng, ngưỡng `e2_sua_thuoc.nguong_lang`) cùng tệp, cách mọi biên sửa ≥ 1 s. ft = LoRA FTBE seed 0 (n1116_ssl_ft, 5 fold theo người), "
         "max ±2 khung tại điểm; ρ = Spearman(H2, ft) trên mốc xoá. natvi / naten: OOF hợp lệ (H2 không học trên natvi / naten, người không trùng — `ds_kiem.md`).", "",
         "| bộ | ngôn ngữ | mốc / ngắt | tệp | NaN | AUC H2 | AUC ft (tham khảo) | ρ(H2, ft) mốc |", "|---|---|---|---|---|---|---|---|", *rows, "",
         "**Cổng 0 (đặt trước, BAO_h2_lien_mach §2):** qua nếu ở ÍT NHẤT một bộ vi {catlang_A vi, natvi vi không VSS}: AUC H2 ≥ 0,75 VÀ ρ < 0,6 (cùng bộ).", "",
         f"- catlang_A vi: AUC {a_cl:.3f}, ρ {r_cl:.3f} {'✅' if ok_cl else '❌'}", f"- natvi vi không VSS: AUC {a_nv:.3f}, ρ {r_nv:.3f} {'✅' if ok_nv else '❌'}",
         "- suatay_*: chỉ báo (ngoài cổng).", "", f"⇒ **Cổng 0: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s, flush=True)
    if a.md:
        ghi(os.path.join(KHO, a.md), s + "\n")
    if not a.lim:
        for f_ in ("QUA0", "TRUOT0"):
            if os.path.exists(os.path.join(CD, f_ + a.tag)):
                os.remove(os.path.join(CD, f_ + a.tag))
        open(os.path.join(CD, ("QUA0" if qua else "TRUOT0") + a.tag), "w").write(s)


# ---------------------------------------------------------------- 4. diem can cham (CPU)
def nap_tt():
    sys.path.insert(0, os.path.join(C.P4, "n1116", "nen_cuc_bo")); sys.path.insert(0, os.path.join(C.P4, "n1116", "thuc_te"))
    import bao_kv as B
    import tt
    return B, tt


def dinh(c: np.ndarray) -> np.ndarray:
    import _p4 as P
    c = np.asarray(c, np.float32); D = P.dinh(c)
    return D[c[D] >= G]


def diem(a) -> None:
    B, tt = nap_tt(); items = C.items_nat(); K = {}                     # (id, khung) -> wav
    for nm in [f"h6ftbe3_{s}" for s in SEEDS] + ["h6ftbe_vft4v"]:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nm}.pkl"), "rb")); n0 = len(K)
        for i, sc in v.items():
            w = (items.get(i) or {}).get("wav")
            if w:
                for t in dinh(np.asarray(sc, np.float32)[:, 1]):
                    K[(i, int(t))] = w
        print(f"{nm}: +{len(K) - n0} diem", flush=True)
    for bo in BO_TT + ("p4_dieukien_kenh__goc",):
        P_, tb = B.bo_diem("FTBE", bo), tt.tep_bo(bo); n0 = len(K)
        for i, sc in P_.items():
            w = (tb.get(i) or (None,))[0]
            if w:
                for t in dinh(np.asarray(sc, np.float32)[:, 1]):
                    K[(i, int(t))] = w
        print(f"{bo}: {len(P_)} tep, +{len(K) - n0} diem", flush=True)
    dump(os.path.join(CD, "diem.pkl"), K); print(f"tong {len(K)} diem, {len(set(K.values()))} tep", flush=True)


def cham(a) -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"
    K = pickle.load(open(os.path.join(CD, "diem.pkl"), "rb")); ks = list(K)
    if a.lim:
        ks = ks[:a.lim]
    fx, m, dau = mo_hinh(dev, 0, os.path.join(CD, f"m_s{a.seed}{a.tag}.pt")); t0 = time.time()
    s_ = cham_diem(fx, m, dau, [(K[k], (k[1] + 0.5) * C.DT) for k in ks], dev)
    print(f"cham {len(ks)} diem {time.time() - t0:.0f}s, NaN {int(np.isnan(s_).sum())}, VRAM dinh {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB "
          f"(reserved {torch.cuda.max_memory_reserved() / 2**20:.0f})", flush=True)
    dump(os.path.join(CD, f"h2_s{a.seed}{a.tag}.pkl"), dict(zip(ks, s_.tolist())))


# ---------------------------------------------------------------- 5. gop muon cot 1
def nap_h2(seeds, tag: str = "") -> dict:
    Hs = [pickle.load(open(os.path.join(CD, f"h2_s{s}{tag}.pkl"), "rb")) for s in seeds]
    return {k: float(np.mean([h[k] for h in Hs])) for k in Hs[0]}


def hang_so(v: dict, h2: dict, items: dict) -> dict:
    """{(lang, f 0-5): [sv, trung vi H2, p99 H2]} tren dinh >= 0,1 cot 1 cua tep THAT natvi / naten goc (vi bo VSS) fold != f (nhu ge.hs_en)."""
    import _p4 as P
    R = {"vi": [], "en": []}
    for i, sc in v.items():
        it = items.get(i)
        if not it or it["set"] not in C.NAT or it["cfg"] != "goc" or not it["real"] or (it["meta"]["lang"] == "vi" and it["meta"].get("source") == "vss"):
            continue
        c = np.asarray(sc, np.float32)[:, 1]
        for t in dinh(c):
            h = h2.get((i, int(t)))
            if h is not None and not np.isnan(h):
                R[it["meta"]["lang"]].append((it["fold"], P.lg_x(c[t]), h))
    out = {}
    for lg, r in R.items():
        r = np.array(r).reshape(-1, 3)
        for f in range(6):
            q = r[r[:, 0] != f] if len(r) else np.zeros((1, 3))
            q = q if len(q) >= 20 else (r if len(r) else np.zeros((1, 3)))   # smoke / qua it diem: dung ca cac fold
            out[(lg, f)] = [float(np.percentile(q[:, 1], 99) - np.median(q[:, 1])), float(np.median(q[:, 2])), float(np.percentile(q[:, 2], 99))]
    return out


def gop_cot(c: np.ndarray, i: str, h2: dict, H: list) -> np.ndarray:
    import score as S
    D = dinh(c); add = np.array([LAM * S.zs(h2[(i, int(t))], H) if not np.isnan(h2.get((i, int(t)), np.nan)) else np.nan for t in D])
    return S.gop(np.asarray(c, np.float32), D, add, G) if len(D) else np.asarray(c, np.float32)


def gop(a) -> None:
    items = C.items_nat(); h2 = nap_h2(a.seeds, a.htag)
    for s in SEEDS:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"h6ftbe3_{s}.pkl"), "rb")); H = hang_so(v, h2, items); out = {}; n = 0
        for i, sc in v.items():
            sc = np.asarray(sc, np.float32).copy(); it = items.get(i)
            if it and it["set"] in C.NAT:
                c = gop_cot(sc[:, 1], i, h2, H[(it["meta"]["lang"], it["fold"])]); n += int((np.abs(c - sc[:, 1]) > 0).any()); sc[:, 1] = c
            out[i] = sc
        print(f"gop {s}: hang so vi f0 {np.round(H[('vi', 0)], 3).tolist()} en f0 {np.round(H[('en', 0)], 3).tolist()}; {n} tep doi cot 1 -> "
              f"{C.save_oof(f'{a.ra}_{s}', out)}", flush=True)


# ---------------------------------------------------------------- 6. bo thuc te
COT = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]
NGOAI = ("p4_that_ngoai_", "p4_tepdai_dev_")
TREF = "FBGE_FTBE"


def tt_(a) -> None:
    B, tt = nap_tt()
    import v18
    v18.CD = CD; items = C.items_nat(); h2 = nap_h2(a.seeds, a.htag); ban = f"H2{a.tag}"
    H = hang_so(pickle.load(open(os.path.join(C.OOF_DIR, "h6ftbe_vft4v.pkl"), "rb")), h2, items); main0 = B.main

    def main_x():
        nat1, bo1 = B.nat, B.bo_diem                                      # da la ban v18 (FBGE_FTBE)

        def nat_(b):
            if b != ban:
                return nat1(b)
            out = {}
            for i, sc in nat1(TREF).items():
                sc = np.asarray(sc, np.float32).copy(); it = items.get(i)
                if it and it["set"] in C.NAT:
                    sc[:, 1] = gop_cot(sc[:, 1], i, h2, H[(it["meta"]["lang"], it["fold"])])
                out[i] = sc
            return out

        def bo_(b, bo):
            if b != ban:
                return bo1(b, bo)
            P_, tb = bo1(TREF, bo), tt.tep_bo(bo)
            for i, sc in P_.items():
                lg = str(tb[i][1].get("lang", ""))[:2]
                if lg in ("vi", "en"):
                    sc = np.asarray(sc, np.float32).copy(); sc[:, 1] = gop_cot(sc[:, 1], i, h2, H[(lg, int(tb[i][2]))]); P_[i] = sc
            return P_
        B.nat, B.bo_diem = nat_, bo_
        return main0()
    B.main = main_x
    md = os.path.join(KHO, a.md)
    v18.tt_bang(argparse.Namespace(md=a.md, bo=list(a.bo or BO_TT), ban=[TREF, ban], cong=[], tag=f"_h2{a.tag}"))
    rows = {}
    for ln in open(md, encoding="utf-8"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) == 11 and c[1] in (TREF, ban):
            rows[(c[0], c[1])] = [tuple(map(int, m.groups())) if (m := re.match(r"(\d+)/(\d+)=", x)) else None for x in c[3:]]
    tut, vu = [], []
    for (bo, b_), v in rows.items():
        if b_ != ban or (bo, TREF) not in rows:
            continue
        r0 = rows[(bo, TREF)]; dv = 0
        for j, nm in enumerate(COT):
            if v[j] is None or r0[j] is None or not v[j][1] or not r0[j][1]:
                continue
            d = v[j][0] / v[j][1] - r0[j][0] / r0[j][1]; dk = v[j][0] - r0[j][0]
            if ("vu oan" in nm and d > 0.02 and dk > 1) or ("vu oan" not in nm and d < -0.02 and dk < -1):
                tut.append(f"{bo} {nm}: {r0[j][0]}/{r0[j][1]} → {v[j][0]}/{v[j][1]}")
            if "vu oan" in nm and bo.startswith(NGOAI):
                dv += dk
        if bo.startswith(NGOAI) and dv > 1:
            vu.append(f"{bo}: +{dv}")
    ok = [("không ô nào tụt > 2 điểm % và > 1 tệp (vu oan: tăng)", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
          ("vu oan tệp thật ngoài (vi + en) không tăng > 1 tệp ở bộ nào", not vu, f"{len(vu)} bộ" + "".join(f"\n  - {x}" for x in vu))]
    qua = all(o for _, o, _ in ok)
    L = ["", f"**Cổng thực tế (đặt trước, BAO_h2_lien_mach §3): {ban} − {TREF}** (nền vft4v, cột 1 FTBE seed 0 + H2 seed {a.seeds} tại đỉnh ≥ 0,1, harness bao_kv τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{ban} thực tế: {'QUA' if qua else 'TRƯỢT'}**", ""]
    open(md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))
    json.dump({"qua": qua, "tut": tut, "vu": vu}, open(os.path.join(CD, f"CONG_tt{a.tag}.json"), "w"), ensure_ascii=False)


# ---------------------------------------------------------------- 7. cong cuoi
MET = ("7a", "7b", "10g", "10x", "11g", "vg", "v03")
REF = ("FBGME3_FTBE3", "gt_p4_ge_fbgme3f3_{s}_ns005")


def cong(a) -> None:
    TC = os.path.join(C.P4, "cache", "n1113_thuoc_cuoi")
    arms = [REF] + [tuple(x.split("=", 1)) for x in a.arms]
    R = {(nm, s): json.load(open(os.path.join(TC, f"cuoi_{p.format(s=s)}.json"))) for nm, p in arms for s in SEEDS}
    L = [f"# {a.tieu_de}", "", "Thước cuối (`tc.py --thuoc cuoi`, A2X @ 0,5 %/kênh; vi = (b) không VSS, en = naten). Ô = TB 3 nền (vg, v03 = tổng 3 nền) · dưới là vft4v / vft4vs1 / vft4vs2.", ""]
    for lg in ("vi", "en"):
        L += [f"**{lg}**", "", "| bản | " + " | ".join(MET) + " |", "|---|" + "---|" * len(MET)]
        for nm, _ in arms:
            c = []
            for k in MET:
                xs = [R[(nm, s)][lg][k] for s in SEEDS]; dm = k in ("vg", "v03")
                c.append((f"{np.sum(xs):.0f}" if dm else f"{np.mean(xs):.4f}") + "<br>" + " / ".join(f"{x:.0f}" if dm else f"{x:.3f}" for x in xs))
            L.append(f"| {nm} | " + " | ".join(c) + " |")
        L.append("")
    g = lambda nm, k, lg: np.array([R[(nm, s)][lg][k] for s in SEEDS], float)  # noqa: E731
    d = lambda nm, k, lg: g(nm, k, lg) - g(REF[0], k, lg)  # noqa: E731
    moi = arms[1][0]; lai = [lg for lg in ("vi", "en") if d(moi, "7b", lg).mean() >= 0.02]
    sd = lambda k, lg: " / ".join(f"{x:+.3f}" for x in d(moi, k, lg))  # noqa: E731
    ok = [("**7b vi TB ≥ +0,02 HOẶC 7b en TB ≥ +0,02**", bool(lai), f"vi {d(moi, '7b', 'vi').mean():+.4f} ({sd('7b', 'vi')}), en {d(moi, '7b', 'en').mean():+.4f} ({sd('7b', 'en')})"),
          ("lãi 7b dương ở ≥ 2/3 nền (ngôn ngữ đạt +0,02)", bool(lai) and all((d(moi, "7b", lg) > 0).sum() >= 2 for lg in lai), " · ".join(f"{lg}: {(d(moi, '7b', lg) > 0).sum()}/3" for lg in lai) or "-"),
          ("7a vi TB ≥ −0,005", d(moi, "7a", "vi").mean() >= -0.005, f"{d(moi, '7a', 'vi').mean():+.4f}"),
          ("vu oan natvi: vg vi (tổng 3 nền) ≤ +1", d(moi, "vg", "vi").sum() <= 1, f"{d(moi, 'vg', 'vi').sum():+.0f}"),
          ("vu oan natvi: v03 vi (tổng 3 nền) ≤ +1", d(moi, "v03", "vi").sum() <= 1, f"{d(moi, 'v03', 'vi').sum():+.0f}")]
    for nm, _ in arms[2:]:                                               # xac nhan: lai phai dung o tung seed H2 CHUA xem
        ok.append((f"seed chưa xem {nm}: Δ7b TB > 0 ở ngôn ngữ đạt", bool(lai) and all(d(nm, "7b", lg).mean() > 0 for lg in lai),
                   " · ".join(f"{lg} {d(nm, '7b', lg).mean():+.4f}" for lg in lai) or "-"))
    t = json.load(open(os.path.join(CD, f"CONG_tt{a.tag}.json")))
    ok.append(("bộ thực tế (bao_kv): không ô tụt > 2 điểm % và > 1 tệp; vu oan tệp thật ngoài ≤ +1 tệp / bộ", t["qua"], f"tụt {len(t['tut'])} ô, vu oan {len(t['vu'])} bộ (`{a.md_tt}`)"))
    qua = all(o for _, o, _ in ok)
    L += [f"**Cổng cuối (đặt trước, BAO_h2_lien_mach §3): {moi} − {REF[0]}**", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **{moi}: {'QUA' if qua else 'TRƯỢT'}**", ""]
    s = "\n".join(L); print(s); ghi(os.path.join(KHO, a.md), s + "\n")
    for f_ in ("QUA", "TRUOT"):
        if os.path.exists(os.path.join(CD, f_ + a.tag)):
            os.remove(os.path.join(CD, f_ + a.tag))
    open(os.path.join(CD, ("QUA" if qua else "TRUOT") + a.tag), "w").write(s)


# ---------------------------------------------------------------- selftest (CPU)
def selftest() -> None:
    x = np.r_[np.random.default_rng(0).normal(0, 0.3, SR), np.zeros(SR // 4), np.random.default_rng(1).normal(0, 0.3, SR)].astype(np.float32)
    P = khoang_lang(x); assert len(P) == 1 and abs(P[0][0] - 1.0) < 0.02 and abs(P[0][1] - 1.25) < 0.02, P
    y = np.arange(10 * SR, dtype=np.float32)
    l, r = cua(y, 5.0, True), cua(y, 5.0, False)
    assert len(l) == len(r) == int(W * SR) and l[-1] == 5 * SR - GAP * SR - 1 and r[0] == 5 * SR + GAP * SR
    assert len(cua(y, 0.5, True)) == int(0.45 * SR)
    rng = np.random.default_rng(0); Pz = np.array([[1.0, 1.3], [2.0, 2.2], [3.5, 3.9], [6.0, 6.4]])
    for _ in range(200):
        c = cat_nhom(rng, 8.0, Pz)
        assert c is not None and KMIN <= c[1] - c[0] <= KMAX and 0.6 <= c[0] and c[1] <= 7.4
        if c[2]:
            assert any(s <= c[0] <= e for s, e in Pz) and any(s <= c[1] <= e for s, e in Pz)
    X = [y, y]; D = Lo(X, [Pz, Pz], [{"lang": "vi", "dur": 10.0}, {"lang": "en", "dur": 10.0}], 0, 4)
    wins, trai, il, ir, yy = D[3]; w2, _, _, _, _ = D[3]
    assert len(wins) == 16 and all(np.array_equal(u, v) for u, v in zip(wins, w2)) and yy.sum() == 4 and len(il) == 12
    for g in range(4):                                                   # duong: L_a ket thuc truoc R_b bat dau >= KMIN + 2 GAP; am sinh doi: lien ke (khe 2 GAP)
        La, Ra, Lb, Rb = wins[4 * g:4 * g + 4]
        assert float(Ra[0]) - float(La[-1]) - 1 == 2 * int(GAP * SR) and float(Rb[0]) - float(Lb[-1]) - 1 == 2 * int(GAP * SR)
        assert float(Rb[0]) - float(La[-1]) >= (KMIN + 2 * GAP) * SR
    import score as S
    c = np.r_[np.full(10, 0.01), 0.3, np.full(10, 0.01), 0.05, np.full(5, 0.01)].astype(np.float32)
    o = gop_cot(c, "a", {("a", 10): 5.0, ("a", 21): 5.0}, [2.0, 0.0, 1.0])
    p = 1 / (1 + np.exp(-(np.log(0.3 / 0.7) + LAM * 2.0 * 5.0)))
    assert abs(o[10] - p) < 1e-5 and o[21] == c[21] and np.allclose(o[:9], c[:9]), o          # dinh < 0,1 giu nguyen
    assert np.allclose(S.zs(5.0, [2.0, 0.0, 1.0]), 10.0)
    print("h2 selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["ds", "hoc", "cham0", "diem", "cham", "gop", "tt", "cong", "selftest"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0])
    ap.add_argument("--tag", default=""); ap.add_argument("--lim", type=int, default=0); ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--G", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--nw", type=int, default=2)
    ap.add_argument("--ck", type=int, default=500); ap.add_argument("--nval", type=int, default=25)
    ap.add_argument("--ra", default="h2be3"); ap.add_argument("--md", default=""); ap.add_argument("--md_tt", default=""); ap.add_argument("--htag", default="")
    ap.add_argument("--bo", nargs="*", default=[]); ap.add_argument("--arms", nargs="+", default=[]); ap.add_argument("--tieu_de", default="N1118 H2")
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"ds": ds, "hoc": hoc, "cham0": cham0, "diem": diem, "cham": cham, "gop": gop, "tt": tt_, "cong": cong, "selftest": lambda a: selftest()}[a.cmd](a)
