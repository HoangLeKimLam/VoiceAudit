# -*- coding: utf-8 -*-
"""q10 M2 (lanes/P4/nghien_cuu_1111b/q10_sota.md §5 M2, Long duyet 12/11): DAU NHAN BIET BIEN kieu BAM thay dau «TB r khung trai / phai»
cua whisper A1 (wh, a1.py) va Zipformer-vi A2 (zf, a2z.py). Than, cua so, bang ung vien / nhan / fold (ung.pkl), sieu tham so hoc: y nguyen
(chi goi lai a1 / a2z, KHONG sua). Dau moi:
  (i)  BE: nhanh bien khung (conv 3 -> 1 logit / khung), loss phu 0,5 * BCE, nhan bien = moc ghep that +-1 khung dau ra;
  (ii) BFA: 2 khoi attention 1 head d 256, bias = g * |C_i - C_j| (C = tong tich luy sigmoid(bien)) -> khung chu y cheo qua bien;
  (iii) pool co trong so (+-w khung quanh ung vien) + TB trai / phai / |hieu| (nhu dau cu) + max logit bien +-2 khung.
  hoc   --tv wh|zf --fold f [--steps N]     -> cache/n1111_q10_m2/<tv>/pred_f<f>.npy (hang: idx, logit)
  cong  --tv .. [--folds ..] [--nen ..]     : AUC ung vien vi + AUC duoi (p nen >= 0,5) moi vs cu; fold 0 / vft4v = cong A-0
  gop   --moi wh zf --ten _m2 --nen ..      : nhu a2z.gop --ban zipwh (lam 0,5 moi thanh vien), thanh vien trong --moi lay dau moi
  zwx   --ten _m2 --ra q10m2_zwx --nen ..   : nhu q02 zw.gop: q02_wx_<s>, thay dong vi bang m01_a2z_zipwh<ten>_<s>
  bao   --out <md> [--smoke --limit N]      : chong day du (gt_p4_q02_zwxx0) vs M2 (gt_p4_q10m2_zwxx0), 3 seed, @ 0,5 % + dai 0,2 / 1 / 2 %
  rtf | selftest"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..", "..")))
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as A2Z  # noqa: E402

CD1, CDZ = A1.CD, A2Z.CD                                                   # bang ung vien + cache cua so + du doan dau cu
CD = os.environ.get("M2_CD", os.path.join(C.P4, "cache", "n1111_q10_m2"))
HOP, LB = 320, 0.5
# T khung dau ra, buoc (khung 20 ms / khung ra), lech (khung ra q <-> 20 ms: s0 + lech + buoc * q), r (TB trai/phai nhu dau cu), w (pool +-)
TV = {"wh": dict(D=768, T=60, buoc=1, lech=0, r=5, w=10, lr=2e-5, bs=64, cu=CD1),
      "zf": dict(D=512, T=48, buoc=2, lech=2, r=3, w=5, lr=5e-5, bs=32, cu=CDZ)}
CONG = {"auc": -0.005, "duoi": 0.01}                                       # dat truoc (Long 12/11): so voi dau cu cung thanh vien, fold 0, vi
SEEDS = ("vft4v", "vft4vs1", "vft4vs2")
BAND = (0.002, 0.01, 0.02)
_NAP = A2Z.nap_pred                                                         # ban goc (gop() tam thay A2Z.nap_pred)


# ---------------------------------------------------------------- nhan bien khung
def bien(s0: np.ndarray, T: int, buoc: int, lech: int, g) -> np.ndarray:
    """(n, T) 0/1: khung ra q cua cua so bat dau s0 (khung 20 ms) cach moc ghep that <= 1 khung ra (ham thuan)."""
    g = np.asarray(g, np.float64)
    if not len(g):
        return np.zeros((len(s0), T), np.float32)
    f = (np.asarray(s0)[:, None] + lech + buoc * np.arange(T)[None]) * C.DT
    return (np.abs(f[..., None] - g).min(-1) <= buoc * C.DT + 1e-6).astype(np.float32)


def ung() -> dict:
    return pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb"))


def nhan_bien(tv: str, tab: dict) -> np.ndarray:
    p = os.path.join(CD, f"bien_{tv}.npy")
    if os.path.exists(p):
        return np.load(p)
    import soundfile as sf
    P = TV[tv]; items = C.items_nat(); mod = A1 if tv == "wh" else A2Z
    kz = np.load(os.path.join(CDZ, "kz.npy")) if tv == "zf" else None
    grp: dict = {}
    for r, i in enumerate(tab["id"]):
        grp.setdefault(i, []).append(r)
    B = np.zeros((len(tab["id"]), P["T"]), np.float32)
    for i, r in grp.items():
        r = np.array(r); _, st, kk = mod.cua_so(sf.info(items[i]["wav"]).frames, tab["t"][r]); s0 = st // HOP
        assert (s0 == tab["t"][r] - tab["k"][r]).all() if tv == "wh" else (A2Z.k_ra(kk) == kz[r]).all(), i   # khop cua so cua cache
        B[r] = bien(s0, P["T"], P["buoc"], P["lech"], C.joints2(items[i]["meta"])[0])
    os.makedirs(CD, exist_ok=True); np.save(p, B)
    print(f"nhan bien {tv}: {len(grp)} tep, khung duong {B.mean():.4f}, ung vien co bien {(B.max(1) > 0).mean():.3f}", flush=True)
    return B


# ---------------------------------------------------------------- mo hinh
def mo_hinh(tv: str, dev: str, nap: bool = True):
    import torch
    nn = torch.nn
    P = TV[tv]

    class Blk(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
            s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
            s.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
            s.g = nn.Parameter(torch.ones(1))

        def forward(s, x, cross):
            q, k, v = s.qkv(s.n1(x)).chunk(3, -1)
            x = x + s.o(torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=s.g * cross))
            return x + s.ff(s.n2(x))

    class Bam(nn.Module):
        def __init__(s, D, r, w, d=256, nb=2):
            super().__init__()
            s.r, s.w = r, w
            s.p = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, d))
            s.be = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.GELU(), nn.Conv1d(d, 1, 1))
            s.blk = nn.ModuleList([Blk(d) for _ in range(nb)])
            s.q = nn.Linear(d, 1)
            s.h = nn.Sequential(nn.Linear(4 * d + 1, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

        def forward(s, Z, k):
            x = s.p(Z); b = s.be(x.transpose(1, 2)).squeeze(1)              # (B, T) logit bien
            c = torch.sigmoid(b).cumsum(1); cross = (c[:, :, None] - c[:, None, :]).abs()
            for m in s.blk:
                x = m(x, cross)
            T = x.shape[1]; ar = torch.arange(T, device=x.device)[None]; r = s.r
            kc = k.clamp(r + 1, T - r - 2)[:, None]
            lm = ((ar >= kc - r) & (ar < kc)).float()[..., None]; rm = ((ar > kc) & (ar <= kc + r)).float()[..., None]
            le, ri = (x * lm).sum(1) / r, (x * rm).sum(1) / r
            dk = (ar - k.clamp(0, T - 1)[:, None]).abs()
            a = torch.softmax(s.q(x).squeeze(-1).masked_fill(dk > s.w, -1e4), 1)
            po = (a[..., None] * x).sum(1)
            bm = b.masked_fill(dk > 2, -1e4).max(1, keepdim=True).values
            return s.h(torch.cat([po, le, ri, (le - ri).abs(), bm], 1)).squeeze(1), b

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            s.b = A1.mo_hinh("cpu") if tv == "wh" else A2Z.mo_hinh("cpu", nap)
            del s.b.h                                                    # bo dau cu; than giu nguyen
            s.h = Bam(P["D"], P["r"], P["w"])

        def forward(s, x, k):
            if tv == "wh":
                Z = s.b.e(x).last_hidden_state
            else:                                                        # = a2z M.forward truoc dau
                xl = torch.full((x.shape[0],), x.shape[1], dtype=torch.int64, device=x.device)
                x, xl = s.b.encoder_embed(x, xl)
                Z, _ = s.b.encoder(x.permute(1, 0, 2), xl, torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device))
                Z = Z.permute(1, 0, 2)
            return s.h(Z, k)
    return M().to(dev)


def du_lieu(tv: str, tab: dict, mmap=None):
    if tv == "wh":
        return np.load(os.path.join(CD1, "mel.npy"), mmap_mode=mmap), tab["k"]
    return np.load(os.path.join(CDZ, "fb.npy"), mmap_mode=mmap), np.load(os.path.join(CDZ, "kz.npy"))


def hoc(a) -> None:
    import torch
    F = torch.nn.functional
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    P = TV[a.tv]; tab = ung(); Bl = torch.from_numpy(nhan_bien(a.tv, tab)); X, k = du_lieu(a.tv, tab); k = torch.tensor(k)
    tr = np.where(tab["fold"] != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mo_hinh(a.tv, dev); bs = P["bs"]
    opt = torch.optim.AdamW([{"params": m.b.parameters(), "lr": P["lr"]}, {"params": m.h.parameters(), "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[P["lr"], 1e-3], total_steps=steps, pct_start=0.1)
    y = torch.tensor(tab["y"], dtype=torch.float32); rng = np.random.default_rng(a.seed)
    m.train(); t0 = time.time(); st = 0; tot = np.zeros(2)
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // bs)):
            if st >= steps:
                break
            b = np.sort(b)
            o, bl = m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev))
            assert bl.shape[1] == Bl.shape[1], (bl.shape, Bl.shape)
            l1 = F.binary_cross_entropy_with_logits(o, y[b].to(dev)); l2 = F.binary_cross_entropy_with_logits(bl, Bl[b].to(dev))
            lo = l1 + LB * l2
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += (l1.item(), l2.item())
            if st % 200 == 0:
                print(f"  {a.tv} fold {a.fold} buoc {st}/{steps} loss ung vien {tot[0] / 200:.4f} bien {tot[1] / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True)
                tot[:] = 0
    m.eval(); out = np.zeros(len(te), np.float32); ob = np.zeros((len(te), Bl.shape[1]), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]
            o, bl = m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev))
            out[s:s + 128] = o.cpu().numpy(); ob[s:s + 128] = bl.cpu().numpy()
    os.makedirs(os.path.join(CD, a.tv), exist_ok=True)
    np.save(os.path.join(CD, a.tv, f"pred{a.tag}_f{a.fold}.npy"), np.stack([te, out]).astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, a.tv, f"m{a.tag}_f{a.fold}.pt"))
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    from sklearn.metrics import roc_auc_score
    vi = tab["vi"][te]; yy = tab["y"][te]; bt = Bl.numpy()[te][vi].ravel()
    au = lambda yy_, xx: roc_auc_score(yy_, xx) if len(np.unique(yy_)) == 2 else float("nan")  # noqa: E731
    print(f"{a.tv} fold {a.fold}: hoc {len(tr)}, du doan {len(te)}; AUC ung vien vi {au(yy[vi], out[vi]):.3f}, en {au(yy[~vi], out[~vi]):.3f}; "
          f"AUC bien khung vi {au(bt, ob[vi].ravel()):.3f}; {(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB")


def nap(tv: str, moi: bool, folds=range(5)) -> np.ndarray:
    return _NAP(os.path.join(CD, tv) if moi else TV[tv]["cu"], "", folds)


# ---------------------------------------------------------------- cong / AUC
def cong(a) -> None:
    """vi, khong (that & VSS), dinh cua nen (p > 2e-4): AUC ung vien moi vs cu; AUC duoi = chi ung vien p nen >= 0,5. Cong A-0 = fold 0, vft4v."""
    from sklearn.metrics import roc_auc_score
    tab = ung(); fm = np.isin(tab["fold"], a.folds) & tab["vi"] & ~(tab["real"] & tab["vss"])
    au = lambda yy, xx: roc_auc_score(yy, xx) if len(np.unique(yy)) == 2 else float("nan")  # noqa: E731
    for nen in a.nen:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if fm[j] else 0.0 for j, (i, t) in enumerate(zip(tab["id"], tab["t"]))])
        m = fm & (pv > 2e-4); hi = m & (pv >= 0.5); y = tab["y"]
        for tv in a.tv:
            n, o = nap(tv, True, a.folds), nap(tv, False, a.folds)
            r = dict(an=au(y[m], n[m]), ao=au(y[m], o[m]), dn=au(y[hi], n[hi]), do=au(y[hi], o[hi]), c=float(np.corrcoef(n[m], o[m])[0, 1]),
                     cv=float(np.corrcoef(n[m], A1._lg(pv[m]))[0, 1]))
            ok = r["an"] >= r["ao"] + CONG["auc"] and r["dn"] >= r["do"] + CONG["duoi"]
            print(f"| {tv} | fold {','.join(map(str, a.folds))} | {nen} | n {int(m.sum())} (dương {int(y[m].sum())}) | AUC ứng viên {r['an']:.3f} (cũ {r['ao']:.3f}, Δ {r['an'] - r['ao']:+.3f}; "
                  f"cổng ≥ {CONG['auc']:+.3f}) | AUC đuôi {r['dn']:.3f} (cũ {r['do']:.3f}, Δ {r['dn'] - r['do']:+.3f}; n {int(hi.sum())}; cổng ≥ {CONG['duoi']:+.3f}) | "
                  f"corr mới~cũ {r['c']:.2f} · ~nền {r['cv']:.2f} | {'ĐẠT' if ok else 'BẠI'} |")
            if ok:
                print(f"CONG_OK_{tv}")


# ---------------------------------------------------------------- gop (dung nguyen a2z.gop) + chong day du
def gop(a) -> None:
    orig = A2Z.nap_pred
    src = {A2Z.CD: ("zf", "zf" in a.moi), A2Z.CD1: ("wh", "wh" in a.moi)}
    A2Z.nap_pred = lambda cd, tag, folds=range(5): nap(*src[cd], folds)
    try:
        A2Z.gop(argparse.Namespace(ban="zipwh", tag=a.ten, tag1="", nen=a.nen))
    finally:
        A2Z.nap_pred = orig


def zwx(a) -> None:
    it = C.items_nat()
    for s in a.nen:
        w = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_wx_{s}.pkl"), "rb"))
        z = pickle.load(open(os.path.join(C.OOF_DIR, f"m01_a2z_zipwh{a.ten}_{s}.pkl"), "rb"))
        n = 0
        for i in w:
            if (it.get(i) or {}).get("meta", {}).get("lang") == "vi" and not np.array_equal(np.asarray(w[i]), np.asarray(z[i])):
                w[i] = z[i]; n += 1
        print(f"zwx {s}: thay {n} tep vi -> {C.save_oof(f'{a.ra}_{s}', w)}", flush=True)


# ---------------------------------------------------------------- bao (chinh thuc, tren bound ghep_thu)
ARMS = (("ĐẦY ĐỦ", "gt_p4_q02_zwxx0_{s}_ns005"), ("M2", "gt_p4_q10m2_zwxx0_{s}_ns005"))


def bao(a) -> None:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx
    sys.stdout.reconfigure(encoding="utf-8")
    G = {}
    for s in a.seeds:
        for nm, b in ARMS:
            G[(s, nm)] = wx.do_bound((ARMS[0][1] if a.smoke else b).format(s=s), {"A2X"}, a.limit)
    x_ = lambda s, nm, f, lg: G[(s, nm)][("A2X", f, lg)]  # noqa: E731
    f3 = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
    L = [f"## Chính thức @ 0,5 % ({time.strftime('%d/%m %H:%M')}{'; SMOKE' if a.smoke or a.limit else ''})", "",
         "Hai arm cùng giải mã A1 + A2X: **ĐẦY ĐỦ** = `gt_p4_q02_zwxx0_<s>_ns005` (đo lại trong job); **M2** = `gt_p4_q10m2_zwxx0_<s>_ns005` "
         "(chỉ dòng vi của cột ghép đổi). vi = (b) không VSS, en = toàn bộ naten. Δ Req 10 ghép: SE bootstrap 2 000 theo tệp.", ""]
    for s in a.seeds:
        fold = G[(s, "M2")]["fold"]
        L += [f"### {s}", "", "| arm | lang | 7a | 7b | Req 10 ghép (Δ, SE, fold +/−) | Req 10 xoá | Req 11 ghép | vu oan ghép / 03 trên tệp thật |", "|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for nm, _ in ARMS:
                x, r = x_(s, nm, 0.005, lg), x_(s, "ĐẦY ĐỦ", 0.005, lg)
                d = KCD.dsel(x["per"], r["per"], fold) if nm == "M2" else None
                L.append(f"| {nm} | {lg} | {f3(x['7a'])} | {f3(x['7b'])} | {f3(x['10g'])}" + (f" ({d[0]:+.4f}, {d[1]:.4f}, {d[2]}/{d[3]})" if d else "")
                         + f" | {f3(x['10x'])} | {f3(x['11g'])} | {x['vg']} / {x['v03']} trên {x['nt']} |")
        L += ["", "Dải đuôi vi — 7a · 7b · vu oan ghép / 03:", "", "| f03 | ĐẦY ĐỦ | M2 | Δ7a |", "|---|---|---|---|"]
        for f in BAND:
            c = [x_(s, nm, f, "vi") for nm, _ in ARMS]
            L.append(f"| {f:.1%} | " + " | ".join(f"{f3(x['7a'])} · {f3(x['7b'])} · {x['vg']}/{x['v03']}" for x in c) + f" | {c[1]['7a'] - c[0]['7a']:+.3f} |")
        L.append("")
    S = a.seeds; T = lambda nm, key, lg="vi", f=0.005: [x_(s, nm, f, lg)[key] for s in S]  # noqa: E731
    a0, a1 = T("ĐẦY ĐỦ", "7a"), T("M2", "7a"); v0, v1 = sum(T("ĐẦY ĐỦ", "vg")), sum(T("M2", "vg"))
    b0, b1 = np.mean(T("ĐẦY ĐỦ", "7b")), np.mean(T("M2", "7b"))
    rg = {lg: (np.mean(T("ĐẦY ĐỦ", "10g", lg)), np.mean(T("M2", "10g", lg))) for lg in ("vi", "en")}
    du = [np.mean([x_(s, "M2", f, "vi")["7a"] - x_(s, "ĐẦY ĐỦ", f, "vi")["7a"] for s in S]) for f in BAND]
    ok = {"7a TB ≥ +0,005": np.mean(a1) >= np.mean(a0) + 0.005, "không seed tụt > 0,005": min(np.subtract(a1, a0)) >= -0.005,
          "vu oan (b) tổng ≤ +1": v1 <= v0 + 1, "7b vi TB ≥ −0,01": b1 >= b0 - 0.01,
          "Req 10 ghép vi TB ≥ −0,005": rg["vi"][1] >= rg["vi"][0] - 0.005, "Req 10 ghép en TB ≥ −0,005": rg["en"][1] >= rg["en"][0] - 0.005}
    L += ["## Tổng hợp vi @ 0,5 % (3 seed) + cổng nhận (đặt trước)", "",
          "| arm | 7a vi s0 / s1 / s2 · TB | vu oan (b) ghép s0 / s1 / s2 · tổng | 7b vi TB | Req 10 ghép vi / en TB |", "|---|---|---|---|---|"]
    for nm, _ in ARMS:
        aa, vv = T(nm, "7a"), T(nm, "vg")
        L.append(f"| {nm} | {' / '.join(f'{x:.3f}' for x in aa)} · **{np.mean(aa):.3f}** | {' / '.join(map(str, vv))} · {sum(vv)} | {np.mean(T(nm, '7b')):.3f} | "
                 f"{np.mean(T(nm, '10g')):.3f} / {np.mean(T(nm, '10g', 'en')):.3f} |")
    L += ["", f"Δ7a vi theo seed: {' / '.join(f'{x:+.3f}' for x in np.subtract(a1, a0))} · TB {np.mean(a1) - np.mean(a0):+.3f}. "
          f"Dải đuôi Δ7a vi TB 0,2 / 1 / 2 %: {' / '.join(f'{x:+.3f}' for x in du)}.", "",
          "- " + " · ".join(f"{k} {'✅' if v else '❌'}" for k, v in ok.items()) + f" ⇒ **{'ĐẠT' if all(ok.values()) else 'BẠI'}**", ""]
    open(a.out, "a", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- RTF dau moi
def rtf(a) -> None:
    """cpu-s 1 luong: dau moi vs dau cu tren Z ngau nhien (B 8), x so ung vien / giay that (natvi, 400 tep) -> Delta RTF."""
    import torch
    torch.set_num_threads(1)
    tab = ung(); ids, cnt = np.unique(tab["id"][tab["vi"]], return_counts=True)
    cps = float(np.mean(cnt[:400] / np.array([len(C.frames(i)) * C.DT for i in ids[:400]])))
    for tv, P in TV.items():
        h = mo_hinh(tv, "cpu", nap=False).h.eval()
        old = torch.nn.Sequential(torch.nn.Linear(3 * P["D"], 256), torch.nn.GELU(), torch.nn.Linear(256, 1)).eval()
        Z = torch.randn(8, P["T"], P["D"]); k = torch.full((8,), P["T"] // 2); r = P["r"]

        def cu():
            ar = torch.arange(P["T"])[None]; kc = k.clamp(r + 1, P["T"] - r - 2)[:, None]
            le = (Z * ((ar >= kc - r) & (ar < kc)).float()[..., None]).sum(1) / r; ri = (Z * ((ar > kc) & (ar <= kc + r)).float()[..., None]).sum(1) / r
            return old(torch.cat([le, ri, (le - ri).abs()], 1))
        t = {}
        with torch.no_grad():
            for nm, fn in (("cu", cu), ("moi", lambda: h(Z, k))):
                fn(); c0 = time.process_time()
                for _ in range(100):
                    fn()
                t[nm] = (time.process_time() - c0) / 800
        print(f"RTF dau {tv}: moi {t['moi'] * 1e3:.3f} ms / ung vien, cu {t['cu'] * 1e3:.3f} ms (CPU 1 luong); {cps:.2f} ung vien / s that (natvi 400 tep) "
              f"-> Δ RTF {(t['moi'] - t['cu']) * cps:+.5f} cpu-s/s 1 luong, /4 nhan {(t['moi'] - t['cu']) * cps / 4:+.5f}; tham so dau {sum(p.numel() for p in h.parameters()) / 1e6:.2f} M")


def selftest() -> None:
    import torch
    torch.set_num_threads(1)
    B = bien(np.array([100, 0]), 60, 1, 0, [2.40]); assert B[0].nonzero()[0].tolist() == [19, 20, 21] and B[1].sum() == 0
    B = bien(np.array([100]), 48, 2, 2, [2.48]); assert B[0].nonzero()[0].tolist() == [10, 11, 12], B[0].nonzero()
    assert bien(np.array([0]), 5, 1, 0, []).sum() == 0
    rng = np.random.default_rng(0); x = (rng.normal(size=(2, int(2 * A2Z.WIN * 16000))) * 0.05).astype(np.float32)
    for tv, X in (("wh", A1.mel(A1.fe(), list(x[:, :A1.L]))), ("zf", A2Z.fbank(list(x))), ):
        m = mo_hinh(tv, "cpu"); m.train()
        o, b = m(torch.from_numpy(X.astype(np.float32)), torch.tensor([30, 5]) if tv == "wh" else torch.tensor([24, 3]))
        assert o.shape == (2,) and b.shape == (2, TV[tv]["T"]) and torch.isfinite(o).all(), (o.shape, b.shape)
        (o.sum() + b.sum()).backward()
        g = {n.split(".")[0] for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        assert g == {"b", "h"}, g
        print(f"{tv}: out {o.detach().numpy().round(3)}, T {b.shape[1]}, dau {sum(p.numel() for p in m.h.parameters()) / 1e6:.2f} M")
    print("m2 selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--tv", nargs="*", default=list(TV)); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--folds", type=int, nargs="*", default=[0]); ap.add_argument("--nen", nargs="*", default=["vft4v"])
    ap.add_argument("--moi", nargs="*", default=[]); ap.add_argument("--ten", default="_m2"); ap.add_argument("--ra", default="q10m2_zwx")
    ap.add_argument("--seeds", nargs="*", default=list(SEEDS)); ap.add_argument("--out", default=os.path.join(C.DEM, "N1111_Q10_M2.md"))
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "hoc":
        a.tv = a.tv[0]
    {"hoc": hoc, "cong": cong, "gop": gop, "zwx": zwx, "bao": bao, "rtf": rtf, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
