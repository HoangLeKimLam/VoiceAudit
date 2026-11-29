# -*- coding: utf-8 -*-
"""q01_7a_vi de xuat 2 (lanes/P4/nghien_cuu_1111b/q01_7a_vi.md §5–6): DAU 3 LOP (nen / ghep / xoa) cho thanh vien whisper A1 (wh) va
Zipformer-vi (zf). Cung bang ung vien / cache cua so / fold / sieu tham so voi a1.py / a2z.py (chi goi lai, KHONG sua); chi doi dau 1 -> 3 logit,
loss BCE(ghep) -> CE(nen 0 / ghep 1 / xoa 2; nhan xoa = yx cua ung.pkl).
Diem gop (DAT TRUOC): s_m = l_ghep - logsumexp(l_nen, l_xoa); gop nhu a2z.gop (s = logit(vft) + sum 0,5 * sv * z_m);
CHAN: o ung vien ma thanh vien m cho l_xoa >= l_ghep thi phan cong cua m bi chan tren 0 (min(add_m, 0)).
  hoc   --tv wh|zf --fold f [--steps N] [--tag T]  -> cache/n1111_q01_7a_vi/<tv>/pred<T>_f<f>.npy (hang: idx, l0, l1, l2)
  cong  : A-0 fold 0 (vi, khong VSS): AUC ghep >= 0,84 VA AUC ghep-vs-xoa tren ung vien gan moc (y | yx) >= 0,75, ca hai thanh vien
  cham  [--gia] [--seeds ..] : khung STACK trong bo nho (Ctx9 gt_p4_<seed>_ns005 + giai ma A1 + A2 <= 20 s), 3 seed, f03 0,3–0,75 %:
          STACK | W0+Z 2 lop (doi chung) | W3+Z3 3 lop chan (CHINH) | W3+Z3 khong chan -> N1111_Q01_3LOP.md + cong.
          --gia: thay 3 lop bang 2 lop (l0 = 0, l1 = logit, l2 = -20) -> phai tai lap W0+Z (0,805 seed 0) — kiem ma.
  gop   --nen ..  : oof/q01_3lop_<nen>.pkl (cot ghep vi thay theo diem CHINH) cho ghep_thu chinh thuc
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as A2Z  # noqa: E402

CD1 = os.path.join(C.P4, "cache", "n1111_m01_nen_vi")
CDZ = os.path.join(CD1, "a2z")
CD = os.path.join(C.P4, "cache", "n1111_q01_7a_vi")
OUT_MD = os.path.join(C.DEM, "N1111_Q01_3LOP.md")
LAM, NENS = 0.5, ("vft4v", "vft4vs1", "vft4vs2")
HP = {"wh": {"lr": 2e-5, "bs": 64}, "zf": {"lr": 5e-5, "bs": 32}}           # nhu a1.py / a2z.py
CONG = {"auc": 0.84, "auc_gx": 0.75}
FS = (0.003, 0.004, 0.005, 0.0075)


def nhan3(tab) -> np.ndarray:
    """0 nen, 1 ghep (y), 2 xoa (yx va khong y) (ham thuan)."""
    return np.where(tab["y"] == 1, 1, np.where(tab["yx"] == 1, 2, 0)).astype(np.int64)


def diem(L: np.ndarray) -> tuple:
    """L (n, 3) logit -> (s ghep-vs-con lai, chan = l_xoa >= l_ghep) (ham thuan)."""
    L = np.asarray(L, np.float64)
    return L[:, 1] - np.logaddexp(L[:, 0], L[:, 2]), L[:, 2] >= L[:, 1]


# ---------------------------------------------------------------- hoc
def mo_hinh(tv: str, dev: str):
    import torch
    m = A1.mo_hinh(dev) if tv == "wh" else A2Z.mo_hinh(dev)
    m.h[-1] = torch.nn.Linear(256, 3).to(dev)

    class M3(torch.nn.Module):                                           # boc lai: forward cua a1 / a2z goi .squeeze(1) -> (B, 3) giu nguyen
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, x, k):
            return self.m(x, k)
    return M3(m)


def hoc(a) -> None:
    import torch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(1)
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); y3 = torch.tensor(nhan3(tab))
    if a.tv == "wh":
        X = np.load(os.path.join(CD1, "mel.npy")); k = torch.tensor(tab["k"])
    else:
        X = np.load(os.path.join(CDZ, "fb.npy")); k = torch.tensor(np.load(os.path.join(CDZ, "kz.npy")))
    tr = np.where(tab["fold"] != a.fold)[0]; te = np.where(tab["fold"] == a.fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = mo_hinh(a.tv, dev); hp = HP[a.tv]; bs = hp["bs"]
    head = list(m.m.h.parameters()); hid = {id(p) for p in head}
    opt = torch.optim.AdamW([{"params": [p for p in m.parameters() if id(p) not in hid], "lr": hp["lr"]}, {"params": head, "lr": 1e-3}], weight_decay=0.01)
    steps = a.steps or a.epochs * ((len(tr) + bs - 1) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[hp["lr"], 1e-3], total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(a.seed); m.train(); t0 = time.time(); st = 0; tot = 0.0
    while st < steps:
        for b in np.array_split(rng.permutation(tr), max(1, len(tr) // bs)):
            if st >= steps:
                break
            b = np.sort(b)
            lo = torch.nn.functional.cross_entropy(m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev)), y3[b].to(dev))
            opt.zero_grad(); lo.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            st += 1; tot += lo.item()
            if st % 200 == 0:
                print(f"  {a.tv} fold {a.fold} buoc {st}/{steps} loss {tot / 200:.4f} ({(time.time() - t0) / 60:.1f} phut)", flush=True); tot = 0.0
    m.eval(); out = np.zeros((len(te), 3), np.float32)
    with torch.no_grad():
        for s in range(0, len(te), 128):
            b = te[s:s + 128]
            out[s:s + 128] = m(torch.from_numpy(np.asarray(X[b], np.float32)).to(dev), k[b].to(dev)).cpu().numpy()
    os.makedirs(os.path.join(CD, a.tv), exist_ok=True)
    np.save(os.path.join(CD, a.tv, f"pred{a.tag}_f{a.fold}.npy"), np.c_[te, out].astype(np.float64))
    torch.save(m.state_dict(), os.path.join(CD, a.tv, f"m{a.tag}_f{a.fold}.pt"))
    vram = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else 0
    print(f"{a.tv} fold {a.fold}: hoc {len(tr)}, du doan {len(te)}; {(time.time() - t0) / 60:.1f} phut; VRAM dinh {vram:.0f} MiB; " + _auc(tab, te, out))


def _auc(tab, te, L) -> str:
    from sklearn.metrics import roc_auc_score
    s, _ = diem(L); vi = tab["vi"][te] & ~(tab["real"][te] & tab["vss"][te]); y, yx = tab["y"][te], tab["yx"][te]
    gx = vi & ((y == 1) | (yx == 1))
    a = roc_auc_score(y[vi], s[vi]); b = roc_auc_score(y[gx], (L[:, 1] - L[:, 2])[gx]) if len(np.unique(y[gx])) == 2 else float("nan")
    return f"AUC ghep vi {a:.3f}; AUC ghep-vs-xoa (ung vien gan moc, vi) {b:.3f} (n {int(gx.sum())})"


def nap3(tv: str, tag: str = "", folds=range(5)) -> np.ndarray:
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); L = np.full((len(tab["id"]), 3), np.nan)
    for f in folds:
        x = np.load(os.path.join(CD, tv, f"pred{tag}_f{f}.npy")); L[x[:, 0].astype(int)] = x[:, 1:]
    return L


def cong(a) -> None:
    from sklearn.metrics import roc_auc_score
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); ok_all = True; L_ = []
    for tv in ("wh", "zf"):
        L = nap3(tv, a.tag, [0]); te = np.where(tab["fold"] == 0)[0]; s, _ = diem(L[te])
        vi = tab["vi"][te] & ~(tab["real"][te] & tab["vss"][te]); y, yx = tab["y"][te], tab["yx"][te]; gx = vi & ((y == 1) | (yx == 1))
        au, gxa = roc_auc_score(y[vi], s[vi]), roc_auc_score(y[gx], (L[te, 1] - L[te, 2])[gx])
        ok = au >= CONG["auc"] and gxa >= CONG["auc_gx"]; ok_all &= ok
        L_.append(f"| {tv} fold 0 | AUC ghép vi {au:.3f} (≥ {CONG['auc']}) | AUC ghép-vs-xoá gần mốc {gxa:.3f} (≥ {CONG['auc_gx']}; n {int(gx.sum())}) | {'ĐẠT' if ok else 'BẠI'} |")
    print("\n".join(L_)); print("CONG_OK" if ok_all else "CONG_BAI")


# ---------------------------------------------------------------- cham trong bo nho (khung STACK; nhu q01.py da tai lap 0,760 / 9)
def _ctx(seed):
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    ctx = F9.Ctx9(f"gt_p4_{seed}_ns005", f"gt_p4_{seed}_ns005", "h2", F.NAT_SETS, drop_real_src=("vss",))
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    ctx._vi = [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and src[i] != "vss"]
    ctx._vigoc = [i for i in ctx.ids if ctx.items[i]["set"] == "v6natvi" and ctx.items[i]["meta"].get("lang") == "vi"]
    ctx.ids = list(ctx._vi); ctx._PB0 = {i: ctx.PB[i][:, 0].copy() for i in ctx._vigoc}
    return ctx


def _add(tab, pv, mem):
    """mem [(diem, chan | None)] -> (lv, ok, add) nhu a2z.gop; chan: phan cong cua thanh vien <= 0."""
    lv = A1._lg(pv); ok = pv > 2e-4
    for x, _ in mem:
        ok &= ~np.isnan(x)
    thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok; add = np.zeros(len(lv))
    for f in range(5):
        r = thatvi & (tab["fold"] != f); mf = tab["fold"] == f; sv = np.percentile(lv[r], 99) - np.median(lv[r])
        for x, ch in mem:
            d = LAM * sv * (x[mf] - np.median(x[r])) / (np.percentile(x[r], 99) - np.median(x[r]))
            if ch is not None:
                d = np.where(ch[mf], np.minimum(d, 0.0), d)
            add[mf] += d
    return lv, ok, add


def _cot(c0, i, key, lv, ok, add) -> np.ndarray:
    """cot ghep moi cua mot tep (nhu a1.gop / a2z.gop) (ham thuan)."""
    nc = c0.copy(); D = A1.dinh(c0); Ds = set(D.tolist())
    for t in D:
        k = key.get((i, int(t)))
        if k is None or not ok[k]:
            continue
        p = 1 / (1 + np.exp(-(lv[k] + add[k]))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc


def _dat(ctx, v, key, tab, pv, mem):
    for i in ctx._vigoc:
        ctx.PB[i][:, 0] = ctx._PB0[i]
    if mem:
        lv, ok, add = _add(tab, pv, mem)
        for i in ctx._vigoc:
            nc = _cot(np.asarray(v[i][:, 0], np.float32), i, key, lv, ok, add); n = min(len(nc), len(ctx.PB[i])); ctx.PB[i][:n, 0] = nc[:n]
    for i in ctx.real:
        ctx.mb[i] = ctx.PB[i][:, :2].max(0)
    ctx._th.clear(); ctx._r3.clear(); ctx.__dict__.pop("_cap", None)


def _recs(ctx, f03):
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KC
    ctx._r3.clear(); u1 = KC.patch_a1(); uc = KC.patch(KC.Q2 if abs(f03 - 0.005) < 1e-9 else f03 / 4)
    try:
        return [r for r in ctx.records(f03, 0.005, 0.0025, 0.0, ids=ctx._vi) if r["set"] == "v6natvi"]
    finally:
        uc(); u1()


def _chi(rs) -> dict:
    from v6.natural import req_check as RC
    m = RC.metrics(rs); that = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
    t = [{RC.row_type(x) for x in r["rows"]} for r in that]; sx = 0
    for r in rs:                                                         # dong ghep sai o moi xoa (<= 0,5 s), tep sua
        if r["expected"] == "01" or RC.constraint_reasons(r) is not None:
            continue
        ed = list(r["_m"].get("edits") or []); rows = RC.live_rows(r)
        tg = [e for e in ed if RC.edit_type(e) == "ghep" and RC.is_segment(e)]; tx = [e for e in ed if RC.edit_type(e) == "xoa" and RC.is_segment(e)]
        for x in rows:
            if RC.row_type(x) == "ghep" and RC.is_segment(x) and not any(RC.seg_match(e, x, "ghep") for e in tg) \
                    and any(RC.joint_dist(RC.joint_of(e), x) <= 0.5 for e in tx):
                sx += 1
    return {"7a": float(m["7a"]), "P": float(m["7a_P"]), "R": float(m["7a_R"]), "7b": float(m["7b"]), "fa": sum(bool(s & {"ghep", "xoa"}) for s in t), "sx": sx}


def _boot(rs_a, rs_b, B=2000) -> tuple:
    """Delta 7a vi (b - a), SE bootstrap cum nguoi noi."""
    from v6.natural import req_check as RC
    def sums(rs):
        out = {}
        for r in rs:
            if RC.constraint_reasons(r) is None:
                c = RC.contrib(r); out[r["id"]] = (str(r["_g"]), np.array([c[k] for k in ("tp_ghep", "fp_ghep", "hr_ghep", "nr_ghep")]))
        return out
    A, Bb = sums(rs_a), sums(rs_b); cl = sorted({g for g, _ in A.values()}); ci = {c: k for k, c in enumerate(cl)}
    Ma, Mb = np.zeros((len(cl), 4)), np.zeros((len(cl), 4))
    for i, (g, v) in A.items():
        Ma[ci[g]] += v; Mb[ci[g]] += Bb[i][1]
    f1 = lambda s: (lambda P, R: 2 * P * R / (P + R))(s[0] / (s[0] + s[1]), s[2] / s[3])  # noqa: E731
    W = np.random.default_rng(0).multinomial(len(cl), np.ones(len(cl)) / len(cl), size=B).astype(float)
    d = np.array([f1(w @ Mb) - f1(w @ Ma) for w in W])
    return f1(Mb.sum(0)) - f1(Ma.sum(0)), float(d.std())


def _ban(gia: bool, tag: str) -> dict:
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb"))
    W0, Z = A1.nap_pred(""), A2Z.nap_pred(CDZ, "")
    if gia:                                                              # kiem ma: 3 lop gia tu 2 lop -> phai ra dung W0+Z
        W3 = np.c_[np.zeros_like(W0), W0, np.full_like(W0, -20.0)]; Z3 = np.c_[np.zeros_like(Z), Z, np.full_like(Z, -20.0)]
    else:
        W3, Z3 = nap3("wh", tag), nap3("zf", tag)
    (sw, cw), (sz, cz) = diem(W3), diem(Z3)
    return {"STACK": [(W0, None)], "W0+Z 2 lớp": [(W0, None), (Z, None)],
            "W3+Z3 3 lớp chặn (CHÍNH)": [(sw, cw), (sz, cz)], "W3+Z3 3 lớp không chặn": [(sw, None), (sz, None)]}


def cham(a) -> None:
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    B = _ban(a.gia, a.tag); R = {}; L = []
    for seed in a.seeds:
        ctx = _ctx(seed); v = pickle.load(open(os.path.join(C.OOF_DIR, f"{seed}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        rs05 = {}
        for nm, mem in B.items():
            if a.gia and "3 lớp" not in nm and nm != "W0+Z 2 lớp":
                continue
            _dat(ctx, v, key, tab, pv, mem)
            for f in (FS if not a.gia else (0.005,)):
                rs = _recs(ctx, f); R[(seed, nm, f)] = _chi(rs)
                if f == 0.005:
                    rs05[nm] = rs
                c = R[(seed, nm, f)]
                print(f"  [{seed}] {nm} f03 {f:.4f}: 7a {c['7a']:.3f} P {c['P']:.3f} R {c['R']:.3f} 7b {c['7b']:.3f} vu oan (b) {c['fa']} ghép-ở-mối-xoá {c['sx']}", flush=True)
        if not a.gia:
            for nm in ("W0+Z 2 lớp", "W3+Z3 3 lớp chặn (CHÍNH)"):
                R[(seed, nm, "boot")] = _boot(rs05["STACK"], rs05[nm])
        del ctx
    if a.gia:
        return
    _bang(R, a.seeds)


def _bang(R, seeds) -> None:
    ns = ["STACK", "W0+Z 2 lớp", "W3+Z3 3 lớp chặn (CHÍNH)", "W3+Z3 3 lớp không chặn"]
    L = [f"# N1111 q01 — đầu 3 lớp (nền / ghép / xoá) cho whisper A1 + Zipformer, gộp muộn vi, khung STACK trong bộ nhớ ({time.strftime('%d/%m %H:%M')}, job tự ghi)",
         "Khung: Ctx9 gt_p4_<seed>_ns005 + giải mã học A1 + A2 ≤ 20 s (kenh_cap_dai.patch_a1 / patch), cột ghép vi thay như a2z.gop (λ 0,5 / thành viên, đặt trước).",
         "Điểm 3 lớp (đặt trước): s = l_ghép − logsumexp(l_nền, l_xoá); CHẶN: thành viên có l_xoá ≥ l_ghép tại ứng viên → phần cộng ≤ 0. "
         "Đối chứng 2 lớp chính thức (không khung A1/A2): N1111_M01_A2Z.md (job 30_m01_a2z_cham).", "",
         "| seed | bản | f03 | 7a vi (b) | P | R | 7b vi | vu oan (b) 03 | dòng ghép ở mối xoá |", "|---|---|---|---|---|---|---|---|---|"]
    for s in seeds:
        for nm in ns:
            for f in FS:
                c = R.get((s, nm, f))
                if c:
                    L.append(f"| {s} | {nm} | {f:.2%} | {c['7a']:.3f} | {c['P']:.3f} | {c['R']:.3f} | {c['7b']:.3f} | {c['fa']} | {c['sx']} |")
    L += ["", "Δ 7a vi @ 0,5 % so STACK cùng seed (SE bootstrap cụm người 2 000 lần):"]
    for s in seeds:
        L.append(f"- {s}: " + " · ".join(f"{nm} {R[(s, nm, 'boot')][0]:+.4f} (SE {R[(s, nm, 'boot')][1]:.4f})" for nm in ("W0+Z 2 lớp", "W3+Z3 3 lớp chặn (CHÍNH)")))
    # ---- cong dat truoc (q01_7a_vi.md §6, de xuat 2) ----
    C3, C2, ST = "W3+Z3 3 lớp chặn (CHÍNH)", "W0+Z 2 lớp", "STACK"
    def cung_vu_oan(s, nm):                                             # 7a tot nhat o f03 co vu oan (b) <= STACK @ 0,5 %
        lim = R[(s, ST, 0.005)]["fa"]; v = [R[(s, nm, f)]["7a"] for f in FS if R[(s, nm, f)]["fa"] <= lim]
        return max(v) if v else float("nan")
    tb = lambda nm, k: float(np.mean([R[(s, nm, 0.005)][k] for s in seeds]))  # noqa: E731
    d_cv = [cung_vu_oan(s, C3) - R[(s, ST, 0.005)]["7a"] for s in seeds]
    g = {
        "1 cùng vu oan: 7a > STACK 3/3 seed và TB Δ ≥ +0,03": all(x > 0 for x in d_cv) and np.mean(d_cv) >= 0.03,
        "1b Δ − 2SE > 0 ở ≥ 2/3 seed": sum(R[(s, C3, "boot")][0] - 2 * R[(s, C3, "boot")][1] > 0 for s in seeds) >= 2,
        "3 vu oan (b) Σ ≤ Σ STACK": sum(R[(s, C3, 0.005)]["fa"] for s in seeds) <= sum(R[(s, ST, 0.005)]["fa"] for s in seeds),
        "4 7b vi TB ≥ STACK − 0,005": tb(C3, "7b") >= tb(ST, "7b") - 0.005,
        "dòng ghép ở mối xoá ≤ STACK + 3 mỗi seed": all(R[(s, C3, 0.005)]["sx"] <= R[(s, ST, 0.005)]["sx"] + 3 for s in seeds),
        "7a vi TB ≥ (W0+Z 2 lớp) − 0,002": tb(C3, "7a") >= tb(C2, "7a") - 0.002,
    }
    ok = all(g.values())
    dat = tb(C3, "7a") >= 0.80 and sum(R[(s, C3, 0.005)]["7a"] >= 0.80 for s in seeds) >= 2
    L += ["", "## Cổng đặt trước (q01_7a_vi.md §6, đề xuất 2; @ 0,5 %, so STACK cùng seed)"] + [f"- {k}: {'đạt' if v else 'TRƯỢT'}" for k, v in g.items()]
    L += [f"- (chưa đo trong job này: Req 10 / 11 vi, tệp dài, T4.5, RTF — xem phần chính thức bên dưới / q06)",
          f"**CỔNG: {'ĐẠT' if ok else 'BẠI'}** · 7a vi CHÍNH @ 0,5 %: " + " / ".join(f"{R[(s, C3, 0.005)]['7a']:.3f}" for s in seeds)
          + f" (TB {tb(C3, '7a'):.3f}; STACK {tb(ST, '7a'):.3f}; 2 lớp {tb(C2, '7a'):.3f}) · 7b TB {tb(C3, '7b'):.3f} (STACK {tb(ST, '7b'):.3f}) · "
          + f"7a vi ≥ 0,80 (TB và ≥ 2/3 seed): {'ĐẠT' if dat else 'CHƯA'}"]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[-12:]))
    json.dump({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in R.items()}, open(os.path.join(CD, "cham.json"), "w"), default=float)
    open(os.path.join(CD, "cong_cham.txt"), "w").write(("CONG_OK" if ok else "CONG_BAI") + "\n")


# ---------------------------------------------------------------- OOF cho ghep_thu chinh thuc
def gop(a) -> None:
    tab = pickle.load(open(os.path.join(CD1, "ung.pkl"), "rb")); items = C.items_nat()
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    mem = _ban(False, a.tag)["W3+Z3 3 lớp chặn (CHÍNH)"]
    for nen in a.nen:
        v = pickle.load(open(os.path.join(C.OOF_DIR, f"{nen}.pkl"), "rb"))
        pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
        lv, ok, add = _add(tab, pv, mem); out = {}
        for i, s in v.items():
            it = items.get(i); s = np.asarray(s, np.float32).copy()
            if it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc":
                s[:, 0] = _cot(s[:, 0].copy(), i, key, lv, ok, add)
            out[i] = s
        print(f"gop {nen} -> {C.save_oof(f'q01_3lop_{nen}', out)}")


def selftest() -> None:
    L = np.array([[0.0, 2.0, -20.0], [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]])
    s, ch = diem(L)
    assert abs(s[0] - (2 - np.logaddexp(0, -20))) < 1e-9 and ch.tolist() == [False, True, True]
    tab = {"y": np.array([1, 0, 0, 1]), "yx": np.array([0, 1, 0, 1])}
    assert nhan3(tab).tolist() == [1, 2, 0, 1]
    c0 = np.array([0.0, 0.1, 0.5, 0.1, 0.0], np.float32)
    nc = _cot(c0, "x", {("x", 2): 0}, np.array([0.0]), np.array([True]), np.array([2.0]))
    assert abs(nc[2] - 1 / (1 + np.exp(-2))) < 1e-6 and abs(nc[1] - min(0.1 * nc[2] / 0.5, nc[2])) < 1e-6
    print("lop3 selftest dat")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--tv", default="wh", choices=("wh", "zf")); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=""); ap.add_argument("--gia", action="store_true"); ap.add_argument("--seeds", nargs="*", default=list(NENS))
    ap.add_argument("--nen", nargs="*", default=list(NENS))
    a = ap.parse_args()
    {"hoc": hoc, "cong": cong, "cham": cham, "gop": gop, "selftest": lambda a: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
