# -*- coding: utf-8 -*-
"""q06_i8_day (lanes/P4/nghien_cuu_1111b/q06_i8_day.md): chong DAY DU (ZW + X0 + W + X, giai ma A2X) tren NEN INT8, 3 seed @ 0,5 %.
Chi import / goi lai ma co san (int8_ft4v, thanh_vien, wx, x0, zw); khong sua tep nao.
  trich --fold k --shard j --nshard m --tags ft4vs1 ft4vs2 [--limit n] [--cd dir]
        : than int8 chay MOT lan -> hs[0] -> moi dau FT-4v 12 tang int8 (nhu int8_ft4v.diem) -> <cd>/<tag>q_f{k}_s{j}of{m}.pkl
  gop   --tag ft4vs1 --nshard m : -> .tmp_v6/cache/boundary_oof_<tag>q_f{k}.pkl (tep MOI; nhu int8_ft4v.gop)
  day   --nen vft4vs1q --ra q06i8d_vft4vs1 [--g 0.1] : cot 0 vi = wh + zf (thanh_vien.gop), cot 0 en = W, cot 1 = X0; cong p nen >= g,
        dinh nen khop bang ung vien +-1 / +-2 khung -> oof/<ra>.pkl
  kiem  : day tren nen fp vft4v, g 0, khong khop lech -> phai TRUNG q02_zwx_vft4v (cot 0) va q03x0_vft4v (cot 1)
  bao   [--seeds ..] [--limit n] [--khong-3dong] --out md : nhu zw.py bao, arm fp (gt_p4_q02_zwxx0) vs int8 (gt_p4_q06i8d), giai ma A2X + cong CONG"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1111_q06_i8d")
SEEDS = {"vft4v": "vft4vq", "vft4vs1": "vft4vs1q", "vft4vs2": "vft4vs2q"}       # seed fp -> nen int8
OUT_MD = os.path.join(KHO, "experts", "P4", "dem", "N1111_Q06_I8_DAY.md")
CONG = {"7a_vi": -0.01, "10g_en": -0.01, "10g_vi": -0.01, "7b_vi": -0.02, "7b_en": -0.02, "v03_vi": 1}   # DAT TRUOC, moi seed


# ---------------------------------------------------------------- trich (CPU, khong import v6 cua kho truoc HT)
def diem_n(mq, Hs: dict, fx, y: np.ndarray) -> dict:
    """nhu int8_ft4v.diem nhung than (hs[0]) chay MOT lan cho moi dau trong Hs."""
    import torch
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    from v6.product.fthead import FTHead
    SR = I8.SR; n, L, ov = len(y), int(I8.CHUNK_S * SR), int(I8.OVL_S * SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    ps = {t: [] for t in Hs}
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=SR, return_tensors="pt").input_values
        with torch.no_grad():
            h0 = mq(x, output_hidden_states=True).hidden_states[0]
            for t, H in Hs.items():
                p = H.chunk_probs(h0); T = p.shape[0]
                a = 0 if ci == 0 else int(round(ov / 2 / SR / I8.DT))
                b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (SR // 50) + int(round(ov / 2 / SR / I8.DT))
                ps[t].append(p[a:b])
    return {t: FTHead.smooth_cols(np.concatenate(v)) for t, v in ps.items()}


def trich(fold: int, j: int, m: int, tags: list, limit: int, cd: str) -> None:
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    sys.path.insert(0, I8.HT)
    from v6.product.fthead import FTHead
    os.makedirs(cd, exist_ok=True)
    ds = I8.chia(I8.ds_tep(fold), j, m)[: limit or None]                 # boundary_oof_ft4v{,s1,s2}_f{k}: CUNG tap id (kiem 12/11)
    mq, L12, ln, fx = I8.nap()
    Hs = {t: FTHead(os.path.join(I8.CACHE, f"ft_{t}_f{fold}.pt"), L12, ln, int8=True) for t in tags}
    assert all(H.first == 0 and len(H.layers) == 12 for H in Hs.values())
    out, t0, dur = {t: {} for t in tags}, time.time(), 0.0
    for n, (i, w) in enumerate(ds):
        y = I8.doc(w); dur += len(y) / I8.SR
        for t, p in diem_n(mq, Hs, fx, y).items():
            out[t][i] = p.astype(np.float16)
        if n % 25 == 0:
            print(f"  {n}/{len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s", flush=True)
    for t in tags:
        p = os.path.join(cd, f"{t}q_f{fold}_s{j}of{m}.pkl")
        pickle.dump(out[t], open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print(f"trich fold {fold} shard {j}/{m} {tags}: {len(ds)} tep, {dur:.0f} s am, {time.time() - t0:.0f} s tuong")


def smoke_trich(cd: str) -> bool:
    """3 tep fold 0 phan 0/16: dau ft4v qua diem_n phai trung ft4vq cua q06 (cung than + dau); ft4vs1/2 int8 vs OOF fp nhu int8_ft4v.smoke."""
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    ok = True
    q06 = pickle.load(open(os.path.join(I8.CD, "ft4vq_f0_s0of16.pkl"), "rb"))
    for t in ("ft4v", "ft4vs1", "ft4vs2"):
        a = pickle.load(open(os.path.join(cd, f"{t}q_f0_s0of16.pkl"), "rb"))
        o = pickle.load(open(os.path.join(I8.CACHE, f"boundary_oof_{t}_f0.pkl"), "rb"))
        for i, v in a.items():
            q = np.asarray(v, np.float32); f = np.asarray(o[i], np.float32); T = min(len(q), len(f))
            c = float(np.corrcoef(q[:T, 0], f[:T, 0])[0, 1]) if f[:T, 0].std() > 0 else 1.0
            # tinh dung cua MA = dau ft4v trung bit voi q06; s1/s2 chi chan ckpt sai / rac (bug _l6: corr -0,15..0,09). Lech int8 that la DIEU DANG DO
            # (q06 seed 0: max|Δp| p99 0,53-0,63) nen khong dung nguong corr 0,85 cua int8_ft4v.smoke (smoke 1: ft4vs2 1 tep corr 0,718, max|Δp| 0,124)
            dm = float(np.abs(q[:T, 0] - f[:T, 0]).max()); good = (c >= 0.5 or dm <= 0.05) and abs(len(q) - len(f)) <= 2
            msg = f"{t} {i}: T {len(q)}/{len(f)} corr vs OOF fp {c:.3f} max|Δp| {dm:.4f}"
            if t == "ft4v":
                d6 = float(np.abs(q - np.asarray(q06[i], np.float32)).max()); good &= d6 <= 2e-3; msg += f"; vs ft4vq q06 max|Δ| {d6:.2e}"
            ok &= good; print(msg + (" OK" if good else " LECH"))
    return ok


def gop(tag: str, m: int) -> None:
    from experts.P4.n1111.q06_rtf import int8_ft4v as I8
    rows = []
    for k in range(5):
        orig = pickle.load(open(os.path.join(I8.CACHE, f"boundary_oof_{tag}_f{k}.pkl"), "rb"))
        ds = dict(I8.ds_tep(k)); new = {}
        for j in range(m):
            new.update(pickle.load(open(os.path.join(CD, f"{tag}q_f{k}_s{j}of{m}.pkl"), "rb")))
        thieu = sorted(set(ds) - set(new)); assert not thieu, f"fold {k}: thieu {len(thieu)} tep int8"
        dm = np.array([I8.lech(new[i], orig[i])[0] for i in new])
        out = dict(orig); out.update(new)
        p = os.path.join(I8.CACHE, f"boundary_oof_{tag}q_f{k}.pkl")
        pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        rows.append(f"| {tag} | {k} | {len(new)} | {len(orig) - len(new)} | {np.median(dm):.4f} | {np.percentile(dm, 99):.4f} | {dm.max():.4f} |")
    print("| tag | fold | tep int8 | tep giu fp | max\\|Δp\\| cot ghep: trung vi | p99 | max |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows))


# ---------------------------------------------------------------- day: W (en cot 0) + X0 (cot 1) tren nen da gop zipwh (vi cot 0)
def ap(c: np.ndarray, D, i: str, key: dict, add: np.ndarray, ok: np.ndarray, g: float, lgf, tol: bool, n: dict) -> np.ndarray:
    """doi c tai dinh D: p = sigmoid(logit(c[t]) + add[k]); hai khung ke cung ti le (nhu a1/wx/x0.gop); cong c[t] < g; khop +-1/+-2 neu tol."""
    nc = c.copy(); Ds = set(D.tolist())
    for t in D:
        k = key.get((i, int(t))); lech = 0
        for d in ((1, -1, 2, -2) if tol else ()):
            if k is not None:
                break
            k = key.get((i, int(t) + d)); lech = abs(d)
        if k is None or not ok[k]:
            n["thieu"] += 1; n["thieu_qua_cong"] += int(c[t] >= g); continue
        lt = lgf(np.array([c[t]]))[0]
        if c[t] < g:
            n["cong_bo"] += 1; n["max_bo"] = max(n["max_bo"], float(lt + add[k])); continue
        n["khop1" if lech == 1 else "khop2" if lech == 2 else "thay"] += 1
        p = 1 / (1 + np.exp(-(lt + add[k]))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c[t + d] * p / c[t], p)
    return nc


def day(nen: str, ra: str, g: float, tol: bool = True) -> str:
    sys.path.insert(0, KHO)
    from experts.P4 import common as C
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    from experts.P4.n1111.q02_req10_en import wx
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    from experts.P4.n1111.q06_rtf import thanh_vien as TV
    zw = f"q06i8d_zw_{nen}"
    TV.gop(nen, ["wh", "zf"], g, zw)                                     # vi cot 0: whisper + Zipformer (= zipwh khi g 0)
    v = pickle.load(open(os.path.join(C.OOF_DIR, f"{zw}.pkl"), "rb")); items = C.items_nat()
    # W: whisper A1 cho tep en (wx.gop), nen = cot 0 cua v (en = nen goc)
    ta = pickle.load(open(os.path.join(wx.CD, "ung.pkl"), "rb")); new = wx._nap("", len(ta["id"]))
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(ta["id"], ta["t"])])
    lv = A1._lg(pv); okw = (pv > 2e-4) & ~np.isnan(new) & ~ta["vi"]
    addw = wx.them(ta, new, lv, okw); keyw = {(i, int(t)): k for k, (i, t) in enumerate(zip(ta["id"], ta["t"]))}
    # X0: cot 1 (x0.gop), z theo fold tren ung vien tep that cua fold khac
    tx = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); P = np.load(os.path.join(X0.CD, "pred.npz"))
    p1 = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tx["id"], tx["t"])])
    l1 = X0.lg(p1); that = tx["real"] & (p1 >= X0.SAN); Z = np.full(len(p1), np.nan)
    for isvi in (True, False):
        L = tx["vi"] == isvi; ref = that & L & ~(tx["vss"] & isvi)
        z2 = X0.z_theo_fold(P["a2z"], l1, ref, tx["fold"])
        Z[L] = z2[L] if isvi else (0.5 * (X0.z_theo_fold(P["a1"], l1, ref, tx["fold"]) + z2))[L]
    addx, okx = X0.LAM * Z, ~np.isnan(Z); keyx = {(i, int(t)): k for k, (i, t) in enumerate(zip(tx["id"], tx["t"]))}
    nw = dict(thay=0, khop1=0, khop2=0, cong_bo=0, thieu=0, thieu_qua_cong=0, max_bo=-np.inf); nx = dict(nw); out = {}
    for i, s in v.items():
        it = items.get(i); s = np.asarray(s, np.float32).copy()
        if it is not None and it["meta"].get("lang") == "en" and it["set"] in C.NAT and it["cfg"] == "goc":
            s[:, 0] = ap(s[:, 0].copy(), A1.dinh(s[:, 0]), i, keyw, addw, okw, g, A1._lg, tol, nw)
        if i in tx["wav"]:
            s[:, 1] = ap(s[:, 1].copy(), X0.dinh(s[:, 1]), i, keyx, addx, okx, g, X0.lg, tol, nx)
        out[i] = s
    p = C.save_oof(ra, out)
    print(f"day {ra}: nen {nen}, g {g}, tol {tol}\n  W  (en cot 0): {nw}\n  X0 (cot 1)   : {nx}\n  -> {p}", flush=True)
    return p


def kiem() -> None:
    from experts.P4 import common as C
    day("vft4v", "q06i8d_kiem_vft4v", 0.0, tol=False)
    a = pickle.load(open(os.path.join(C.OOF_DIR, "q06i8d_kiem_vft4v.pkl"), "rb"))
    ok = True
    for col, ref in ((0, "q02_zwx_vft4v"), (1, "q03x0_vft4v")):
        b = pickle.load(open(os.path.join(C.OOF_DIR, f"{ref}.pkl"), "rb"))
        d = max(float(np.abs(a[i][:, col].astype(np.float32) - b[i][:, col].astype(np.float32)).max()) for i in b)
        ok &= d <= 1e-3 and set(a) == set(b)
        print(f"kiem cot {col} vs {ref}: {len(a)}/{len(b)} tep, max |Δ| {d:.2e}")
    print("KIEM_DAY_DAT" if ok else "KIEM_DAY_BAI")


# ---------------------------------------------------------------- bao
def bao(a) -> None:
    sys.path.insert(0, KHO)
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    from experts.P4.n1111.q02_req10_en import wx, zw  # noqa: F401  (zw: ba_dong ca vi + en)
    wx.ARMS = (("STACK", "gt_p4_q02_zwxx0_{s}_ns005", "A2X"), ("I8", "gt_p4_q06i8d_{s}_ns005", "A2X"))
    R, _db = {}, wx.do_bound
    wx.do_bound = lambda b, gms, limit=0: R.setdefault(b, _db(b, gms, limit))
    b = argparse.Namespace(seeds=a.seeds, limit=a.limit, smoke=False, out=a.out, ba=a.ba, dai=False)
    wx.bao(b)
    t = open(a.out, encoding="utf-8").read()
    t = t[t.index("\n## "):t.index("**Cổng đề xuất")]
    t = (t.replace("(vi (b): chỉ STACK và W+X vì W / X không đổi tệp vi; en: mọi arm)", "").replace("Δ so STACK", "Δ so fp")
         .replace("| STACK |", "| fp |").replace("| I8 |", "| int8 |").replace("_STACK —", "_fp —").replace("_I8 —", "_int8 —").replace("| STACK | I8 |", "| fp | int8 |"))
    L = [f"# N1111 Q06 I8 DAY — chồng đầy đủ (ZW + X0 + W + X, giải mã A1 + A2X) ở INT8 vs fp, 3 seed @ 0,5 % ({time.strftime('%d/%m %H:%M')}{'; SMOKE' if a.limit else ''})", "",
         "**fp** = `gt_p4_q02_zwxx0_<s>_ns005` (N1111_CHONG_DAYDU.md). **int8** = `gt_p4_q06i8d_<s>_ns005`: thân XLS-R + FT-4v 12 tầng int8, verify_v1 học lại trên int8 (`vft4v{,s1,s2}q`), "
         "thành viên (whisper A1 fp32, Zipformer A2Z fp32, W, X0) giữ nguyên mô hình / điểm ứng viên, λ 0,5, chỉ đổi nền, cổng G1 p nền ≥ 0,1, đỉnh khớp ±1 / ±2 khung. "
         "vi = (b) không VSS, en = toàn bộ naten; Δ so fp cùng seed, SE bootstrap 2 000 theo tệp. Mã `experts/P4/n1111/q06_i8_day/day.py`; ghi chép `lanes/P4/nghien_cuu_1111b/q06_i8_day.md`.", ""]
    # ---- cong dat truoc
    G = {}
    for s in a.seeds:
        f, q = R[f"gt_p4_q02_zwxx0_{s}_ns005"], R[f"gt_p4_q06i8d_{s}_ns005"]
        x = lambda r, lg, m: r[("A2X", 0.005, lg)][m]  # noqa: E731
        d = {"7a_vi": x(q, "vi", "7a") - x(f, "vi", "7a"), "10g_en": x(q, "en", "10g") - x(f, "en", "10g"), "10g_vi": x(q, "vi", "10g") - x(f, "vi", "10g"),
             "7b_vi": x(q, "vi", "7b") - x(f, "vi", "7b"), "7b_en": x(q, "en", "7b") - x(f, "en", "7b"), "v03_vi": x(q, "vi", "v03") - x(f, "vi", "v03")}
        se = {lg: KCD.dsel(q[("A2X", 0.005, lg)]["per"], f[("A2X", 0.005, lg)]["per"], f["fold"]) for lg in ("en", "vi")}
        G[s] = dict(d=d, se=se, r10=x(q, "en", "10g"), r10f=x(f, "en", "10g"), ok={k: (v <= CONG[k] if k == "v03_vi" else v >= CONG[k]) for k, v in d.items()},
                    vi=(x(q, "vi", "7a"), x(f, "vi", "7a"), x(q, "vi", "vg"), x(q, "vi", "v03"), x(f, "vi", "vg"), x(f, "vi", "v03"), x(q, "vi", "nt")),
                    b7=(x(q, "vi", "7b"), x(f, "vi", "7b"), x(q, "en", "7b"), x(f, "en", "7b")),
                    du=[q[("A2X", ff, "en")]["10g"] - f[("A2X", ff, "en")]["10g"] for ff in wx.BAND])
    L += ["## Cổng đặt trước (mỗi seed, int8 − fp cùng seed)", "",
          "Δ 7a vi ≥ −0,01 · Δ Req 10 ghép en / vi ≥ −0,01 · Δ 7b vi / en ≥ −0,02 · Δ vu oan (b) vi (ghép + xoá) ≤ +1. Kết luận: Req 10 ghép en int8 TB ≥ 0,78 và ≥ 2/3 seed ≥ 0,78.", "",
          "| seed | Req 10 ghép en fp → int8 (Δ, SE, fold +/−) | Req 10 ghép vi Δ (SE) | 7a vi fp → int8 | 7b vi fp → int8 | 7b en fp → int8 | vu oan (b) ghép/03 fp → int8 | đuôi en 0,2 / 1 / 2 % Δ | cổng |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s, g in G.items():
        e, vv = g["se"]["en"], g["se"]["vi"]; vi = g["vi"]; b7 = g["b7"]; bad = [k for k, o in g["ok"].items() if not o]
        L.append(f"| {s} | {g['r10f']:.3f} → **{g['r10']:.3f}** ({e[0]:+.4f}, {e[1]:.4f}, {e[2]}/{e[3]}) | {vv[0]:+.4f} ({vv[1]:.4f}) | {vi[1]:.3f} → {vi[0]:.3f} | {b7[1]:.3f} → {b7[0]:.3f} | "
                 f"{b7[3]:.3f} → {b7[2]:.3f} | {vi[4]}/{vi[5]} → {vi[2]}/{vi[3]} trên {vi[6]} | " + " / ".join(f"{z:+.3f}" for z in g["du"]) + f" | {'ĐẠT' if not bad else 'BẠI (' + ', '.join(bad) + ')'} |")
    r10 = [G[s]["r10"] for s in G]; k2 = max(1, round(2 * len(r10) / 3)); n78 = sum(z >= 0.78 for z in r10)
    tb = lambda j, key="vi": np.mean([G[s][key][j] for s in G])  # noqa: E731
    L += ["", f"- **Req 10 ghép en int8**: {' / '.join(f'{z:.3f}' for z in r10)} · TB **{np.mean(r10):.3f}** (fp TB {np.mean([G[s]['r10f'] for s in G]):.3f}); "
          f"{n78}/{len(r10)} seed ≥ 0,78 ⇒ **{'CÓ' if np.mean(r10) >= 0.78 and n78 >= k2 else 'KHÔNG'}** (TB ≥ 0,78 & ≥ {k2}/{len(r10)} seed)",
          f"- 7a vi TB fp {tb(1):.3f} → int8 {tb(0):.3f}; 7b vi TB {tb(1, 'b7'):.3f} → {tb(0, 'b7'):.3f}; 7b en TB {tb(3, 'b7'):.3f} → {tb(2, 'b7'):.3f}; "
          f"vu oan (b) 03 tổng {sum(G[s]['vi'][5] for s in G)} → {sum(G[s]['vi'][3] for s in G)}",
          f"- Cổng mỗi seed: **{'ĐẠT cả ' + str(len(G)) if all(all(G[s]['ok'].values()) for s in G) else 'BẠI'}** ({sum(all(G[s]['ok'].values()) for s in G)}/{len(G)} seed đạt)", ""]
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + t)
    print("\n".join(L)); print("->", a.out)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("buoc", choices=["trich", "smoke_trich", "gop", "day", "kiem", "bao"])
    ap_.add_argument("--fold", type=int, default=0); ap_.add_argument("--shard", type=int, default=0); ap_.add_argument("--nshard", type=int, default=8)
    ap_.add_argument("--limit", type=int, default=0); ap_.add_argument("--tags", nargs="+", default=["ft4vs1", "ft4vs2"]); ap_.add_argument("--tag", default="ft4vs1")
    ap_.add_argument("--cd", default=CD); ap_.add_argument("--nen", default="vft4vq"); ap_.add_argument("--ra", default=""); ap_.add_argument("--g", type=float, default=0.1)
    ap_.add_argument("--seeds", nargs="+", default=list(SEEDS)); ap_.add_argument("--out", default=OUT_MD); ap_.add_argument("--khong-3dong", dest="ba", action="store_false")
    a = ap_.parse_args()
    if a.buoc == "trich":
        trich(a.fold, a.shard, a.nshard, a.tags, a.limit, a.cd)
    elif a.buoc == "smoke_trich":
        print("SMOKE_TRICH_XANH" if smoke_trich(a.cd) else "SMOKE_TRICH_DO")
    elif a.buoc == "gop":
        gop(a.tag, a.nshard)
    elif a.buoc == "day":
        day(a.nen, a.ra, a.g)
    elif a.buoc == "kiem":
        kiem()
    else:
        bao(a)


if __name__ == "__main__":
    main()
