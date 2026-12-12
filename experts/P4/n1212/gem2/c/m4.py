# -*- coding: utf-8 -*-
"""GEM2-C M4 (Gemini vong 2 PP4; cach do khoa truoc so o lanes/P4/moi_0612/BAO_GEM2_C.md). Cham/a1r/pb/rec CHAY TRONG CAY VA_i8du; chac/mk1 o KHO GOC.
  emb   (GPU, cay) than w2v-BERT 2.0 + LoRA-soup W6B2 3 seed (fold CUA HANG) tren hang (a) tam_b2 -> 4 lat [trai 200, tam 80, phai 200 ms] -> emb.npz
  hoc   (CPU, cay) dau co chai D->64->1 + Mixup duoi 01, loss cap top-tail (script goc, giu y) hoc trong fold -> oof_ft_m4<V>.npy (vi = dau, en = m3)
  a1r / pb / rec (cay) nhu pp5_bound, bound gt_p4_w6b2m3mulcqgw4_<GTAG>_<s>_ns005
  chac  (kho) LEN (vi LEN7V-R1, en LEN2) + MK1 vi (W45) -> cache/n1212_gem2_c/<GTAG>/rec_<lg>_<s>.pkl ; bang -> n1212/gem2/c/out/m4_<GTAG>.md"""
import argparse, json, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE)))))
sys.path.insert(0, KHO)
GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
S3 = ("vft4v", "vft4vs1", "vft4vs2"); SFX = ("", "_s1", "_s2"); TAG = os.environ.get("GTAG", "x"); BND = "gt_p4_w6b2m3mulcqgw4_" + TAG + "_{s}_ns005"
CD = os.path.join(KHO, "experts", "P4", "cache", "n1212_gem2_c"); YCD = os.path.join(CD, TAG)
HW, LS, CS = 25, 10, 2                                   # cua_so +-25 khung; lat ben 10 khung (200 ms), lat tam 4 khung (80 ms)


def emb(a):
    import torch
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1211", "gem", "c"))
    assert (os.environ.get("FT8_K"), os.environ.get("FT8_DOAN"), os.environ.get("FT8_TAM"), os.environ.get("FT8_ONLINE")) == ("6", "6", "0.75", "1")
    import ssl_ft8 as S8, ssl_lon as SL, pp5_bound as PB
    torch.set_num_threads(2); dev = "cuda"
    T = S8.nap_tam(); A = T["nhom"] == "a"; n = int(A.sum()); assert A[:n].all()
    _, P, lay = S8.truc_tuyen(T, n, dev); fold = T["fold"][:n]
    layers, _h = S8.mo_hinh(dev, torch.float16); layers.eval(); del _h
    E = np.zeros((n, 4, 1024), np.float16); Z = np.full(n, np.nan, np.float32); WL = {}; t0 = time.time()
    for f in range(5):
        M = [{k: v.to(dev) for k, v in m.items()} for m in PB.nap_ck(f)]; PB.soup(layers, M)
        H = []
        for m in M:
            h = SL.dau(len(S8.TAKE), 1024).to(dev).eval(); h.load_state_dict({k[2:]: v for k, v in m.items() if k.startswith("H.")}); H.append(h)
        wl = torch.stack([torch.softmax(h.w.detach().float(), 0) for h in H]).mean(0); WL[f] = wl.cpu().numpy().round(4).tolist()
        te = np.where(fold == f)[0]
        with torch.no_grad(), torch.autocast(dev, torch.float16, cache_enabled=False):
            for i in range(0, len(te), 32):
                b = te[i:i + 32]; c = S8.cua_so(S8.chay_tren(layers, lay(b)), P[b]).float()          # (B, 4, 51, D)
                Z[b] = np.mean([h(c).float().cpu().numpy() for h in H], 0)                          # kiem: = than soup + TB 3 dau (gsp)
                x = (wl[None, :, None, None] * c).sum(1)                                            # (B, 51, D)
                sl = [x[:, HW - LS - CS:HW - CS].mean(1), x[:, HW - CS:HW + CS].mean(1), x[:, HW + CS:HW + CS + LS].mean(1)]
                E[b, :3] = torch.stack(sl, 1).cpu().numpy(); E[b, 3] = (sl[2] - sl[0]).cpu().numpy()
        print(f"fold {f}: {len(te)} hang, trong so tang {WL[f]}, {time.time() - t0:.0f}s", flush=True)
    os.makedirs(CD, exist_ok=True); np.savez(os.path.join(CD, "emb.npz"), E=E, z_soup=Z, id=T["id"][:n], fold=fold)
    g = np.load(os.path.join(S8.CD, "oof_ft_w6b2gsp.npy"))[:n]; m3 = np.load(os.path.join(S8.CD, "oof_ft_w6b2m3.npy"))[:n]
    print(f"kiem nap: corr z_soup vs gsp {np.corrcoef(Z, g)[0, 1]:.5f} (max|d| {np.abs(Z - g).max():.3f}), vs m3 {np.corrcoef(Z, m3)[0, 1]:.4f}; XONG {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ hoc (giu y script goc step0_v2_m4_frozen_tail_head.py)
def du_lieu():
    from experts.P4 import common as C
    from v6.natural import req_check as RC
    u = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1113_h6i8/ung.pkl"), "rb")); n = len(u["id"])
    T = pickle.load(open(os.path.join(KHO, "experts/P4/cache/n1120_b2/tam_b2.pkl"), "rb")); assert (T["id"][:n] == u["id"]).all()
    d = np.load(os.path.join(CD, "emb.npz")); assert (d["id"] == u["id"]).all() and (d["fold"] == u["fold"]).all()
    X = d["E"].astype(np.float32).reshape(n, -1)
    base = np.load(os.path.join(KHO, "experts/P4/cache/n1118_vong/ft8/oof_ft_w6b2m3.npy"))[:n].astype(np.float32)
    it = C.items_nat(); y = T["y"][:n] == 1; cf = np.full(n, np.nan)
    for k in np.where(y)[0]:                                                   # cross-fade cua MOI XOA gan de cu nhat
        ed = [e for e in it[u["id"][k]]["meta"].get("edits") or [] if RC.edit_type(e) == "xoa"]
        if ed:
            e = min(ed, key=lambda e: abs(RC.joint_of(e) - T["tc"][k])); cf[k] = float(e.get("fade_ms") or 0)
    return u, X, base, y, cf


def tail_loss(sp, wp, sn, margin=1.0, temp=0.5):
    import torch
    diff = (margin + sn[None, :] - sp[:, None]) / temp
    per = temp * (torch.logsumexp(diff, 1) - np.log(max(1, sn.numel())))
    return (per * wp).sum() / (wp.sum() + 1e-8)


def hoc1(Xtr, btr, pos, wpos, neg, Xte, bte, ep=80, lr=1e-3, mix=0.4):
    import torch
    nn = torch.nn
    torch.manual_seed(42)
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    xp, bp, wp = t((Xtr[pos] - mu) / sd), t(btr[pos]), t(wpos); xn, bn = t((Xtr[neg] - mu) / sd), t(btr[neg])

    class Dau(nn.Module):
        def __init__(s, d):
            super().__init__(); s.net = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.4), nn.Linear(d, 64), nn.GELU(), nn.Dropout(0.4), nn.Linear(64, 1)); s.a = nn.Parameter(torch.tensor(1.0))

        def forward(s, x, b):
            return s.a * b + s.net(x).squeeze(-1)
    m = Dau(Xtr.shape[1]); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2); duong = []
    for e in range(ep):
        m.train(); opt.zero_grad()
        pm = torch.randperm(len(xn)); lam = torch.distributions.Beta(mix, mix).sample((len(xn), 1))
        xm = lam * xn + (1 - lam) * xn[pm] + 0.05 * torch.randn_like(xn); bm = lam[:, 0] * bn + (1 - lam[:, 0]) * bn[pm]
        loss = tail_loss(m(xp, bp), wp, torch.cat([m(xn, bn), m(xm, bm)])); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); duong.append(float(loss))
    m.eval()
    with torch.no_grad():
        le = float(tail_loss(m(xp, bp), wp, m(xn, bn))); pr = m(t((Xte - mu) / sd), t(bte)).numpy()
    return pr, duong, le, float(m.a)


def eval05(sc, lang_m, real, y, fold, ids):
    """thuoc nhanh cua script (eval_p0_05pct): tau = q99,5 file-max tep that fold khac; dem hang y bat / tep that bi bao."""
    import pandas as pd
    d = pd.DataFrame({"id": ids, "s": sc, "f": fold, "r": real, "y": y})[lang_m]; tp = fp01 = 0
    for f in range(5):
        tau = float(np.quantile(d[(d.f != f) & d.r].groupby("id")["s"].max(), 0.995)); v = d[(d.f == f) & (d.s >= tau)]
        tp += int(v.y.sum()); fp01 += v[v.r]["id"].nunique()
    return tp, fp01


def hoc(a):
    u, X, base, y, cf = du_lieu(); n = len(base); fold = u["fold"]; out = base.copy(); R = {"tham_so": "15 %, min 40, 80 ep", "lg": {}}
    for lg in ("vi", "en"):
        L = u["vi"] if lg == "vi" else ~u["vi"]; ok = L & ~u["vss"]; pred = np.full(n, np.nan, np.float32); fl = []
        for f in range(5):
            tr = np.where(ok & (fold != f))[0]; te = np.where(L & (fold == f))[0]
            pos = np.where(y[tr])[0]; wpos = np.where(cf[tr][pos] > 5, 2.0, 1.0)
            rl = np.where(u["real"][tr])[0]; fm = {}
            for j in rl:
                i = u["id"][tr[j]]
                if i not in fm or base[tr[j]] > base[tr[fm[i]]]:
                    fm[i] = j
            fm = np.array(list(fm.values())); kh = max(40, int(0.15 * len(fm))); neg = fm[np.argsort(-base[tr][fm])[:kh]]
            p, du, le, al = hoc1(X[tr], base[tr], pos, wpos, neg, X[te], base[te]); pred[te] = p
            fl.append({"fold": f, "n_duong": int(len(pos)), "x2": int((wpos == 2).sum()), "n_tep_that": int(len(fm)), "n_am_duoi": int(kh),
                       "loss_cuoi": round(du[-1], 4), "loss_ep": [round(du[e], 4) for e in (0, 9, 19, 39, 59, 69, 79)], "loss_eval_khong_mix": round(le, 4), "alpha": round(al, 3)})
            print(lg, fl[-1], flush=True)
        rm = u["real"] & ~u["vss"]
        R["lg"][lg] = {"fold": fl, "loss_cuoi_TB": round(float(np.mean([x["loss_cuoi"] for x in fl])), 4),
                       "nhanh_nen": eval05(base, L, rm, y & ~u["vss"], fold, u["id"]), "nhanh_m4": eval05(pred, L, rm, y & ~u["vss"], fold, u["id"]),
                       "corr_m3": round(float(np.corrcoef(pred[L], base[L])[0, 1]), 4)}
        print(lg, {k: v for k, v in R["lg"][lg].items() if k != "fold"}, flush=True)
        np.save(os.path.join(CD, f"pred_{lg}.npy"), pred)
        if lg == "vi":
            out[L] = pred[L]                                                   # BAN: vi = dau M4, en = m3 (nen)
    os.makedirs(os.path.join(CD, "ft"), exist_ok=True); np.save(os.path.join(CD, "ft", "oof_ft_m4.npy"), out); np.save(os.path.join(CD, "ft", "oof_ft_m3.npy"), base)
    json.dump(R, open(os.path.join(CD, "hoc.json"), "w"), ensure_ascii=False, indent=1); print("XONG")


# ------------------------------------------------------------------ chuoi (nhu pp5_bound / w4b)
def a1r(a):
    from experts.P4 import giai_ma_hoc as GH
    print("A1R ->", GH.hoc(BND.format(s=a.s), 0.005), flush=True)


def pb(a):
    """pb cho phan loai LEN: cot 0 = pb nen (nhu W45 dung), cot 1 = pb cua bound moi."""
    from v6.boundary import fuse9 as F9, fusion as F
    os.makedirs(YCD, exist_ok=True)
    for s in S3:
        b = BND.format(s=s); ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS, drop_real_src=("vss",))
        t = [ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005) for c in (0, 1)]
        new = {i: np.stack([ctx.PB[i][:, c] - ctx.t(t[c], i) for c in (0, 1)], 1).astype(np.float16) for i in ctx.ids if ctx.lang[i] == "vi"}
        old = pickle.load(open(os.path.join(KHO, f"experts/P4/cache/n1209_len5/pb_{s}.pkl"), "rb")); out = {}; d0 = d1 = 0.0
        for i, p in new.items():
            o = old.get(i)
            if o is None:
                out[i] = p; continue
            m = min(len(o), len(p)); q = p[:m].copy(); d0 = max(d0, float(np.abs(q[:, 0].astype(np.float32) - o[:m, 0]).max())); d1 = max(d1, float(np.abs(q[:, 1].astype(np.float32) - o[:m, 1]).max()))
            q[:, 0] = o[:m, 0]; out[i] = q
        pickle.dump(out, open(os.path.join(YCD, f"pb_{s}.pkl"), "wb")); print(s, len(out), f"max|Δ| so pb nen: cot0 {d0:.3f} (bo, giu nen), cot1 {d1:.3f}", flush=True)


def rec(a):
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem")); import on_dinh as OD
    os.makedirs(YCD, exist_ok=True)
    for s in S3:
        b = BND.format(s=s); o = OD.ghi_rec(b, OD.za1(b), f03s=(0.005,)); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
        p = os.path.join(YCD, f"rec_{s}.pkl"); pickle.dump(d, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(s, {lg: len(v) for lg, v in d.items()}, flush=True)


def chac(a):
    """kho goc, MOT tien trinh / ngon ngu: LEN nhu chac.cham (vi R1 QTH 1,0 + pb cua tag; en R0 QTH 0,995)."""
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1210/chac")); import chac as CH
    VA = f"/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1212_gem2_c/{TAG}"; CH.CD = os.path.join(GOC, "experts/P4/cache/n1212_gem2_c", TAG)
    CH.variants = lambda lg: [("m4", 1.0 if lg == "vi" else 0.995, ("R1",) if lg == "vi" else ("R0",), lambda s: os.path.join(VA, f"rec_{s}.pkl"))]
    if a.lg == "vi":
        sys.path.insert(0, os.path.join(GOC, "experts/P4/n1209/len5")); import len5 as L5
        L5.PB = os.path.join(VA, "pb_{s}.pkl"); L5._pb.clear()
    CH.cham(a)


def bang(a):
    """kho goc: MK1 vi (W45) tren records tag; so voi nen W45 (wg.py: records W4 + MK1); G1-G4 + ve M4."""
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1211/w")); import w as Wm
    from experts.P4 import common as C
    sys.path.insert(0, os.path.join(GOC, "experts/P4/n1211/wg")); import wg as WG
    CH = Wm.CH; it = C.items_nat(); G6 = Wm.nap("_g6"); D = os.path.join(GOC, "experts/P4/cache/n1212_gem2_c")
    def doc(pth, lg, ids):
        d = {r["id"]: r for r in pickle.load(open(pth, "rb"))}; return [d[i] for i in ids]
    def mk(rs):
        return [Wm.mk1(r, np.asarray(G6[r["id"]], np.float64), *WG.MK[it[r["id"]]["fold"]]) for r in rs]
    NEW, RAW = {}, {}
    for lg, R in (("vi", "R1"), ("en", "R0")):
        ids = [r["id"] for r in Wm.rec(lg, S3[0])]
        w4 = [doc(WG.W4.format(lg=lg, R=R, s=s), lg, ids) for s in S3]; nw = [doc(os.path.join(D, TAG, f"rec_{lg}_m4_{R}_{s}.pkl"), lg, ids) for s in S3]
        if lg == "vi":
            w4, nw = [mk(x) for x in w4], [mk(x) for x in nw]
        NEW[lg + "0"] = np.stack([CH.vec(x) for x in w4]); NEW[lg] = np.stack([CH.vec(x) for x in nw]); NEW[lg + "_real"] = np.array([r["expected"] == "01" for r in w4[0]])
        pickle.dump(nw, open(os.path.join(D, TAG, f"rec_{lg}_cuoi.pkl"), "wb"))
    Wm.BASE["vi"]["7b"] = 0.5688                                               # G2 (#581) = 0,5688 + 0,010
    L = [f"## {TAG} — bound `{BND}` + A1R + LEN + MK1 vi, TB 3 nền (nền = W45: records W4 + MK1)", ""] + Wm.bang_g(NEW, g2="7b")
    p0 = [CH.chi(NEW["vi0"][j].sum(0))["7b"] for j in range(3)]; p1 = [CH.chi(NEW["vi"][j].sum(0))["7b"] for j in range(3)]
    h0 = [NEW["vi0"][j][:, 8].sum() for j in range(3)]; h1 = [NEW["vi"][j][:, 8].sum() for j in range(3)]
    t0 = [NEW["vi0"][j][NEW["vi_real"], 0].sum() for j in range(3)]; t1 = [NEW["vi"][j][NEW["vi_real"], 0].sum() for j in range(3)]
    L += ["", "| vế M4 | nền W45 (3 nền) | bản (3 nền) | Δ TB |", "|---|---|---|---|",
          f"| 7b vi | {' / '.join('%.4f' % v for v in p0)} | {' / '.join('%.4f' % v for v in p1)} | {np.mean(p1) - np.mean(p0):+.4f} |",
          f"| mối xoá vi bắt (hr) | {' / '.join('%d' % v for v in h0)} | {' / '.join('%d' % v for v in h1)} | {np.mean(h1) - np.mean(h0):+.1f} |",
          f"| tệp thật vi bị báo | {' / '.join('%d' % v for v in t0)} | {' / '.join('%d' % v for v in t1)} | {np.mean(t1) - np.mean(t0):+.1f} |"]
    od = os.path.join(GOC, "experts/P4/n1212/gem2/c/out"); os.makedirs(od, exist_ok=True)
    s = "\n".join(L); print(s); open(os.path.join(od, f"m4_{TAG}.md"), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["emb", "hoc", "a1r", "pb", "rec", "chac", "bang"]); ap.add_argument("--s", default="vft4v"); ap.add_argument("--lg", default="vi")
    a = ap.parse_args(); {"emb": emb, "hoc": hoc, "a1r": a1r, "pb": pb, "rec": rec, "chac": chac, "bang": bang}[a.cmd](a)
