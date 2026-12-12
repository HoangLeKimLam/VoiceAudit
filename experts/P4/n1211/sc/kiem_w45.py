# -*- coding: utf-8 -*-
"""SC W45 (CONTEXT #592) — kiem score.py 1.2.0 + W45 cua goi p4_ghep_xoa_v1 voi mo hinh fold k (CPU, 1 luong torch nhu score_file).
  nat  --n N : natvi vi fold 0-4 (meta.fold == fold nguoi, nhu tests/kiem_score dau_cuoi): N/2 tep W4 doi cot 0 (wgfbg0 != fbg) + N/2 tep khac,
               score_file(fold k, bo mep / w6 / luoi): ghep_bg vs oof/wgfbg0_vft4v cot 0 (cay DU); kem: vs fbg_vft4v (g 0,1), G6 day vs day_ft_g6_tatca
  tt   --n N : bo thuc te vi (P tr3_h cua harness, cot 2 = v0): tr3(v0, g = G_VI) cua goi vs w4tt (n1211/wg/w4tt.py cot); N tep / fold
  e2e  --id I: MOT tep natvi co luoi CONG, score_file day du (bo ()) fold cua tep; so bo ("luoi",): luoi_dem cong > 0, khung doi chi quanh dinh cong;
               xoa vs oof h6w6b2m3mulcqg_vft4v cot 1 (cay DU); ghep_bg vs wgfbg0; G6 + luoi.mk1 tren dong giai ma C.D.decode_file
CHAY TRONG CAY VA_i8du (oof / cache cay); doc goi tu kho goc (chi doc)."""
import argparse, importlib.util, json, os, pickle, sys, time
import numpy as np
G = "/data/work/longvnm/local/VoiceAudit_longvnm"; CAY = os.getcwd()
sys.path.insert(0, CAY)
sp = importlib.util.spec_from_file_location("goi_score", os.path.join(G, "experts/P4/p4_ghep_xoa_v1/score.py")); SC = importlib.util.module_from_spec(sp); sp.loader.exec_module(SC)
from experts.P4 import common as C  # noqa: E402
oof = lambda n: pickle.load(open(os.path.join(CAY, "experts/P4/oof", f"{n}.pkl"), "rb"))  # noqa: E731
F16 = lambda v: np.asarray(v, np.float32)  # noqa: E731


def ctx_nat(i, it, fu, F2):
    return {"fuse1": fu[i], "lang": it["meta"]["lang"], "ft2": F2[i], "z": C.frames(i)}


def mf():
    return {e["id"]: int(e.get("meta", {}).get("fold", -1)) for b_ in ("natvi",)
            for e in json.load(open(os.path.join(CAY, "data_labels", "v6", b_, "manifest.json"), encoding="utf-8"))}


def nat(a):
    items, fu, M = C.items_nat(), C.fuse1(), mf(); w4, g1 = oof("wgfbg0_vft4v"), oof("fbg_vft4v")
    D6 = pickle.load(open(os.path.join(G, "experts/P4/cache/n1118_vong/ft8/day_ft_g6_tatca.pkl"), "rb")); rng = np.random.default_rng(0); tong = []
    print("| fold | id | s am | W4 doi cot 0 (OOF) | max|Δ| goi vs wgfbg0 | max|Δ| goi vs fbg (g 0,1) | G6 tuong quan / max|Δ logit| | s cham |\n|---|---|---|---|---|---|---|---|")
    for f in range(5):
        F2 = pickle.load(open(os.path.join(G, ".tmp_v6", "cache", f"boundary_oof_ft2_f{f}.pkl"), "rb"))
        c = sorted(i for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["fold"] == f and it["wav"] and it["meta"].get("lang") == "vi"
                   and i in w4 and i in F2 and i in D6 and M.get(i) == f and F16(g1[i])[:, 0].max() > 0.05)
        doi = [i for i in c if not np.array_equal(F16(w4[i])[:, 0], F16(g1[i])[:, 0])]; khac = [i for i in c if i not in set(doi)]
        L = list(rng.choice(doi, min(len(doi), a.n // 2), replace=False)) + list(rng.choice(khac, min(len(khac), a.n - a.n // 2), replace=False))
        for i in L:
            tg = {}; t0 = time.time(); r = SC.score_file(items[i]["wav"], ctx_nat(i, items[i], fu, F2), f, trung_gian=tg, bo=("mep", "w6", "luoi")); dt = time.time() - t0
            b = tg["ghep_bg"]; m = min(len(b), len(F16(w4[i]))); d0 = float(np.abs(b[:m] - F16(w4[i])[:m, 0]).max()); d1 = float(np.abs(b[:m] - F16(g1[i])[:m, 0]).max())
            g6, ref = F16(r["g6"]), F16(D6[i]); k = min(len(g6), len(ref)); cr = float(np.corrcoef(g6[:k], ref[:k])[0, 1]); dg = float(np.abs(g6[:k] - ref[:k]).max())
            tong.append((f, i in set(doi), d0, d1, cr, dg))
            print(f"| {f} | {i} | {len(b) * SC.DT:.1f} | {'co' if i in set(doi) else 'khong'} | {d0:.4f} | {d1:.4f} | {cr:.4f} / {dg:.3f} | {dt:.0f} |", flush=True)
    T = np.array([x[2:] for x in tong]); dd = np.array([x[1] for x in tong])
    print(f"\nNAT {len(tong)} tep ({dd.sum()} W4 doi): max|Δ| goi vs wgfbg0 {T[:, 0].max():.4f} (tep W4 doi {T[dd, 0].max():.4f}); "
          f"vs fbg g 0,1 tren tep W4 doi: max {T[dd, 1].max():.4f}; G6 tuong quan min {T[:, 2].min():.4f}, max|Δ logit| {T[:, 3].max():.3f}", flush=True)


def tt(a):
    sys.path.insert(0, os.path.join(G, "experts/P4/n1205/tt_du")); import du
    for k_, v_ in du.ENV.items():
        os.environ.setdefault(k_, v_)
    import glob
    import tt as TT
    rng = np.random.default_rng(0); R = []
    for f in range(5):
        W = {}
        for p in sorted(glob.glob(os.path.join(du.OUT, "w4tt", f"*_f{f}_s0of1.pkl"))):
            b = os.path.basename(p)[: -len(f"_f{f}_s0of1.pkl")]; W.update({(b, i): v for i, v in pickle.load(open(p, "rb")).items()})
        keys = sorted(W); L = [keys[j] for j in rng.choice(len(keys), min(a.n, len(keys)), replace=False)]
        Rf = SC.nap(f); n = 0
        for b, i in L:
            P = F16(du.doc_P(b, "h")[i]["P"]); x = SC.S.doc_wav(TT.tep_bo(b)[i][0]); t0 = time.time()
            c = SC.tr3(P[:, 2].copy(), x, "vi", Rf["Mg"], SC.G_VI); w = F16(W[(b, i)]); m = min(len(c), len(w)); d = float(np.abs(c[:m] - w[:m]).max())
            c1 = SC.tr3(P[:, 2].copy(), x, "vi", Rf["Mg"], SC.G_CONG); d1 = float(np.abs(c1[:m] - P[:m, 0]).max())   # moc: g 0,1 cua goi vs harness tr3_h
            ch = int((np.abs(w[:m] - P[:m, 0]) > 0).sum()); R.append((d, d1))
            print(f"tt fold {f} {b} {i}: {len(P) * SC.DT:.0f} s, khung W4 doi so g 0,1 {ch}, max|Δ| goi g 0 vs w4tt {d:.2e}; moc goi g 0,1 vs tr3_h P[:,0] {d1:.2e} ({time.time() - t0:.0f} s)", flush=True)
    R = np.array(R); print(f"TT {len(R)} tep: max|Δ| goi g 0 vs w4tt {R[:, 0].max():.2e}; moc g 0,1 vs tr3_h {R[:, 1].max():.2e}", flush=True)


def e2e(a):
    items, fu = C.items_nat(), C.fuse1(); i = a.id; it = items[i]; f = it["fold"]
    F2 = pickle.load(open(os.path.join(G, ".tmp_v6", "cache", f"boundary_oof_ft2_f{f}.pkl"), "rb")); cx = ctx_nat(i, it, fu, F2)
    sys.path.insert(0, os.path.join(G, "experts/P4/h6i8_v1")); import _p4 as P
    tg, t0 = {}, time.time(); r = SC.score_file(it["wav"], cx, f, trung_gian=tg); dt = time.time() - t0
    tb = {}; rb = SC.score_file(it["wav"], cx, f, trung_gian=tb, bo=("luoi",))
    x6, w4 = F16(oof("h6w6b2m3mulcqg_vft4v")[i]), F16(oof("wgfbg0_vft4v")[i]); m = min(len(r["xoa"]), len(x6))
    dl = np.flatnonzero(r["xoa"] != rb["xoa"]); D = P.dinh_x(tg["verify1"])
    gan = all(min(abs(int(t) - int(d)) for d in D) <= 1 for t in dl) if len(dl) else True
    print(f"e2e {i} ({it['meta']['lang']}, fold {f}, {len(r['xoa']) * SC.DT:.1f} s, {dt:.0f} s): luoi_dem {tg['luoi_dem']}, zg luoi {tg['luoi'].get('zg')}; "
          f"khung luoi doi {len(dl)} (deu +-1 quanh dinh xoa: {gan}); xoa max|Δ| vs OOF mulcqg {np.abs(r['xoa'][:m] - x6[:m, 1]).max():.4f} "
          f"(bo luoi vs OOF {np.abs(rb['xoa'][:m] - x6[:m, 1]).max():.4f}); dinh xoa > 0,1 OOF / goi {x6[:m, 1].max():.3f} / {r['xoa'][:m].max():.3f}; "
          f"ghep_bg max|Δ| vs wgfbg0 {np.abs(tg['ghep_bg'][:m] - w4[:m, 0]).max():.4f}; keys {sorted(r)}; giay {({k: round(v, 1) for k, v in tg['giay'].items()})}", flush=True)
    rows = C.D.decode_file(np.c_[r["ghep"], r["xoa"]], (0.5, 0.5), len(r["ghep"]) * SC.DT); n = {}
    o = SC.LU.mk1(rows, r["g6"], "vi", f, n); print(f"e2e mk1 tren dong giai ma (nguong 0,5 / 0,5 minh hoa): {len(rows)} dong, {n}", flush=True)
    ok = tg["luoi_dem"].get("cong", 0) > 0 and len(dl) > 0 and gan
    print(f"E2E: {'DAT' if ok else 'LOI'}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["nat", "tt", "e2e"]); ap.add_argument("--n", type=int, default=6); ap.add_argument("--id", default="v6nat_xoa_loi_0059"); ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)                      # int8 dong (fbgemm) doi theo so luong; OOF / w4tt cham 1 luong
    {"nat": nat, "tt": tt, "e2e": e2e}[a.cmd](a)
