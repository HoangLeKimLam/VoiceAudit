# -*- coding: utf-8 -*-
"""11/12 SC cong 1 (CONTEXT #589a): luoi trong goi p4_ghep_xoa_v1 (luoi.py: truoc / tang, hang so weights/luoi_hang_so.json) so duong cham hien hanh.
CHAY TRONG CAY VA_i8du (cwd = cay; OOF / ung.pkl / bound nen DU). Goi doc tu kho goc (chi doc).
  mulcqg --n 15 --dai 5 : = bo mau r3_kiem (45 natvi + 5 tep dai p4_tepdai_dev_vi). natvi, 3 nen: (a) phat lai bang z CACHE (GPU f16) + hang so goi
                          phai trung bit OOF h6w6b2m3mulcqg_<s> (bo_ghep = cot ghep bound nen + b0, nhu luoi_du.dung); (b) z cua GOI (luoi.truoc):
                          quyet dinh tung ung vien (bo_ghep, cong) so (a) -> lat; tap khung doi; max|Δ| cot so OOF. Tep dai: cung dau vao harness
                          (tt.gop_bo P cot 0 / 1, D h6, nguong ghep goi theo fold), chi doi nguon z (cache luoimu_tt vs goi).
  len --lg vi|en --n 40 : = bo mau len_kiem (hat 20261211): luoi.truoc(x, lg, fold tep)["len"] so ev_<lg>.pkl TTCUR (lam tron 3 so)."""
import argparse, importlib.util, os, pickle, sys, time
import numpy as np
K = os.getcwd(); GOC = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("experts/P4/n1116/thuc_te", "experts/P4/n1116/nen_cuc_bo", "experts/P4/n1116/vong_1118", "experts/P4/n1116/ghep_en", "experts/P4/n1116/ket_hop",
          "experts/P4/h6i8_v1", "experts/P4/n1205/luoi_codec", ""):
    sys.path.insert(0, os.path.join(K, p))
ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--n", type=int, default=15); ap.add_argument("--dai", type=int, default=5)
ap.add_argument("--lg", default="vi"); a = ap.parse_args(); sys.argv = sys.argv[:1]
sp = importlib.util.spec_from_file_location("p4_ghep_xoa_luoi", os.path.join(GOC, "experts/P4/p4_ghep_xoa_v1/luoi.py")); LU = importlib.util.module_from_spec(sp); sp.loader.exec_module(LU)
import score as S6  # noqa: E402  (h6i8_v1: doc_wav nhu score.py cua goi)
DT = 0.02


def quyet(c0, D, rs, z0, pg, tg):
    """[(t, bo_ghep, cong)] tung ung vien = logic luoi.tang."""
    out = []; T = len(c0)
    for t in sorted(set(int(v) for v in D)):
        lo, hi = max(t - 2, 0), min(t + 3, T)
        if lo >= hi:
            continue
        d = lo + int(np.argmax(c0[lo:hi])); add = max(0.0, LU.zloc(rs, d * DT - 0.5, d * DT + 0.5) - z0)
        bg = pg is not None and bool(pg[max(d - 25, 0):d + 26].max() >= tg)
        out.append((t, bg, (not bg) and add > 0 and c0[d] > 0))
    return out


def f16(c):
    return np.asarray(c, np.float32).astype(np.float16).astype(np.float32)


def mulcqg():
    import cuc_bo as CB
    import luoi_du as LD
    import luoi_moi as LM
    import luoi_tt as LT
    import tt
    CB.MU = True
    ref = pickle.load(open(os.path.join(K, "experts/P4/cache/n1205_luoimu/all.pkl"), "rb"))
    D = [x for x in LM.ds() if x[0] in ref]; by = {}
    for i, w, s, _ in D:
        by.setdefault(s, []).append((i, w))
    tep = [x for s in sorted(by) for x in by[s][:: max(1, len(by[s]) // max(a.n, 1))][:a.n]]   # = r3_kiem
    U = CB.ung(); Z = {int(k): v for k, v in LU.HS["Z0"].items()}
    tep = [(i, w) for i, w in tep if i in U]
    print(f"Z0 goi: {Z}; natvi {len(tep)} tep co ung vien", flush=True)
    S3 = ("vft4v", "vft4vs1", "vft4vs2"); O = {s: pickle.load(open(os.path.join(K, f"experts/P4/oof/h6w6b2m3_{s}.pkl"), "rb")) for s in S3}
    RO = {s: pickle.load(open(os.path.join(K, f"experts/P4/oof/h6w6b2m3mulcqg_{s}.pkl"), "rb")) for s in S3}; NG = {s: LD.nguong_ghep(s) for s in S3}
    print("| tep | am s | nen | ung vien | cong cache / goi | bo_ghep cache / goi | lat | (a) max|Δ| phat lai cache vs OOF | (b) khung doi trung | (b) max|Δ| goi vs OOF | max|Δz| goi-cache |\n|---|---|---|---|---|---|---|---|---|---|---|", flush=True)
    T = dict(ung=0, cc=0, cg=0, bc=0, bg=0, lat=0, da=0.0, db=0.0, kd=0, am=0.0, tl=0.0)
    for i, w in tep:
        x = S6.doc_wav(w); am = len(x) / 16000; T["am"] += am; t0 = time.process_time(); L = LU.truoc(x, "vi", 5); T["tl"] += time.process_time() - t0
        rc = [{"hop": h, "z": z} for _, _, h, z in ref[i]]; f = CB.FOLD[i]
        dz = max((float(np.abs(np.asarray(r["z"], np.float32) - np.asarray(q["z"], np.float32)).max()) if len(r["z"]) else 0.0) for r, q in zip(rc, L["z"]))
        for s in S3:
            c0 = np.asarray(O[s][i], np.float32)[:, 1].copy(); PG, TG = NG[s][0].get(i), NG[s][1].get(i); ro = np.asarray(RO[s][i], np.float32)[:, 1]
            ca, cb = f16(LU.tang(c0, U[i], rc, Z[f], PG, TG)), f16(LU.tang(c0, U[i], L["z"], Z[f], PG, TG))
            qa, qb = quyet(c0, U[i], rc, Z[f], PG, TG), quyet(c0, U[i], L["z"], Z[f], PG, TG); lat = sum(x != y for x, y in zip(qa, qb))
            da, db = float(np.abs(ca - ro).max()), float(np.abs(cb - ro).max()); kd = bool(((ca != c0) == (cb != c0)).all())
            T["ung"] += len(qa); T["cc"] += sum(q[2] for q in qa); T["cg"] += sum(q[2] for q in qb); T["bc"] += sum(q[1] for q in qa); T["bg"] += sum(q[1] for q in qb)
            T["lat"] += lat; T["da"] = max(T["da"], da); T["db"] = max(T["db"], db); T["kd"] += not kd
            print(f"| {i} | {am:.1f} | {s} | {len(qa)} | {sum(q[2] for q in qa)} / {sum(q[2] for q in qb)} | {sum(q[1] for q in qa)} / {sum(q[1] for q in qb)} | {lat} | "
                  f"{da:.2e} | {'co' if kd else 'KHONG'} | {db:.4f} | {dz:.3f} |", flush=True)
    print(f"\nNATVI {len(tep)} tep x 3 nen: ung vien {T['ung']}, cong cache/goi {T['cc']}/{T['cg']}, bo_ghep {T['bc']}/{T['bg']}, LAT {T['lat']}; "
          f"(a) max|Δ| phat lai vs OOF {T['da']:.2e}; (b) tep-nen khung doi KHAC {T['kd']}, max|Δ| goi vs OOF {T['db']:.4f}", flush=True)
    LAT = T["lat"] + T["kd"]; OK_A = T["da"] == 0
    if a.dai:
        Rz = LT.nap("p4_tepdai_dev_vi"); V = LT.vi_bo("p4_tepdai_dev_vi"); RT = tt.gop_bo("p4_tepdai_dev_vi")
        ds_ = sorted((i for i in Rz if i in V), key=lambda i: -len(Rz[i][0]["z"]) * Rz[i][0]["hop"])[:a.dai]   # = r3_kiem
        n = dict(ung=0, cc=0, cg=0, lat=0, kd=0)
        for i in ds_:
            r = RT.get(i, {}); h6 = r.get("h6")
            if h6 is None:
                continue
            x = S6.doc_wav(V[i][0]); am = len(x) / 16000; T["am"] += am; t0 = time.process_time(); L = LU.truoc(x, "vi", 5); T["tl"] += time.process_time() - t0
            f = int(V[i][2]); P = np.asarray(r["P"], np.float32); c0, pg, tg = P[:, 1].copy(), P[:, 0].copy(), LU.HS["tg_ghep_vi"][str(f)]
            qa, qb = quyet(c0, h6["D"], Rz[i], Z[f], pg, tg), quyet(c0, h6["D"], L["z"], Z[f], pg, tg); lat = sum(x != y for x, y in zip(qa, qb))
            ca, cb = LU.tang(c0, h6["D"], Rz[i], Z[f], pg, tg), LU.tang(c0, h6["D"], L["z"], Z[f], pg, tg); kd = bool(((ca != c0) == (cb != c0)).all())
            n["ung"] += len(qa); n["cc"] += sum(q[2] for q in qa); n["cg"] += sum(q[2] for q in qb); n["lat"] += lat; n["kd"] += not kd
            print(f"tep dai {i} {am:.0f} s fold {f}: ung vien {len(qa)}, cong cache/goi {sum(q[2] for q in qa)}/{sum(q[2] for q in qb)}, "
                  f"bo_ghep {sum(q[1] for q in qa)}/{sum(q[1] for q in qb)}, lat {lat}, khung doi {'trung' if kd else 'KHAC'}", flush=True)
        print(f"TEP DAI {len(ds_)}: ung vien {n['ung']}, cong cache/goi {n['cc']}/{n['cg']}, LAT {n['lat']}, tep khung doi khac {n['kd']}", flush=True)
        LAT += n["lat"] + n["kd"]
    print(f"\nTONG {T['am']:.0f} s am; luoi.truoc CPU {T['tl'] / T['am']:.4f} x thoi gian am; LAT {LAT}; phat lai (a) {'TRUNG BIT' if OK_A else 'LECH'} => "
          f"cong 1 MULCQG {'QUA' if LAT == 0 and OK_A else 'TRUOT'}", flush=True)
    sys.exit(0 if LAT == 0 and OK_A else 3)


def len_():
    import tt
    E = pickle.load(open(os.path.join(GOC, f"experts/P4/cache/n1210_ttcur/ev_{a.lg}.pkl"), "rb")); R = E["tep"]
    BO = ("p4_vangtruoc p4_that_ngoai_cven p4_that_ngoai_vlsp p4_that_ngoai_fosd p4_suatay_claude p4_suatay_mophong p4_catlang_B p4_xoakhop_mophong p4_tachkenh").split()
    F = {}
    for b in BO:
        for i, v in tt.tep_bo(b).items():
            if i in R and str(v[1].get("lang", ""))[:2] == a.lg:
                F[i] = v[0]
    co = sorted(i for i in F if R[i]["ev"]); khong = sorted(i for i in F if not R[i]["ev"] and R[i]["zg"] >= LU.G0)
    rng = np.random.default_rng(20261211); chon = list(rng.choice(co, min(len(co), a.n // 2), replace=False)) + list(rng.choice(khong, min(len(khong), a.n // 2), replace=False))
    khop = 0; dzg = 0.0; am = tl = 0.0; nev = 0
    for i in chon:
        x = S6.doc_wav(F[i]); am += len(x) / 16000; r = R[i]; t0 = time.process_time(); L = LU.truoc(x, a.lg, r["fold"]); tl += time.process_time() - t0
        ev = [(t, round(float(p), 3), round(float(q), 3)) for t, p, q in L["len"]]; ev0 = [(t, round(p, 3), round(q, 3)) for t, p, q in r["ev"]]
        ok = ev == ev0; khop += ok; dzg = max(dzg, abs(L["zg"] - r["zg"])); nev += len(ev0)
        if not ok:
            print("LECH", i, "goi", ev, "cache", ev0, flush=True)
    print(f"{a.lg}: {len(chon)} tep ({min(len(co), a.n // 2)} co su kien, {nev} su kien cache), {am:.0f} s am; su kien trung {khop} / {len(chon)}; max|Δzg| {dzg:.4f}; "
          f"luoi.truoc CPU {tl / am:.4f} x am => cong 1 LEN {a.lg} {'QUA' if khop == len(chon) else 'TRUOT'}", flush=True)
    sys.exit(0 if khop == len(chon) else 3)


{"mulcqg": mulcqg, "len": len_}[a.cmd]()
