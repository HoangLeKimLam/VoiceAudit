# -*- coding: utf-8 -*-
"""q09_sach: vu oan E4 tren bo CU (p4_that_ngoai_vlsp / _fosd) va bo SACH (_vlsp2 / _fosd2) cho
  (0) fcombo = verify_v1 (dung nhu E4 cu)   (i) nen vft4v / vft4vs1 / vft4vs2   (ii) chong DAY DU (vi) = cot ghep Zipformer+whisper (m01 a2z zipwh)
  + cot xoa X0 (q03x0) + giai ma A1 / A2 (<= 20 s). W / X chi doi tep en -> khong lien quan bo vi.
Tep ngoai thuoc fold person_fold(meta) (crc32 % 5) -> cham bang mo hinh fold do (y nhu E4 / cham_bo_moi / ft3 chambo), KHONG lay TB 5 fold.
Nguong = DK.nguong (phan vi 1 - 0,5 % max diem tep that natvi fold khac; dong (a) moi tep that, (b) khong VSS) nhu do_tep_dai / KCD.tep_dai.
  fu    : oof/fu_<tag>_<bo>.pkl = ft3_ghep.ghep(fuse1, ft2, ft4v*) (y nhu ft3_ghep.main, chi cho 4 bo nay)
  suy   : GPU - whisper A1 (m_f<k>) + Zipformer A2Z (m_f<k>) tren ung vien cot 0 / cot 1 cua vft4v*_<bo> -> cache/n1111_q09_sach/pred.pkl
  kiem  : tai lap m01_a2z_zipwh_<s> / q03x0_<s> tren natvi bang ham ap dung cua file nay (bao sai lech)
  bao   : -> experts/P4/dem/N1111_Q09_SACH.md
  selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)
from experts.P4 import common as C  # noqa: E402

CD = os.path.join(C.P4, "cache", "n1111_q09_sach")
BOS = ("p4_that_ngoai_vlsp", "p4_that_ngoai_vlsp2", "p4_that_ngoai_fosd", "p4_that_ngoai_fosd2")
SEEDS = (("vft4v", "ft4v"), ("vft4vs1", "ft4vs1"), ("vft4vs2", "ft4vs2"))
Q, Q2, DMAX, LAM, SAN = 0.005, 0.001, 20.0, 0.5, 0.02
OUT_MD = os.path.join(C.DEM, "N1111_Q09_SACH.md")


def lg(p):
    p = np.clip(np.asarray(p, np.float64), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def recs(bo: str) -> list:
    return [r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8")) if not r["meta"].get("lockbox")]


def nap(n: str) -> dict:
    return pickle.load(open(os.path.join(C.OOF_DIR, f"{n}.pkl"), "rb"))


# ------------------------------------------------------------------ fu
def fu(a) -> None:
    from experts.P4 import ft3_ghep as G
    for _, tag in SEEDS:
        for bo in BOS:
            fb, a2, a3 = nap(f"fuse1_{bo}"), G.nap_fold("ft2", bo), G.nap_fold(tag, bo)
            o = {i: G.ghep(fb[i], a2[i], a3[i]) for i in a3 if i in a2 and i in fb}
            pickle.dump(o, open(os.path.join(C.OOF_DIR, f"fu_{tag}_{bo}.pkl"), "wb"))
            print(f"fu_{tag}_{bo}: {len(o)}/{len(fb)} tep (ft2 {len(a2)}, {tag} {len(a3)})", flush=True)
            assert len(o) == len(fb), "thieu tep"


# ------------------------------------------------------------------ ham ap dung (thuan)
def dinh0(c):
    from experts.P4.n1111.m01_nen_vi import a1 as A1
    return A1.dinh(c)


def dinh1(c):
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    return X0.dinh(c)


def thay(c0: np.ndarray, D: np.ndarray, add: dict) -> np.ndarray:
    """nhu a1/a2z/x0.gop: tai dinh t co add[t]: p = sigmoid(logit(c0[t]) + add[t]); khung ke khong phai dinh = min(c0 * p / c0[t], p)."""
    nc = c0.copy(); Ds = set(D.tolist())
    for t in D:
        if int(t) not in add:
            continue
        p = 1 / (1 + np.exp(-(lg(c0[t]) + add[int(t)]))); nc[t] = p
        for d in (-1, 1):
            if 0 <= t + d < len(nc) and (t + d) not in Ds:
                nc[t + d] = min(c0[t + d] * p / c0[t], p)
    return nc


def hang_zipwh(nen: str) -> dict:
    """{fold: (sv, [(tv, p99) zip, (tv, p99) whisper])} - hang so cua a2z.gop (ban zipwh, tag ''), tren ung vien tep that vi khong VSS fold khac."""
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    tab = pickle.load(open(os.path.join(AZ.CD1, "ung.pkl"), "rb"))
    mem = [AZ.nap_pred(AZ.CD, ""), AZ.nap_pred(AZ.CD1, "")]
    v = nap(nen)
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = A1._lg(pv); ok = (pv > 2e-4) & np.all([~np.isnan(x) for x in mem], 0)
    thatvi = tab["vi"] & tab["real"] & ~tab["vss"] & ok
    out = {}
    for f in range(5):
        r = thatvi & (tab["fold"] != f)
        out[f] = (np.percentile(lv[r], 99) - np.median(lv[r]), [(np.median(x[r]), np.percentile(x[r], 99)) for x in mem])
    return out


def hang_x0(nen: str) -> dict:
    """{fold: (k, tv)} - hang so z_theo_fold cua x0.gop cho tep vi (z = z(A2Z))."""
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    tab = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); P = np.load(os.path.join(X0.CD, "pred.npz"))["a2z"]
    v = nap(f"m01_nen_vi_{nen}")
    pv = np.array([float(v[i][t, 1]) if t < len(v[i]) else np.nan for i, t in zip(tab["id"], tab["t"])])
    lv = lg(pv); ref = tab["real"] & (pv >= SAN) & tab["vi"] & ~tab["vss"]
    out = {}
    for f in range(5):
        r = ref & (tab["fold"] != f) & ~np.isnan(P)
        out[f] = ((np.percentile(lv[r], 99) - np.median(lv[r])) / (np.percentile(P[r], 99) - np.median(P[r])), np.median(P[r]))
    return out


def ap_zipwh(P: np.ndarray, f: int, pz: dict, pw: dict, H: dict) -> np.ndarray:
    sv, ((mz, qz), (mw, qw)) = H[f]
    c0 = np.asarray(P[:, 0], np.float32); D = dinh0(c0)
    add = {int(t): LAM * sv * ((pz[int(t)] - mz) / (qz - mz) + (pw[int(t)] - mw) / (qw - mw)) for t in D if int(t) in pz and int(t) in pw}
    return thay(c0, D, add)


def ap_x0(P: np.ndarray, f: int, pz: dict, H: dict) -> np.ndarray:
    k, tv = H[f]
    c1 = np.asarray(P[:, 1], np.float32); D = dinh1(c1)
    return thay(c1, D, {int(t): LAM * k * (pz[int(t)] - tv) for t in D if int(t) in pz})


# ------------------------------------------------------------------ suy (GPU)
def suy(a) -> None:
    import torch
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    torch.set_num_threads(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(CD, exist_ok=True)
    job = {}                                                          # (bo, id) -> (fold, wav, T0, T1)
    for bo in BOS:
        V = [nap(f"{s}_{bo}") for s, _ in SEEDS]
        for r in recs(bo):
            i = r["id"]
            if not all(i in v for v in V):
                continue
            t0 = np.unique(np.concatenate([dinh0(np.asarray(v[i][:, 0], np.float32)) for v in V]))
            t1 = np.unique(np.concatenate([dinh1(np.asarray(v[i][:, 1], np.float32)) for v in V]))
            job[(bo, i)] = (C.D.person_fold(r["meta"]), os.path.normpath(os.path.join(C.D.V4, r["wav"])), t0, t1)
    F = A1.fe(); out = {}; t00 = time.time(); kiem = []
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat()
    pw0, pz0 = A1.nap_pred(""), AZ.nap_pred(AZ.CD, "")
    for f in range(5):
        m1 = A1.mo_hinh(dev); m1.load_state_dict(torch.load(os.path.join(A1.CD, f"m_f{f}.pt"), map_location=dev)); m1.eval()
        mz = AZ.mo_hinh(dev, nap=False); mz.load_state_dict(torch.load(os.path.join(AZ.CD, f"m_f{f}.pt"), map_location=dev, weights_only=True)); mz.eval()

        def chay(x, t0, t1):
            pw, pz = {}, {}
            with torch.no_grad():
                if len(t0):
                    W, st, kk = A1.cua_so(len(x), t0)
                    if W == A1.L:
                        o = m1(torch.from_numpy(A1.mel(F, [x[s:s + W] for s in st]).astype(np.float32)).to(dev), torch.from_numpy(kk).to(dev)).cpu().numpy()
                        pw = dict(zip(map(int, t0), map(float, o)))
                tz = np.union1d(t0, t1).astype(int)
                if len(tz):
                    W, st, kk = AZ.cua_so(len(x), tz)
                    if W == AZ.L:
                        o = mz(torch.from_numpy(AZ.fbank([x[s:s + W] for s in st]).astype(np.float32)).to(dev), torch.from_numpy(AZ.k_ra(kk)).to(dev)).cpu().numpy()
                        pz = dict(zip(map(int, tz), map(float, o)))
            return pw, pz
        # kiem: tai lap du doan OOF cua bang natvi (fold f, 3 tep vi) bang dung duong suy nay
        ids = [i for i in dict.fromkeys(tab["id"][(tab["fold"] == f) & tab["vi"]].tolist())][:3]
        for i in ids:
            r = np.where(tab["id"] == i)[0]; pw, pz = chay(A1.doc_wav(items[i]["wav"]), tab["t"][r], np.array([], int))
            kiem += [abs(pw[int(t)] - pw0[k]) for k, t in zip(r, tab["t"][r])] + [abs(pz[int(t)] - pz0[k]) for k, t in zip(r, tab["t"][r])]
        n = 0
        for (bo, i), (fo, wav, t0, t1) in job.items():
            if fo != f:
                continue
            out[(bo, i)] = chay(A1.doc_wav(wav), t0, t1); n += 1
        print(f"fold {f}: {n} tep; {time.time() - t00:.0f} s; VRAM dinh {torch.cuda.max_memory_allocated() / 2**20 if dev == 'cuda' else 0:.0f} MiB", flush=True)
    pickle.dump({"pred": out, "kiem_max": float(max(kiem)), "kiem_n": len(kiem)}, open(os.path.join(CD, "pred.pkl"), "wb"))
    print(f"suy: {len(out)} tep; kiem tai lap OOF natvi {len(kiem)} du doan, |sai| max {max(kiem):.2e}")


# ------------------------------------------------------------------ kiem tai lap gop tren natvi
def kiem(a) -> None:
    from experts.P4.n1111.m01_nen_vi import a1 as A1, a2z as AZ
    from experts.P4.n1111.q03_xoa_tvien import x0 as X0
    items = C.items_nat()
    tab = pickle.load(open(os.path.join(AZ.CD1, "ung.pkl"), "rb")); pz, pw = AZ.nap_pred(AZ.CD, ""), A1.nap_pred("")
    t3 = pickle.load(open(os.path.join(X0.CD, "ung.pkl"), "rb")); p3 = np.load(os.path.join(X0.CD, "pred.npz"))["a2z"]
    Z, W, Z3 = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for k, (i, t) in enumerate(zip(tab["id"], tab["t"])):
        Z[i][int(t)] = pz[k]; W[i][int(t)] = pw[k]
    for k, (i, t) in enumerate(zip(t3["id"], t3["t"])):
        Z3[i][int(t)] = p3[k]
    rng = np.random.default_rng(0)
    vi = sorted(i for i, it in items.items() if it["set"] == "v6natvi" and it["cfg"] == "goc" and i in Z)
    pick = rng.choice(vi, min(a.n, len(vi)), replace=False)
    for nen, _ in SEEDS[: a.seeds]:
        v, ref, ref3 = nap(nen), nap(f"m01_a2z_zipwh_{nen}"), nap(f"q03x0_{nen}")
        m0, H, H3 = nap(f"m01_nen_vi_{nen}"), hang_zipwh(nen), hang_x0(nen)
        d0 = max(float(np.abs(ap_zipwh(np.asarray(v[i], np.float32), int(items[i]["fold"]), Z[i], W[i], H).astype(np.float16).astype(np.float32)
                               - np.asarray(ref[i][:, 0], np.float32)).max()) for i in pick)
        d1 = max(float(np.abs(ap_x0(np.asarray(m0[i], np.float32), int(items[i]["fold"]), Z3.get(i, {}), H3).astype(np.float16).astype(np.float32)
                               - np.asarray(ref3[i][:, 1], np.float32)).max()) for i in pick)
        print(f"kiem {nen}: {len(pick)} tep natvi — |zipwh moi - m01_a2z_zipwh| max {d0:.2e}; |x0 moi - q03x0 cot 1| max {d1:.2e}", flush=True)
        assert d0 < 2e-3 and d1 < 2e-3, "khong tai lap duoc gop"


# ------------------------------------------------------------------ bao
def nguong_ban(nat: dict, f1n: dict, real: dict) -> tuple:
    from experts.P4 import do_dieu_kien as DK
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    return DK.nguong(nat, real, Q), DK.nguong(nat, real, Q - Q2), KCD._nguong_cap(nat, f1n, real, Q2, KCD.DIEM)


def dem(bo: str, sc: dict, th: tuple, cap: bool, f1b: dict) -> dict:
    """{nhom: {kenh: [k, n]}}; nhom = tat ca / cu / kho (bo sach); kenh ghep / xoa / 03 tren tep that (bo nay toan tep that)."""
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    th_q, th_1, tp = th
    out = defaultdict(lambda: defaultdict(lambda: [0, 0])); ids = {}
    for r in recs(bo):
        i = r["id"]
        if i not in sc:
            continue
        P = np.asarray(sc[i], np.float32)[:, :2]; key = ("vi", C.D.person_fold(r["meta"])); dur = len(P) * C.DT
        rows = C.D.decode_file(P, th_q[key], dur)
        if cap and dur <= DMAX:
            rows = C.D.decode_file(P, (th_1[key][0], th_q[key][1]), dur)
            if i in f1b and len(f1b[i]) == len(P):
                rows = KCD.them_cap(rows, KCD.diem_cap(np.c_[P[:, :1], np.asarray(f1b[i], np.float32)[:, 1:5]], KCD.DIEM), tp[key], th_1[key][0], dur)
        g = any(x.get("via") == "ranh_gioi_ghep" for x in rows); x_ = any(x.get("via") == "ranh_gioi_xoa" for x in rows)
        for nh in ("tat_ca", r["meta"].get("nguon_q09s", "cu")):
            for kn, v in (("ghep", g), ("xoa", x_), ("03", bool(rows))):
                out[nh][kn][1] += 1; out[nh][kn][0] += v
        if rows:
            ids[i] = [x.get("via") for x in rows]
    return {"dem": {k: dict(v) for k, v in out.items()}, "ids": ids}


def bao(a) -> None:
    from experts.P4.do_theo_nguon import wilson
    items = C.items_nat(); f1n = C.fuse1()
    REAL = {lab: {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
                  and not (lab == "b" and str(it["meta"].get("source")) == "vss")} for lab in ("a", "b")}
    P = pickle.load(open(os.path.join(CD, "pred.pkl"), "rb"))
    f1b = {bo: nap(f"fuse1_{bo}") for bo in BOS}
    fold = {(bo, r["id"]): C.D.person_fold(r["meta"]) for bo in BOS for r in recs(bo)}
    ban = [("fcombo (verify_v1, E4 cũ)", "fcombo_v_vbal", {bo: nap(f"fcombo_{bo}") for bo in BOS}, False)]
    thieu = 0
    for s, _ in SEEDS:
        ban.append((f"nền {s}", s, {bo: nap(f"{s}_{bo}") for bo in BOS}, False))
        zw, x0 = nap(f"m01_a2z_zipwh_{s}"), nap(f"q03x0_{s}")
        nat = {i: np.c_[np.asarray(zw[i], np.float32)[:, :1], np.asarray(x0[i], np.float32)[:, 1:2]] for i in zw if i in x0 and len(zw[i]) == len(x0[i])}
        H, H3 = hang_zipwh(s), hang_x0(s); sc = {}
        for bo in BOS:
            v, sc[bo] = nap(f"{s}_{bo}"), {}
            for i, p in v.items():
                pw, pz = P["pred"].get((bo, i), ({}, {}))
                p = np.asarray(p, np.float32); f = fold[(bo, i)]
                c0, c1 = ap_zipwh(p, f, pz, pw, H), ap_x0(p, f, pz, H3)
                thieu += sum(int(t) not in pz for t in dinh0(p[:, 0])) + sum(int(t) not in pz for t in dinh1(p[:, 1]))
                sc[bo][i] = np.c_[c0, c1]
        ban.append((f"đầy đủ {s} (ZW + X0 + A1/A2)", nat, sc, True))
    R = {}
    for ten, nat, sc, cap in ban:
        nat_d = nap(nat) if isinstance(nat, str) else nat
        for lab in ("a", "b"):
            th = nguong_ban(nat_d, f1n, REAL[lab])
            for bo in BOS:
                R[(ten, lab, bo)] = dem(bo, sc[bo], th, cap, f1b[bo])
        print(f"xong {ten}", flush=True)
    sach = {bo: json.load(open(os.path.join(CD, f"chon_{bo[-5:-1]}.json"))) for bo in BOS if bo.endswith("2")}
    L = [f"# N1111 q09_sach — vu oan E4 trên bộ CŨ vs bộ SẠCH (VLSP / FOSD) ({time.strftime('%d/%m %H:%M')})", "",
         "Ngưỡng = phân vị 1 − 0,5 %/kênh của max điểm tệp thật natvi fold khác (DK.nguong, như E4 / KCD.tep_dai); (a) mọi tệp thật, (b) không VSS. "
         "Tệp ngoài chấm bằng mô hình fold person_fold (crc32 % 5) như E4 / cham_bo_moi / ft3 chambo — không lấy TB 5 fold. "
         "Nền = giải mã v1; đầy đủ = cột ghép ZW (Zipformer+whisper, λ 0,5 mỗi thành viên) + cột xoá X0 + A2 ≤ 20 s (ghép f03 − 0,1 % + cặp 0,1 %); "
         "A1 chỉ dời biên dòng ghép, không thêm / bớt dòng ⇒ không đổi vu oan cấp tệp. Vu oan = tệp thật có dòng ở kênh; CI Wilson 95 %.", ""]
    for bo in BOS:
        if bo in sach:
            s_ = sach[bo]
            L.append(f"- `{bo}`: {s_['chon']} tệp ({s_['chon_cu']} giữ từ bộ cũ / {s_['cu_sach']} sạch trong {s_['cu_n']}; {s_['chon_kho']} từ kho chưa dùng, "
                     f"{s_['kho_sach']}/{s_['kho_n']} sạch); τN {s_['tauN']:.3f} (N học {s_['N_hoc']}); {s_['n_cum_chon']} cụm giọng ({s_['gom']} {s_['tau_gom']:.3f}); "
                     f"max cos học TB {s_['max_cos_hoc_TB']:.3f}; ≥ τ01 với học {s_['chon_ge_tau01_hoc']}, ≥ τ1 {s_['chon_ge_tau1_hoc']}; cặp trong bộ ≥ τN {s_['cap_trong_bo_ge_tauN']}/{s_['n_cap']}.")
    L += ["", f"Dự đoán thiếu (đỉnh không có điểm thành viên → giữ nguyên): {thieu}; tái lập OOF thành viên: |sai| max {P['kiem_max']:.1e} trên {P['kiem_n']} dự đoán natvi.", ""]
    for lab in ("a", "b"):
        L += [f"## Dòng ({lab}){' — ngưỡng không VSS' if lab == 'b' else ''}", "",
              "| bản | bộ | ghép k/n | xoá k/n | 03 k/n · % · CI 95 % |", "|---|---|---|---|---|"]
        for ten, *_ in ban:
            for bo in BOS:
                d = R[(ten, lab, bo)]["dem"]["tat_ca"]
                k3, n3 = d["03"]; lo, hi = wilson(k3, n3)
                L.append(f"| {ten} | {bo} | {d['ghep'][0]}/{d['ghep'][1]} | {d['xoa'][0]}/{d['xoa'][1]} | {k3}/{n3} · {k3 / max(n3, 1):.1%} · [{lo:.1%}, {hi:.1%}] |")
        L.append("")
    L += ["## Tổng 3 seed (k cộng, n = 3 × tệp; seed không độc lập — chỉ để đọc nhanh), kênh 03", "",
          "| dòng | bản | vlsp cũ | vlsp2 sạch | fosd cũ | fosd2 sạch |", "|---|---|---|---|---|---|"]
    for lab in ("a", "b"):
        for kieu in ("nền", "đầy đủ"):
            cells = []
            for bo in BOS:
                k = sum(R[(t, lab, bo)]["dem"]["tat_ca"]["03"][0] for t, *_ in ban if t.startswith(kieu))
                n = sum(R[(t, lab, bo)]["dem"]["tat_ca"]["03"][1] for t, *_ in ban if t.startswith(kieu))
                lo, hi = wilson(k, n); cells.append(f"{k}/{n} = {k / max(n, 1):.1%} [{lo:.1%}, {hi:.1%}]")
            L.append(f"| ({lab}) | {kieu} | " + " | ".join(cells) + " |")
    L += ["", "## Bộ sạch tách theo nguồn tệp (cu = giữ từ bộ cũ, kho = mới), kênh 03, dòng (b)", "", "| bản | bộ | cu | kho |", "|---|---|---|---|"]
    for ten, *_ in ban:
        for bo in BOS[1::2]:
            d = R[(ten, "b", bo)]["dem"]
            L.append(f"| {ten} | {bo} | {'/'.join(map(str, d.get('cu', {}).get('03', [0, 0])))} | {'/'.join(map(str, d.get('kho', {}).get('03', [0, 0])))} |")
    L += ["", "## Tệp bị báo (dòng b)", ""]
    for ten, *_ in ban:
        for bo in BOS:
            ids = R[(ten, "b", bo)]["ids"]
            if ids:
                L.append(f"- {ten} · {bo}: " + ", ".join(f"{i} ({'+'.join(sorted(set(v)))})" for i, v in sorted(ids.items())))
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", a.out)


def selftest() -> None:
    c = np.full(20, 1e-3, np.float32); c[5] = 0.5; c[4] = c[6] = 0.35
    nc = thay(c, np.array([5]), {5: 0.0})
    assert abs(nc[5] - 0.5) < 1e-3 and abs(nc[4] - 0.35) < 1e-3
    nc = thay(c, np.array([5]), {5: 10.0})
    assert nc[5] > 0.99 and abs(nc[4] - 0.35 * nc[5] / 0.5) < 1e-3 or nc[4] == nc[5]
    assert thay(c, np.array([5]), {})[5] == c[5]
    print("buoc selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fu", "suy", "kiem", "bao", "selftest"]); ap.add_argument("--out", default=OUT_MD)
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    {"fu": fu, "suy": suy, "kiem": kiem, "bao": bao, "selftest": lambda a: selftest()}[a.cmd](a)
