# -*- coding: utf-8 -*-
"""06/12 VETOF (lanes/P4/moi_0612/BAO_VETOF.md): phu quyet o muc CA TEP. Tep co luoi codec manh (zg gia thuyet thang >= G) ma KHONG co buoc nhay pha nao
(z max ca tep, moi gia thuyet co luoi, < Zf) => khong co vet cat sau giai ma => moi khung > 0,5 cua cot xoa / cot ghep bi tru logit V = 5. Khong hoc.
  chon --lg vi|en   (kho goc, CPU; CHI tep that + vet cat tu tao) -> cache/n1206_vetof/chon_<lg>.json + quyet_<lg>.json {id: 0/1} (tham so fold cua tep)
  dinh_gia          (kho goc, CPU; NHAN THAT, chay DUNG MOT LAN) VF1 / VF2 + bao them -> cache/n1206_vetof/dinh_gia.md, QUA_<lg>
  dung | a1r --s S | bao   (TRONG CAY VA_i8du) -> oof h6w6b2m3vf_<s> / fbgme3vf_<s>, gmh A1R, bang + cong
z: cache san pham n1206_luoimuk (vi) / n1206_luoimuke (en). zg + vet cat tu tao: CHI DOC cache trich cua luong VETO1 (cache/n1206_veto1)."""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"            # job sed -> cay
CAY = "/data/work/longvnm/local/VA_i8du"
sys.path.insert(0, KHO)
P4C = os.path.join(KHO, "experts/P4/cache")
CD, VT = os.path.join(P4C, "n1206_vetof"), os.path.join(P4C, "n1206_veto1")
MU = {"vi": "n1206_luoimuk", "en": "n1206_luoimuke"}
GG, ZF = (5, 8, 12, 16, 20, 30), (2.5, 3, 3.5, 4, 4.5, 5, 6, 8)     # DAT TRUOC (BAO_VETOF muc 1)
CO_LUOI, V, SAN, CAT_MAX = 8.0, 5.0, 0.5, 0.02
S3 = ("vft4v", "vft4vs1", "vft4vs2")
NEN, MQG, RA = "gt_p4_w6b2m3_{s}_ns005", "gt_p4_w6b2m3mulcqg_{s}_ns005", "gt_p4_w6b2m3vf_{s}_ns005"


def nap_vt(lg: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(VT, "vi2_s*of3.pkl" if lg == "vi" else "en2_s0of1.pkl"))):
        out.update(pickle.load(open(p, "rb")))
    return out


def tk(zg: list, zm: list) -> tuple:
    """(zg gia thuyet thang, z max qua Hc = {zg >= 8} + thang, chi so thang)."""
    w = int(np.argmax(zg)); hc = [k for k, g in enumerate(zg) if g >= CO_LUOI] + [w]
    return float(zg[w]), float(max(zm[k] for k in hc)), w


def zmax(z) -> float:
    z = np.asarray(z, np.float32)
    return float(z.max()) if len(z) else 0.0


def lien(st: tuple, P) -> bool:
    return bool(P) and st[0] >= P[0] and st[1] < P[1]


def thong_ke(lg: str) -> tuple:
    """-> (TEP {id: (zg_w, zmx, w)} cho moi tep co ca hai cache, CUT {typ: [(id, (zg_w, zmx, w))]}, kiem khop z)."""
    X, M = nap_vt(lg), pickle.load(open(os.path.join(P4C, MU[lg], "all.pkl"), "rb"))
    TEP, d = {}, []
    for i, r in X.items():
        if i not in M:
            continue
        assert len(r["h"]) == len(M[i]), i
        zm = [zmax(v[3]) for v in M[i]]; TEP[i] = tk([h[3] for h in r["h"]], zm)
        d.append(max(abs(zmax(h[4]) - z) for h, z in zip(r["h"], zm)))
    CUT = {t: [(i, tk([h[3] for h in r["cut"][t]["h"]], [zmax(h[4]) for h in r["cut"][t]["h"]])) for i, r in X.items() if r["real"] and t in r.get("cut", {})]
           for t in ("thang", "fade")}
    d = np.array(d); kt = f"z max VETO1 ↔ {MU[lg]}: {len(d)} tệp, max|Δ| {d.max():.3f}, tệp lệch > 0,01: {int((d > 0.01).sum())}, > 0,5: {int((d > 0.5).sum())}"
    return X, TEP, CUT, kt


def chon(a) -> None:
    from experts.P4 import common as C
    IT = C.items_nat(); lg = a.lg; X, TEP, CUT, kt = thong_ke(lg); print(kt, flush=True)
    FO = {i: int(IT[i]["fold"]) for i in X}; real = [i for i in TEP if X[i]["real"]]
    RS = np.array([TEP[i][:2] for i in real]); RF = np.array([FO[i] for i in real])
    CS = {t: (np.array([s[:2] for _, s in v]), np.array([FO[i] for i, _ in v])) for t, v in CUT.items()}
    PS = list(itertools.product(GG, ZF))

    def do(mask_r, mask_c, P):
        G, Z = P; nr = int(((RS[mask_r, 0] >= G) & (RS[mask_r, 1] < Z)).sum()); cr = {}
        for t, (S, F) in CS.items():
            m = mask_c(F); co = S[m, 0] >= G; cr[t] = (int((co & (S[m, 1] < Z)).sum()), int(co.sum()))
        return nr, cr
    out = {"luoi": {"G": GG, "Zf": ZF}, "fold": {}, "bang": {}, "kiem_z": kt}
    for k in range(5):
        sc = []
        for P in PS:
            nr, cr = do(RF != k, lambda F: F != k, P)
            if all(c[0] <= CAT_MAX * max(c[1], 1) for c in cr.values()):
                sc.append((nr, P[0], -P[1], P, cr))
        best = max(sc) if sc else None
        out["fold"][k] = list(best[3]) if best else None
        out["bang"][k] = {"qua_rang_buoc": len(sc), "that_lien": best[0] if best else 0, "n_that": int((RF != k).sum()), "cut": best[4] if best else None}
        print(f"fold {k}: {len(sc)}/{len(PS)} bo qua rang buoc; chon {best[3] if best else None}: that lien {out['bang'][k]['that_lien']}/{out['bang'][k]['n_that']}, cut {out['bang'][k]['cut']}", flush=True)
    # bang gop (moi fold, chi mo ta) + kiem ngoai fold
    L = [f"## Chọn (G, Zf) — {lg} (tự sinh `vetof.py chon`, {time.strftime('%d/%m %H:%M')})", "", kt, "",
         f"Tệp thật có trong cả hai cache: {len(real)}; vết cắt: " + ", ".join(f"{t} {len(v)}" for t, v in CUT.items()), "",
         "Bảng gộp mọi fold (chỉ mô tả): ô = tệp thật liền mạch / vết cắt thang liền mạch (trong số zg ≥ G) / vết cắt fade liền mạch", "",
         "| G \\ Zf | " + " | ".join(f"{z:g}" for z in ZF) + " |", "|---|" + "---|" * len(ZF)]
    for G in GG:
        cells = []
        for Z in ZF:
            nr, cr = do(np.ones(len(RF), bool), lambda F: np.ones(len(F), bool), (G, Z))
            cells.append(f"{nr} / {cr['thang'][0]}/{cr['thang'][1]} / {cr['fade'][0]}/{cr['fade'][1]}")
        L.append(f"| {G} | " + " | ".join(cells) + " |")
    P = out["fold"]; L += ["", "Tham số theo fold (chọn trên fold khác): " + "; ".join(f"{k}: {P[k]}" for k in range(5)), ""]
    nl = Counter(); nt = Counter()
    for i in real:
        s = str(IT[i]["meta"].get("source")); nt[s] += 1; nl[s] += lien(TEP[i], P[FO[i]])
    ra = {t: (sum(lien(s, P[FO[i]]) for i, s in v if P[FO[i]] and s[0] >= P[FO[i]][0]), sum(1 for i, s in v if P[FO[i]] and s[0] >= P[FO[i]][0])) for t, v in CUT.items()}
    L += ["Ngoài fold (tham số fold k áp lên tệp fold k): tệp thật liền mạch " + ", ".join(f"{s} {nl[s]}/{nt[s]}" for s in sorted(nt))
          + f"; tổng {sum(nl.values())}/{sum(nt.values())} = {sum(nl.values()) / max(sum(nt.values()), 1):.3f}",
          "Vết cắt tự tạo bị coi là liền mạch (trong số zg ≥ G): " + ", ".join(f"{t} {x}/{n} = {x / max(n, 1):.3f}" for t, (x, n) in ra.items()), ""]
    out["ngoai_fold"] = {"that": dict(nl), "n_that": dict(nt), "cut": ra}
    Q = {i: int(lien(s, P[FO[i]])) for i, s in TEP.items()}
    os.makedirs(CD, exist_ok=True)
    json.dump(out, open(os.path.join(CD, f"chon_{lg}.json"), "w"), indent=1, default=str)
    json.dump(Q, open(os.path.join(CD, f"quyet_{lg}.json"), "w"))
    json.dump({i: list(s) for i, s in TEP.items()}, open(os.path.join(CD, f"tk_{lg}.json"), "w"))
    open(os.path.join(CD, f"chon_{lg}.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


# ================================================================ dinh gia tren nhan that (DUNG MOT LAN)
def bac(r: dict) -> str:
    """= bac1.bac."""
    k = r["kind"]
    if r["expected"] == "01":
        return "that"
    if k.startswith("da_"):
        return "da"
    if k.split("_")[0] not in ("ghep", "xoa", "nen", "giong") or k in ("nen_toan_cuc", "giong_toan_cuc"):
        return "khac"
    return "ky" if k.endswith("_ky") else "vung" if k.endswith("_vung") else "tb"


def thao_tac(r: dict) -> list:
    """[(loai, dau, cuoi, moc, bat?)] thao tac ghep / xoa dang doan (bo final 04), bat = co dong cung loai seg_match (nhu cuc_bo.dem)."""
    from v6.natural import req_check as RC
    if r["expected"] == "01" or r["final"] == "04":
        return []
    rr = [x for x in r["rows"] or [] if RC.is_segment(x)]; out = []
    for e in (r.get("_m") or {}).get("edits") or []:
        t = RC.edit_type(e)
        if RC.is_segment(e) and t in ("xoa", "ghep"):
            out.append((t, float(e["start"]), float(e["end"]), float(RC.joint_of(e)), any(RC.row_type(x) == t and RC.seg_match(e, x, t) for x in rr)))
    return out


def cot(lg: str, s: str, oof: str) -> dict:
    g = pickle.load(open(os.path.join(oof, f"fbgme3_{s}.pkl"), "rb")); h = pickle.load(open(os.path.join(oof, f"h6w6b2m3{'mulcqg' if lg == 'vi' else ''}_{s}.pkl"), "rb"))
    return {0: {i: float(np.asarray(v[:, 0], np.float32).max()) for i, v in g.items()}, 1: {i: float(np.asarray(v[:, 1], np.float32).max()) for i, v in h.items()}}


def dinh_gia(a) -> None:
    import soundfile as sf
    from experts.P4 import common as C
    IT = C.items_nat(); oof = os.path.join(CAY, "experts/P4/oof"); res = {}
    L = [f"# VETOF — định giá VF1 / VF2 trên nhãn thật (tự sinh `vetof.py dinh_gia`, chạy một lần, {time.strftime('%d/%m %H:%M')})", "",
         "Nguồn mối: records thước cuối A2X + A1R nền DU của BAC1 (`VA_i8du/experts/P4/cache/n1206_bac1/rec_nen_<s>.pkl`).", ""]
    for lg in ("vi", "en"):
        Q = json.load(open(os.path.join(CD, f"quyet_{lg}.json"))); TK = json.load(open(os.path.join(CD, f"tk_{lg}.json")))
        P = json.load(open(os.path.join(CD, f"chon_{lg}.json")))["fold"]; H = pickle.load(open(os.path.join(P4C, MU[lg], "all.pkl"), "rb"))
        L += [f"## {lg} — tham số theo fold (G, Zf): {P}", ""]
        v1, v2, sai, bang = [], [], defaultdict(list), defaultdict(lambda: np.zeros(2))
        for s in S3:
            R = pickle.load(open(os.path.join(CAY, "experts/P4/cache/n1206_bac1", f"rec_nen_{s}.pkl"), "rb"))[lg]; K = cot(lg, s, oof)
            R = [r for r in R if IT[r["id"]]["cfg"] == "goc"]                  # = pool dat nguong (ctx.real) va tap luat ap duoc (cache luoi chi co tep goc)
            assert all(r["id"] in Q for r in R if r["expected"] == "01"), "tep that goc thieu cache luoi"
            bat = [r for r in R if any(x[4] for x in thao_tac(r))]; nq = sum(r["id"] not in Q for r in bat); bat = [r for r in bat if r["id"] in Q]
            nb = sum(Q[r["id"]] for r in bat); v1.append(nb / max(len(bat), 1))
            if nq:
                L.append(f"- {s}: {nq} tệp sửa đang bắt không có trong cache lưới (không bao giờ bị áp) — bỏ khỏi mẫu số VF1")
            for r in R:
                tt = thao_tac(r)
                if r["expected"] != "01" and tt:
                    st = "bắt" if any(x[4] for x in tt) else "sót"; bang[(bac(r), st)] += [1, Q.get(r["id"], 0)]
            for r in bat:
                if Q.get(r["id"], 0):
                    sai[r["id"]].append(s)
            rl = [r["id"] for r in R if r["expected"] == "01"]; top = set()
            for c in (0, 1):
                top |= set(sorted([i for i in rl if i in K[c]], key=lambda i: -K[c][i])[:10])
            v2.append(float(np.mean([Q.get(i, 0) for i in top])))
            L.append(f"- {s}: tệp sửa có ≥ 1 thao tác bắt {len(bat)}, bị coi liền mạch {nb} ({v1[-1]:.4f}); top10 thật (hợp 2 kênh) {len(top)} tệp, liền mạch "
                     f"{sum(Q.get(i, 0) for i in top)} ({v2[-1]:.3f}): " + ", ".join(f"`{i.replace('v6nat_', '').replace('v6naten_', '')}`{'✔' if Q.get(i, 0) else ''}" for i in sorted(top)))
        g1, g2 = float(np.mean(v1)), float(np.mean(v2)); res[lg] = {"VF1": g1, "VF2": g2, "qua": g1 <= 0.03 and g2 >= 0.40}
        L += ["", f"**{lg}: VF1 = {g1:.4f} (≤ 0,03 {'ĐẠT' if g1 <= 0.03 else 'TRƯỢT'}); VF2 = {g2:.3f} (≥ 0,40 {'ĐẠT' if g2 >= 0.40 else 'TRƯỢT'}) ⇒ {'QUA' if res[lg]['qua'] else 'TRƯỢT'}**", ""]
        nt, nl = Counter(), Counter()
        for i, q in Q.items():
            if IT[i]["real"]:
                sr = str(IT[i]["meta"].get("source")); nt[sr] += 1; nl[sr] += q
        L += ["Tệp thật liền mạch theo nguồn: " + ", ".join(f"{s} {nl[s]}/{nt[s]} = {nl[s] / nt[s]:.2f}" for s in sorted(nt)), "",
              "Tệp sửa liền mạch theo bậc × trạng thái ở nền DU (cộng 3 nền; tệp có ≥ 1 thao tác ghép / xoá):", "", "| bậc | trạng thái | tệp | liền mạch | tỉ lệ |", "|---|---|---|---|---|"]
        L += [f"| {b} | {st} | {v[0]:.0f} | {v[1]:.0f} | {v[1] / max(v[0], 1):.3f} |" for (b, st), v in sorted(bang.items())]
        L += ["", f"Tệp sửa ĐANG BẮT mà bị coi liền mạch (hợp 3 nền: {len(sai)} tệp):", ""]
        R0 = {r["id"]: r for r in pickle.load(open(os.path.join(CAY, "experts/P4/cache/n1206_bac1", "rec_nen_vft4v.pkl"), "rb"))[lg]}
        for i, ss in sorted(sai.items()):
            r = R0[i]; zg, zm, w = TK[i]; rate, N = H[i][w][0], H[i][w][1]; dur = sf.info(IT[i]["wav"]).duration
            ops = "; ".join(f"{t} {d:.2f}–{c:.2f} (mốc {j:.2f}, cách đầu {j:.2f} s / cuối {dur - j:.2f} s{', bắt' if b else ''})" for t, d, c, j, b in thao_tac(r))
            ed = [e for e in (r.get("_m") or {}).get("edits") or []]; lx = [f"{k}={e.get(k)}" for e in ed for k in ("dur_xoa", "removed", "xoa_dai", "len_xoa", "fade_ms") if k in e]
            L.append(f"- `{i}` ({r['kind']}, bậc {bac(r)}, nền {'/'.join(ss)}): dài {dur:.1f} s; giả thuyết thắng {rate}/{N}, zg {zg:.1f}, z max {zm:.2f}; {ops}" + (f"; {', '.join(lx)}" if lx else ""))
            if a.khoa_edit:
                L.append(f"  - edits: {json.dumps(ed, default=str)[:600]}")
        L.append("")
        if res[lg]["qua"]:
            open(os.path.join(CD, f"QUA_{lg}"), "w").write(time.strftime("%d/%m %H:%M") + "\n")
    json.dump(res, open(os.path.join(CD, "dinh_gia.json"), "w"), indent=1)
    open(os.path.join(CD, "dinh_gia.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


# ================================================================ dung trong cay
def dung(a) -> None:
    from experts.P4 import common as C
    lgs = [lg for lg in ("vi", "en") if os.path.exists(os.path.join(C.P4, "cache", "n1206_vetof", f"QUA_{lg}"))]
    Q = {}
    for lg in lgs:
        Q.update({i: 1 for i, q in json.load(open(os.path.join(C.P4, "cache", "n1206_vetof", f"quyet_{lg}.json"))).items() if q})
    print("ngon ngu ap:", lgs, "tep lien mach:", len(Q), flush=True)
    lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))  # noqa: E731
    for s in S3:
        g = pickle.load(open(os.path.join(C.OOF_DIR, f"fbgme3_{s}.pkl"), "rb")); h = pickle.load(open(os.path.join(C.OOF_DIR, f"h6w6b2m3mulcqg_{s}.pkl"), "rb"))
        G2, H2, n = dict(g), dict(h), Counter()
        for i in Q:
            for src, col in ((G2, 0), (H2, 1)):
                if i not in src:
                    continue
                sc = np.asarray(src[i], np.float32).copy(); m = sc[:, col] > SAN
                if m.any():
                    sc[m, col] = 1 / (1 + np.exp(-(lgt(sc[m, col]) - V))); n[f"tep_cot{col}"] += 1; n[f"khung_cot{col}"] += int(m.sum())
                src[i] = sc.astype(np.float16)
        print(s, dict(n), "->", C.save_oof(f"h6w6b2m3vf_{s}", H2), C.save_oof(f"fbgme3vf_{s}", G2), flush=True)


CAYC = os.path.join(P4C, "n1206_vetof_cay")                        # thu muc that trong cay (n1206_vetof trong cay la lien ket -> kho goc, cam ghi)


def a1r(a) -> None:
    """A1R hoc lai + gmh.do A1R tren bound VF; roi records thuoc cuoi A2X + A1R (on_dinh.ghi_rec, nhu BAC1) + nguong / top 3 that cua 3 bound."""
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "gmh")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
    import gmh
    import on_dinh as OD
    from experts.P4 import giai_ma_hoc as GH
    from v6.boundary import fuse9 as F9, fusion as F
    gmh.bnd = lambda s: RA.format(s=s); gmh.CD = os.path.join(P4C, "n1126_gmh", "vetof"); os.makedirs(CAYC, exist_ok=True)
    print("A1R ->", GH.hoc(RA.format(s=a.s), 0.005), flush=True)
    gmh.do(argparse.Namespace(s=a.s, nhanh=["A1R"]))
    b = RA.format(s=a.s); o = OD.ghi_rec(b, OD.za1(b)); d = {lg: [o[0.005][i] for i in ids] for lg, ids in o["sets"].items()}
    pickle.dump(d, open(os.path.join(CAYC, f"rec_vf_{a.s}.pkl"), "wb")); print("rec", {lg: len(v) for lg, v in d.items()}, flush=True)
    F9.PHAN_VI, F.TACH_XOA = "higher", True; TH = {}
    for ten, bb in (("MULCQG_DU", MQG), ("nền DU", NEN), ("VF", RA)):
        ctx = F9.Ctx9(bb.format(s=a.s), bb.format(s=a.s), "h2", F.NAT_SETS, drop_real_src=("vss",))
        for c in (0, 1):
            th = ctx.th(f"b{c}", {i: ctx.mb[i][c] for i in ctx.real}, 0.005)
            for l in ("vi", "en"):
                top = sorted([i for i in ctx.real if ctx.lang[i] == l], key=lambda i: -ctx.mb[i][c])[:3]
                TH[f"{ten}|{c}|{l}"] = {"th": [th.get((l, f)) for f in range(5)], "top": [(i.replace("v6nat_", "").replace("v6naten_", ""), round(float(ctx.mb[i][c]), 4)) for i in top]}
        del ctx
    json.dump(TH, open(os.path.join(CAYC, f"th_{a.s}.json"), "w"), indent=1); print("th ->", os.path.join(CAYC, f"th_{a.s}.json"), flush=True)


def bao(a) -> None:
    """TRONG CAY: bang thuoc cuoi A2X + A1R (nen DU / MULCQG_DU / VF) + cong + Req 10 phan P4 + giai phau (nguong, top 3 that, moi bat them / mat theo bac).
    Records nen / MULCQG = BAC1 (cache/n1206_bac1/rec_{nen,mulcqg}_<s>.pkl, cung on_dinh.ghi_rec); VF = n1206_vetof_cay/rec_vf_<s>.pkl."""
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1126", "kiem"))
    import s5b
    GM = os.path.join(P4C, "n1126_gmh")
    J = {"nền DU": [json.load(open(os.path.join(GM, f"cuoi_A1R_{s}.json"))) for s in S3],
         "MULCQG_DU": [json.load(open(os.path.join(GM, "mulcqg", f"cuoi_A1R_{s}.json"))) for s in S3],
         "VF": [json.load(open(os.path.join(GM, "vetof", f"cuoi_A1R_{s}.json"))) for s in S3]}
    m = lambda arm, l, k: float(np.mean([r[l][k] for r in J[arm]]))  # noqa: E731
    vu = lambda arm, l: sum(r[l]["vg"] + r[l]["v03"] for r in J[arm])  # noqa: E731
    L = ["## Thước cuối A2X + A1R, TB 3 nền (tự sinh `vetof.py bao`)", "", "| lg | chỉ số | nền DU | MULCQG_DU | VF | VF − nền | VF − MULCQG | VF theo nền |", "|---|---|---|---|---|---|---|---|"]
    for l in ("vi", "en"):
        for k in ("7a", "7b", "10g", "10x", "11g"):
            L.append(f"| {l} | {k} | {m('nền DU', l, k):.4f} | {m('MULCQG_DU', l, k):.4f} | {m('VF', l, k):.4f} | {m('VF', l, k) - m('nền DU', l, k):+.4f} | "
                     f"{m('VF', l, k) - m('MULCQG_DU', l, k):+.4f} | {' / '.join(f'{r[l][k]:.3f}' for r in J['VF'])} |")
        for k in ("vg", "v03"):
            L.append(f"| {l} | {k} (tổng 3 nền) | " + " | ".join(str(sum(r[l][k] for r in J[x])) for x in J) + " | | | " + " / ".join(str(r[l][k]) for r in J["VF"]) + " |")
    g1 = {l: vu("VF", l) <= vu("nền DU", l) + 1 for l in ("vi", "en")}
    g2 = m("VF", "vi", "7b") >= m("MULCQG_DU", "vi", "7b") + 0.015 or (m("VF", "en", "10x") >= 0.6324 and m("VF", "en", "7b") >= 0.6723)
    g3 = {(l, k): m("VF", l, k) >= m("nền DU", l, k) - 0.005 for l in ("vi", "en") for k in ("7a", "10g")}
    L += ["", "**Cổng nhận (đặt sẵn):**", "",
          "- G1 tệp thật bị báo (vg + v03, tổng 3 nền): " + "; ".join(f"{l} {vu('VF', l)} ≤ {vu('nền DU', l)} + 1 {'ĐẠT' if g1[l] else 'TRƯỢT'}" for l in ("vi", "en")),
          f"- G2: 7b vi {m('VF', 'vi', '7b'):.4f} ≥ {m('MULCQG_DU', 'vi', '7b') + 0.015:.4f} HOẶC (10x en {m('VF', 'en', '10x'):.4f} ≥ 0,6324 và 7b en {m('VF', 'en', '7b'):.4f} ≥ 0,6723): {'ĐẠT' if g2 else 'TRƯỢT'}",
          "- G3 (≥ nền DU − 0,005): " + "; ".join(f"{k} {l} {m('VF', l, k):.4f} {'ĐẠT' if v else 'TRƯỢT'}" for (l, k), v in g3.items()),
          "", f"⇒ **VF: {'QUA' if all(g1.values()) and g2 and all(g3.values()) else 'TRƯỢT'}**", ""]
    # Req 10 phan P4 (records thuoc cuoi A2X + A1R)
    B1 = os.path.join(P4C, "n1206_bac1")
    REC = {(ten, s): pickle.load(open(p.format(s=s), "rb")) for s in S3 for ten, p in (("nền DU", os.path.join(B1, "rec_nen_{s}.pkl")), ("MULCQG_DU", os.path.join(B1, "rec_mulcqg_{s}.pkl")),
                                                                                       ("VF", os.path.join(CAYC, "rec_vf_{s}.pkl")))}
    L += ["| chỉ tiêu | bản | TB 3 nền | theo nền |", "|---|---|---|---|"]
    for ten in ("nền DU", "MULCQG_DU", "VF"):
        for l in ("vi", "en"):
            v = [s5b.chi(REC[(ten, s)][l])["10P4"] for s in S3]
            L.append(f"| Req 10 phần P4 {l} | {ten} | {np.mean(v):.4f} | {' / '.join(f'{x:.4f}' for x in v)} |")
    L.append("")
    # nguong moi kenh / fold + top 3 that
    for s in S3:
        TH = json.load(open(os.path.join(CAYC, f"th_{s}.json"))); L += [f"### Giải phẫu {s}", ""]
        for l in ("vi", "en"):
            ref = "MULCQG_DU" if l == "vi" else "nền DU"
            for c, kn in ((0, "ghép"), (1, "xoá")):
                x, y = TH[f"{ref}|{c}|{l}"], TH[f"VF|{c}|{l}"]
                L.append(f"- {l} kênh {kn}: ngưỡng fold 0–4 {ref} " + " / ".join(f"{t:.5f}" for t in x["th"]) + " → VF " + " / ".join(f"{t:.5f}" for t in y["th"])
                         + f"; top 3 thật {ref} {x['top']} → VF {y['top']}")
        L.append("")
    # moi bat them / mat theo bac (so VF voi ban luat ap: vi MULCQG_DU, en nen DU)
    L += ["Mối (thao tác ghép / xoá) bắt thêm / mất so bản nền của luật (vi MULCQG_DU, en nền DU), cộng 3 nền, theo bậc:", "", "| lg | loại | bậc | thêm | mất |", "|---|---|---|---|---|"]
    cnt = Counter()
    for s in S3:
        for l in ("vi", "en"):
            o0 = {r["id"]: r for r in REC[("MULCQG_DU" if l == "vi" else "nền DU", s)][l]}
            for r1 in REC[("VF", s)][l]:
                r0 = o0.get(r1["id"])
                if r0 is None:
                    continue
                for x0, x1 in zip(thao_tac(r0), thao_tac(r1)):
                    if x0[4] != x1[4]:
                        cnt[(l, x1[0], bac(r1), "thêm" if x1[4] else "mất")] += 1
    for l in ("vi", "en"):
        for t in ("xoa", "ghep"):
            for b in ("tb", "vung", "ky", "da", "khac"):
                if cnt[(l, t, b, "thêm")] or cnt[(l, t, b, "mất")]:
                    L.append(f"| {l} | {t} | {b} | {cnt[(l, t, b, 'thêm')]} | {cnt[(l, t, b, 'mất')]} |")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["chon", "dinh_gia", "dung", "a1r", "bao"]); ap.add_argument("--lg", default="vi")
    ap.add_argument("--s", default="vft4v"); ap.add_argument("--khoa_edit", action="store_true"); ap.add_argument("--mot", action="store_true")
    a = ap.parse_args(); {"chon": chon, "dinh_gia": dinh_gia, "dung": dung, "a1r": a1r, "bao": bao}[a.cmd](a)
