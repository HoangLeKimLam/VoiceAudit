# -*- coding: utf-8 -*-
"""nen_cuc_bo: BAN SAO cua experts/P4/n1116/thuc_te/bao.py (18/11). Chi doi:
  (1) tau vi BO tep that VSS (khop thuoc cuoi P0 vi "(b) khong VSS"); en giu nguyen; muc goc vu oan natvi bao ca co / khong VSS;
  (2) KV_FT=dd -> import ft_dd (dd_hoc) thay ft; (3) ban FBG_FTBE (= ket_hop/kh.py tt_bang); (4) bang tach fold 0 / 1-4.
thuc_te — bang bo thu thuc te x ban (vft4v cu / TR3 / FTBE), dung thuoc MOPHONG cu (do_dieu_kien: nguong = phan vi 1 - 0,5 % max diem
tep THAT natvi / naten goc cung ngon ngu fold khac, tren OOF natvi CUA CHINH BAN; cham_tep = decode_file + edit_detected; vu oan = tep that co dong 03).
He so x = ti le bat / ti le bat tren natvi / naten goc OOF cung ban, cung ngon ngu, cung thao tac (p4_dieukien_kenh: / muc goc cung tep nguon, nhu T4.5).
  FT_NAT=<oof natvi cot xoa cua ban ft> + FT_CD / FT_TAG (ft.py) de cham ban ft khac (vd FBBE: FT_TAG=_ba FT_NAT=h6fbbe_vft4v)
  python experts/P4/n1116/thuc_te/bao.py --bo B [B ...] [--ban vft4v TR3 FTBE] --md lanes/P4/moi_1116/BANG_thuc_te.md"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "dd_hoc"))
FT = __import__("ft_dd" if os.environ.get("KV_FT") == "dd" else "ft")
import tt  # noqa: E402
from experts.P4 import common as C  # noqa: E402
from experts.P4 import do_dieu_kien as DK  # noqa: E402

OPS = ("thay", "chen", "xoa")


@__import__("functools").lru_cache(maxsize=None)
def nat(ban: str) -> dict:
    if ban == "vft4v":
        return tt.oof("vft4v")
    if ban.startswith("FBG_"):                                             # = kh.tt_bang; FBG_X1M: cot xoa = FT_NAT
        g, x = tt.oof("fbg_vft4v"), tt.oof("h6ftbe_vft4v" if ban == "FBG_FTBE" else os.environ["FT_NAT"]); out = {}
        for i in g:
            p, q = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(p), len(q)); out[i] = np.c_[p[:m], q[:m]]
        return out
    g, x = tt.oof("h32tr3_vft4v"), tt.oof({"TR3": "h6i8f_vft4v"}.get(ban) or os.environ.get("FT_NAT", "h6ftbe_vft4v"))   # moi ten khac (FTBE, FBBE) = ban ft
    out = {}
    for i in g:
        a, b = np.asarray(g[i], np.float32)[:, 0], np.asarray(x[i], np.float32)[:, 1]; m = min(len(a), len(b))
        out[i] = np.c_[a[:m], b[:m]]
    return out


def bo_diem(ban: str, bo: str) -> dict:
    if ban.startswith("FBG_"):
        return bo_fbg(bo, ban[4:])
    if ban == "vft4v":
        p = os.path.join(C.OOF_DIR, f"vft4v_{bo}.pkl")
        return pickle.load(open(p, "rb")) if os.path.exists(p) else {}
    R = tt.gop_bo(bo)
    if ban == "TR3":
        return {i: np.asarray(r["P"], np.float32)[:, :2] for i, r in R.items()}
    pf = os.path.join(FT.FD, f"day_ft{FT.TAG}_{bo}.pkl")
    if not os.path.exists(pf):
        return {}
    D, H, M6 = pickle.load(open(pf, "rb")), json.load(open(FT.HSF)), {int(f): v for f, v in json.load(open(os.path.join(tt.S.WD, "hang_so.json")))["h6"].items()}
    if ban == "X1M":                                                       # X1 hoc lai (tep_dai/x1m.py): thay x1x / x1g tai dinh + hang so z
        xd = os.environ["X1M_D"]; X = pickle.load(open(os.path.join(xd, f"x1_{bo}.pkl"), "rb")); hx = json.load(open(os.path.join(xd, "hs_x1.json")))
        M6 = {f: {**v, **hx[str(f)]} for f, v in M6.items()}
        R = {i: ({**r, "h6": {**r["h6"], "x1x": X[i][0], "x1g": X[i][1]}} if i in X else r) for i, r in R.items()}
    tb = tt.tep_bo(bo); out = {}
    for i, r in R.items():
        if i not in D:
            continue
        lang, f = str(tb[i][1].get("lang", ""))[:2], tb[i][2]
        P = np.asarray(r["P"], np.float32)[:, :2].copy(); c = FT.ftbe(r, lang, D[i], f, H, M6); m = min(len(P), len(c)); P[:m, 1] = c[:m]; out[i] = P
    return out


def bo_fbg(bo: str, xoa: str = "FTBE") -> dict:
    """= ket_hop/kh.py tt_bang.bo_diem("FBG_FTBE"): cot xoa FTBE, cot 0 vi = cot0_moi voi diem day LoRA bg."""
    sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "ket_hop")); import kh
    P, R, tb = bo_diem(xoa, bo), tt.gop_bo(bo), tt.tep_bo(bo)
    u = pickle.load(open(os.path.join(kh.M01, "ung.pkl"), "rb")); H = kh.hang_so(np.load(os.path.join(kh.FBCD, "oof_ft_bg.npy"))[: len(u["id"])])
    pw = os.path.join(kh.CDK, f"day_ft_bg_{bo}.pkl"); W = pickle.load(open(pw, "rb")) if os.path.exists(pw) else {}
    thieu = 0
    for i in P:
        if str(tb[i][1].get("lang", ""))[:2] != "vi":
            continue
        if i not in W:
            thieu += 1; continue
        r = np.asarray(R[i]["P"], np.float32); wd = np.asarray(W[i], np.float32)
        c = kh.cot0_moi(r[:, 2], r[:, 0], lambda D, wd=wd: np.array([wd[min(int(t), len(wd) - 1)] for t in D], np.float64), H[tb[i][2]])
        m = min(len(c), len(P[i])); P[i][:m, 0] = c[:m]
    if thieu:
        print(f"  CANH BAO {bo}: {thieu} tep vi thieu diem day bg -> giu cot 0 TR3", flush=True)
    return P


def ket_tep(scores: dict, th: dict, recs: list, cond_of) -> list:
    ket = []
    for r in recs:
        i = r["id"]
        if i not in scores:
            continue
        bat, bao = DK.cham_tep(scores[i], th[(r["meta"]["lang"], C.D.person_fold(r["meta"]))], r["meta"])
        ket.append({"cond": cond_of(r), "lang": r["meta"]["lang"], "op": DK.op_of(r["kind"]), "bat": bat, "bao": bao, "id": i})
    return ket


def dem(ket: list, bo_none: bool = False) -> dict:
    """bo_none: bo tep sua khong co thao tac 03 (bat None; vd nen_cuc_bo natvi) — chi dung cho muc goc natvi."""
    a = collections.defaultdict(lambda: [0, 0])
    for k in ket:
        if bo_none and k["op"] != "that" and k["bat"] is None:
            continue
        z = a[(k["cond"], k["lang"], k["op"])]; z[1] += 1; z[0] += bool(k["bao"] if k["op"] == "that" else k["bat"])
    return a


@__import__("functools").lru_cache(maxsize=None)
def muc_nat(ban: str) -> tuple:
    """(nguong, {(lang, op): (bat, n)}) tren natvi / naten goc OOF cua ban."""
    items = C.items_nat(); S_ = nat(ban)
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and not (it["meta"]["lang"] == "vi" and it["meta"].get("source") == "vss" and not os.environ.get("KV_GIU_VSS"))}   # vi: bo VSS nhu thuoc cuoi (b); KV_GIU_VSS=1 -> tau cu (phep thu tai lap)
    th = DK.nguong(S_, real)
    recs = [{"id": i, "meta": it["meta"], "kind": it["kind"]} for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and i in S_]
    a = dem(ket_tep(S_, th, recs, lambda r: "vss" if r["meta"].get("source") == "vss" else "nat"), bo_none=True)
    out = {(lg, o): tuple(np.add(a[("nat", lg, o)], a[("vss", lg, o)]) if o != "that" else a[("nat", lg, o)]) for lg in ("vi", "en") for o in OPS + ("that",)}
    out.update({(lg, "that_vss"): tuple(np.add(a[("nat", lg, "that")], a[("vss", lg, "that")])) for lg in ("vi", "en")})
    return th, out


def o(k, n, base=None):
    if not n:
        return "-"
    s = f"{k}/{n}={k / n:.0%}"
    if base is not None and base[1] and base[0]:
        r = (k / n) / (base[0] / base[1]); s += f" ×{r:.2f}" + ("!" if r < 0.6 else "")
    return s


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", nargs="+", required=True); ap.add_argument("--ban", nargs="+", default=["vft4v", "TR3", "FTBE"])
    ap.add_argument("--md", required=True); a = ap.parse_args()
    LF = ["", "Tach fold (person_fold cua tep; khong co p4_dieukien_kenh):", "", "| bo | ban | fold | vi thay | vi chen | vi xoa | vi vu oan | en thay | en chen | en xoa | en vu oan |", "|---" * 11 + "|"]
    L = ["| bo | ban | tep | vi thay | vi chen | vi xoa | vi vu oan | en thay | en chen | en xoa | en vu oan |", "|---" * 11 + "|"]
    for bo in a.bo:
        recs = [{"id": i, "meta": v[1], "kind": v[3], "src": None} for i, v in tt.tep_bo(bo).items()]
        man = {r["id"]: r for r in json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))}
        for ban in a.ban:
            B = bo_diem(ban, bo)
            if not B:
                L.append(f"| {bo} | {ban} | 0 | (chua co diem) |" + " |" * 7); continue
            th, base = muc_nat(ban)
            if bo == "p4_dieukien_kenh":                                   # T4.5: theo dieu kien, x so muc goc cung tep nguon (goc = OOF natvi cua ban)
                G = bo_diem(ban, bo + "__goc") if ban != "vft4v" else {}      # goc cham lai cung che do (FT-2 int8 nhu tep dieu kien); thieu -> OOF natvi
                S_ = {**nat(ban), **G, **B}; items = C.items_nat(); ket = []
                L.append(f"| {bo} | {ban} | goc cham lai cung che do: {len(G)} tep |" + " |" * 8)
                for r in man.values():
                    if r["id"] not in B or r["src"] not in S_ or (G and r["src"] not in G):
                        continue
                    cond = r["id"][:-len(r["src"]) - 1].split("_", 1)[1]
                    ket += ket_tep(S_, th, [{"id": r["src"], "meta": items[r["src"]]["meta"], "kind": r["kind"]}], lambda _r: "goc")
                    ket += ket_tep(S_, th, [r], lambda _r, c=cond: c)
                seen, uq = set(), []
                for k in ket:
                    if (k["cond"], k["id"]) not in seen:
                        seen.add((k["cond"], k["id"])); uq.append(k)
                A = dem(uq)
                for c in ["goc"] + sorted({k[0] for k in A} - {"goc"}):
                    row = [o(*A[(c, lg, op)], None if c == "goc" else A[("goc", lg, op)]) for lg in ("vi", "en") for op in OPS]
                    row = row[:3] + [o(*A[(c, "vi", "that")])] + row[3:] + [o(*A[(c, "en", "that")])]
                    L.append(f"| {bo}:{c} | {ban} | {sum(A[(c, lg, op)][1] for lg in ('vi', 'en') for op in OPS + ('that',))} | " + " | ".join(row) + " |")
                continue
            tbf = tt.tep_bo(bo); ketx = ket_tep(B, th, recs, lambda r: "x"); A = dem(ketx)
            F = dem([{**k, "cond": "0" if tbf[k["id"]][2] == 0 else "1-4"} for k in ketx])
            for g in ("0", "1-4"):
                if any(F[(g, lg, op)][1] for lg in ("vi", "en") for op in OPS + ("that",)):
                    LF.append(f"| {bo} | {ban} | {g} | " + " | ".join(o(*F[(g, lg, op)]) for lg in ("vi", "en") for op in OPS + ("that",)) + " |")
            row = []
            for lg in ("vi", "en"):
                row += [o(*A[("x", lg, op)], base[(lg, op)]) for op in OPS] + [o(*A[("x", lg, "that")])]
            L.append(f"| {bo} | {ban} | {len(B)} | " + " | ".join(row) + " |")
        print("\n".join(L[-len(a.ban):]), flush=True)
    nn = ["", "Muc goc natvi / naten OOF (cung thuoc, tau vi bo VSS) moi ban; vu oan: khong VSS | co VSS (cung tau):", "",
          "| ban | vi thay | vi chen | vi xoa | vi vu oan (khong VSS) | vi vu oan (co VSS) | en thay | en chen | en xoa | en vu oan |", "|---" * 10 + "|"]
    for ban in a.ban:
        th, b = muc_nat(ban); r = [o(*b[("vi", op)]) for op in OPS + ("that", "that_vss")] + [o(*b[("en", op)]) for op in OPS + ("that",)]
        nn.append(f"| {ban} | " + " | ".join(r) + " |")
        nn.append(f"| {ban} tau ghep / xoa | " + " · ".join(f"{k[0]} f{k[1]} {v[0]:.3f}/{v[1]:.3f}" for k, v in sorted(th.items())) + " |" + " |" * 8)
    md = "\n".join(L + nn + LF) + "\n"
    open(a.md, "w", encoding="utf-8").write(md); print(md); print("->", a.md)


if __name__ == "__main__":
    main()
