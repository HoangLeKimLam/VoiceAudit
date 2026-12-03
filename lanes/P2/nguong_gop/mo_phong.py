# -*- coding: utf-8 -*-
"""P2 · PHEP THU «nguong gop» (P0 tra loi cau 2 + cau 7, 01/12): dat nguong 6 kenh tren tep that tu nhien + tep that ngoai doi (cao, fold khac),
cung luat phan vi va ngan sach; bao CA HAI cach dat nguong canh nhau, tren:
  (a) OOF natvi / naten (nhan da sua theo cau 7: khu on mot doan = 02) - cung thuoc nhu ghep_thu (fuse9.Ctx9, luat diem);
  (b) ghi am ngoai doi: tep that + ban sua cua chung (scrapevi, scrapeen, p2x_caovi, p2x_caovisua) - giai ma lai tu scores.npz cua luot e2e
      (GPU fp32) bang dung ham san pham + luat ho so (ticket), lencal ap len nguong nhu san pham.
Che do (b):
  sp       nguong trong scores.npz (thresholds_v9F, nhan CU) + xac suat ca tep da hieu chinh   -> phai tai tao dung nhan e2e (kiem cong cu)
  tn_hc    nguong tu nhien tinh lai (nhan MOI) + dau ca tep theo xac suat hieu chinh (>= 0,6, vung xam) = san pham sau khi sua nhan
  tn_diem  nguong tu nhien, dau ca tep theo luat diem tho >= nguong (khong vung xam)                = cung luat voi (a)
  gop_hc   nguong GOP cho 4 kenh doan, dau ca tep giu xac suat hieu chinh
  gop_diem nguong GOP cho ca 6 kenh, dau ca tep theo luat diem                                      = de nghi cau 2
  max_hc / max_diem  nhu tren nhung nguong = max(nguong tu nhien, nguong chi tep ngoai doi): giu ngan sach tren CA HAI quan the
                     (phan vi cua quan the gop co the THAP hon nguong tu nhien khi tep ngoai doi diem thap hon -> vu oan tu nhien tang)
Nhom kenh GIU RIENG (giu_rieng.py) khong vao quan the dat nguong va khong vao bang chinh; --giu-rieng: cham them tap do chung (chay MOT lan / ban chot).
Chay qua hang doi: bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/nguong_gop/mo_phong.py [--giu-rieng]
Kiem: python lanes/P2/nguong_gop/mo_phong.py selftest"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import giu_rieng as GR  # noqa: E402
import nguong as NG  # noqa: E402

RES = os.path.join(BASE, ".tmp_v6", "results")
CACHE = os.path.join(BASE, ".tmp_v6", "cache")
TAGS = {"_p2_scrape_all_gpu": ("scrapevi", "scrapeen"), "_p2_caovi2_gpu": ("p2x_caovi",), "_p2_caovisua2_gpu": ("p2x_caovisua",)}
BO_THAT = ("scrapevi", "scrapeen", "p2x_caovi")                    # tep that ngoai doi gop vao quan the dat nguong
NGAN_SACH = {"F": {"f03": 0.01, "freg": 0.03, "fh": 0.005}, "ns3": {"f03": 0.005, "freg": 0.005, "fh": 0.0025}}
CHE_DO = ("tn_hc", "tn_diem", "gop_hc", "gop_diem", "max_hc", "max_diem")
KIEU = ("tn", "gop", "max")
N_MIN_NGOAI = 30                                                   # it hon -> kieu 'max' giu nguong tu nhien (phan vi qua it tep)
KHOP_TOI_THIEU = 0.99
C04 = ("04", "tu_choi")
ED = ("02", "03")
N_BOOT = 1000
OUT_MD = os.path.join(HERE, "KET_QUA_NGUONG_GOP.md")
OUT_PKL = os.path.join(CACHE, "p2_nguong_gop.pkl")


@dataclass
class Tep:
    id: str
    bo: str
    exp: str
    kind: str
    nhom: str
    fold: int
    lang: str
    got: str
    k1_04: bool
    giu: bool
    kenh: list = field(default_factory=list)              # [{pb, pr, head, T0, dur}]


# ------------------------------------------------------------------ nap du lieu
def nap_cao() -> tuple[list[Tep], Counter]:
    out, bo_qua = [], Counter()
    for tag, bos in TAGS.items():
        with open(os.path.join(RES, f"e2e_v9F{tag}.json"), encoding="utf-8") as fh:
            rows = json.load(fh)["rows"]
        root = os.path.join(BASE, ".tmp_v6", "e2e9", f"e2e_v9F{tag}_s0of1")
        for r in rows:
            if r["set"] not in bos:
                continue
            t = Tep(r["id"], r["set"], r["exp"], r["kind"], str(r["person"]), int(r["fold"]), "", r["got"], r.get("k1") in C04,
                    GR.giu_rieng_cua(r["set"], str(r["person"])))
            p = os.path.join(root, r["id"], "scores.npz")
            if t.k1_04:
                out.append(t)
                continue
            if not 0 <= t.fold < 5:
                raise ValueError(f"{t.id}: fold {t.fold} ngoai 0..4 - se ro vao nguong cua chinh no")
            if not os.path.exists(p):
                raise FileNotFoundError(f"{p}: thieu scores.npz cho tep khong phai K1 04 - mau so se lech")
            z = np.load(p, allow_pickle=True)
            t.lang = str(z["lang"])
            for k in range(int(z["n_ch"])):
                head = json.loads(str(z[f"head{k}"]))
                if not {"nen", "giong"} <= set(head):
                    raise KeyError(f"{t.id}: thieu diem dau ca tep {head}")
                t.kenh.append({"pb": z[f"pb{k}"].astype(np.float32), "pr": z[f"pr{k}"].astype(np.float32), "head": head,
                               "T0": json.loads(str(z[f"T{k}"])), "dur": float(z[f"dur{k}"])})
            out.append(t)
    trung = [i for i, n in Counter(t.id for t in out).items() if n > 1]
    if trung:
        raise ValueError(f"id trung giua cac luot e2e: {trung[:5]}")
    return out, bo_qua


def dur_tep(t: Tep) -> float:
    """Do dai tep (nhu ho so: tep['do_dai_s'] = kenh dai nhat) - dung cho luat ho so (cat mep, <= 50 % tep, khuc 16 s)."""
    return max(ch["dur"] for ch in t.kenh)


def diem_max(t: Tep, lencal: dict, fold_dich: int) -> dict[str, float]:
    """Diem lon nhat moi kenh cua tep (max qua cac kenh am thanh), kenh doan quy ve do dai tham chieu bang sigma lencal cua FOLD DICH
    (fold ma nguong se dung cho no) - dung nghich dao cua theo_do_dai luc cham tep fold do."""
    prm = NG.LC_sigma(lencal, t.lang, fold_dich)
    out = {}
    for ch in t.kenh:
        v = {"ghep": ch["pb"][:, 0].max(), "xoa": ch["pb"][:, 1].max(), "den": ch["pr"][:, 2].max(), "voi": ch["pr"][:, 3].max(),
             "nen": ch["head"]["nen"], "giong": ch["head"]["giong"]}
        for k, s in v.items():
            s = NG.chuan_hoa_do_dai(float(s), k, ch["dur"], prm.get(k), lencal["d_ref"], bool(lencal.get("two_sided")))
            out[k] = max(out.get(k, 0.0), s)
    return out


def quan_the_cao(teps: list[Tep], lencal: dict) -> dict[str, list[tuple[str, int, dict[int, float]]]]:
    """{khoa Ctx9 (b0, r1, h0, ...): [(ngon ngu, fold cua tep, {fold dich: diem da quy ve do dai tham chieu})]}
    - tep that goc cua bo cao, khong giu rieng, khong K1 04. Gia tri cho fold dich == fold cua tep khong bao gio duoc dung."""
    out: dict[str, list] = defaultdict(list)
    for t in teps:
        if t.exp != "01" or t.bo not in BO_THAT or t.giu or t.k1_04:
            continue
        theo_fold = {f: diem_max(t, lencal, f) for f in range(5) if f != t.fold}
        for k in NG.KHOA:
            out[NG.KHOA[k]].append((t.lang, t.fold, {f: d[k] for f, d in theo_fold.items()}))
    return dict(out)


def tao_ctx():
    """Ctx9 (fuse1 / h2, natvi + naten goc, nhan trong manifest hien tai) co the gop them tep that ngoai."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F

    class CtxGop(F9.Ctx9):
        ngoai: dict = {}
        kieu: str = "tn"

        def dat_ngoai(self, ngoai: dict | None, kieu: str = "gop") -> None:
            """kieu: 'tn' (chi tu nhien) · 'gop' (phan vi cua quan the gop) · 'max' (lon hon giua nguong tu nhien va nguong chi tep ngoai doi)."""
            self.ngoai, self.kieu = (ngoai or {}), (kieu if ngoai else "tn")
            self._th, self._r3, self._rr = {}, {}, {}

        def th(self, key: str, vals: dict, q: float) -> dict:
            k = (key, q, self.kieu)
            if k not in self._th:
                ext = self.ngoai.get(key, [])
                out = {}
                for lg in sorted({self.lang[i] for i in self.real}):
                    for f in range(5):
                        v = [vals[i] for i in self.real if self.fold[i] != f and self.lang[i] == lg]
                        x = [d[f] for l_, f_, d in ext if l_ == lg and f_ != f]
                        if self.kieu == "gop":
                            out[(lg, f)] = NG.phan_vi(v + x, q)
                        elif self.kieu == "max" and len(x) >= N_MIN_NGOAI:
                            out[(lg, f)] = max(NG.phan_vi(v, q), NG.phan_vi(x, q))
                        else:
                            out[(lg, f)] = NG.phan_vi(v, q)
                self._th[k] = out
            return self._th[k]

    return CtxGop("fuse1", "fuse1", "h2", F.NAT_SETS)


def nguong_bang(ctx, ns: dict) -> dict[tuple[str, int], dict[str, float]]:
    """{(ngon ngu, fold): {kenh: nguong}} cho 6 kenh tai ngan sach ns, theo quan the hien tai cua ctx (tu nhien hoac gop)."""
    vals = {"b0": {i: ctx.mb[i][0] for i in ctx.real}, "b1": {i: ctx.mb[i][1] for i in ctx.real}, "r0": {i: ctx.mr[i][0] for i in ctx.real},
            "r1": {i: ctx.mr[i][1] for i in ctx.real}, "h0": {i: ctx.HP[i][0] for i in ctx.real}, "h1": {i: ctx.HP[i][1] for i in ctx.real}}
    th = {k: ctx.th(NG.KHOA[k], vals[NG.KHOA[k]], ns[NG.NGAN[k]]) for k in NG.KHOA}
    return {lf: {k: th[k][lf] for k in NG.KHOA} for lf in th["ghep"]}


# ------------------------------------------------------------------ cham
def cham_tep(t: Tep, T_of, hc: bool, lencal: dict, calib: dict) -> tuple[str, list]:
    """(nhan tep, cap 2 cac dong). T_of(t, kenh_am) -> nguong goc (chua lencal)."""
    if t.k1_04:
        return "04", []
    labs, l2, dt = [], [], dur_tep(t)
    for n, ch in enumerate(t.kenh):
        Ta = NG.theo_do_dai(T_of(t, n), t.lang, t.fold, ch["dur"], lencal)
        rows = NG.giai_ma(ch["pb"], ch["pr"], ch["head"], Ta)
        hp = NG.xac_suat_dau(calib, ch["head"], t.lang) if hc else None
        lab, l = NG.nhan_kenh(rows, dt, ch["pb"], ch["pr"], ch["head"], Ta, hp)
        labs.append(lab)
        l2 += l
    return NG.nhan_tep(labs), l2


def cham_het(teps: list[Tep], T_of, hc: bool, lencal: dict, calib: dict) -> dict[str, tuple[str, list]]:
    return {t.id: cham_tep(t, T_of, hc, lencal, calib) for t in teps}


def tu_nhien_oof(ctx, ns: dict) -> dict:
    """Chi so OOF tung bo (fuse9.Ctx9.records + req_check.metrics) + vu oan tep that theo kenh."""
    from v6.natural import req_check as RC
    recs = ctx.records(ns["f03"], ns["freg"], ns["fh"], 0.0)
    by = defaultdict(list)
    for r in recs:
        by[r["set"]].append(r)
    out = {}
    for s, rs in by.items():
        m = {k: float(v) for k, v in RC.metrics(rs).items() if np.isscalar(v)}
        real = [r for r in rs if r["expected"] == "01" and r["final"] != "04"]
        fa = Counter(lv for r in real for lv in {x["level2"] + ("/toan" if x.get("kind") == "global" else "") for x in r["rows"]})
        out[s] = {"m": m, "fa": {k: v / max(len(real), 1) for k, v in fa.items()}, "n_real": len(real)}
    return out


# ------------------------------------------------------------------ bang
def ti_le(k: int, n: int) -> str:
    return f"{k}/{n} = {100 * k / n:.1f} %" if n else "—"


def ci_nhom(rows: list[dict], dk, seed: int = 0) -> str:
    """Khoang 95 % cua ti le dk(r) tren rows, lay mau lai theo NHOM KENH."""
    g = defaultdict(list)
    for r in rows:
        g[r["nhom"]].append(bool(dk(r)))
    keys = sorted(g)
    if len(keys) < 2:
        return ""
    rng, bs = random.Random(seed), []
    for _ in range(N_BOOT):
        v = [x for _ in keys for x in g[keys[rng.randrange(len(keys))]]]
        bs.append(100 * sum(v) / len(v))
    bs.sort()
    return f" ({bs[int(0.025 * N_BOOT)]:.1f}–{bs[int(0.975 * N_BOOT) - 1]:.1f})"


def chi_tieu(teps: list[Tep], nhan: dict) -> dict:
    from v6.product import e2e_test as ET
    rows = [{"id": t.id, "exp": t.exp, "got": nhan[t.id][0], "k1": "04" if t.k1_04 else "nhan", "person": t.nhom, "nhom": t.nhom, "kind": t.kind,
             "l2": nhan[t.id][1]} for t in teps]
    m = ET.contract_metrics(rows, boot=False)
    sc = [r for r in rows if r["k1"] != "04"]
    real = [r for r in sc if r["exp"] == "01"]
    sua = [r for r in sc if r["exp"] in ED]
    return {"m": m, "ci4": ci_nhom(real, lambda r: r["got"] in ED) if real else "", "ci2": ci_nhom(sua, lambda r: r["got"] in ED) if sua else "",
            "fa": Counter(x for r in real if r["got"] in ED for x in set(r["l2"])), "kind": {k: (sum(r["got"] in ED for r in sua if r["kind"] == k),
                                                                                                sum(r["kind"] == k for r in sua)) for k in sorted({r["kind"] for r in sua})},
            "n_nhom": len({r["nhom"] for r in rows})}


def dong_chi_tieu(ten: str, c: dict) -> str:
    m = c["m"]
    r2, r4, r9 = m["req2"], m["req4"], m["req9"]
    return (f"| {ten} | {m['req1']:.3f} | {ti_le(*r2)}{c['ci2']} | {ti_le(*m['req3'])} | **{ti_le(*r4)}**{c['ci4']} | {ti_le(*r9)} |")


def tap_con(teps: list[Tep], giu: bool) -> dict[str, list[Tep]]:
    chon = [t for t in teps if t.giu == giu]
    if giu:
        return {"vi mới — 10 nhóm GIỮ RIÊNG": [t for t in chon if t.bo.startswith("p2x")], "en — 12 nhóm GIỮ RIÊNG": [t for t in chon if t.bo == "scrapeen"]}
    return {"vi cũ (`scrapevi`, 8 nhóm)": [t for t in chon if t.bo == "scrapevi"],
            "vi mới (`p2x_caovi` + bản sửa, 27 nhóm)": [t for t in chon if t.bo.startswith("p2x")],
            "en (`scrapeen`, 23 nhóm)": [t for t in chon if t.bo == "scrapeen"]}


# ------------------------------------------------------------------ chay
def kiem_tai_tao(teps: list[Tep], lencal: dict, calib: dict) -> tuple[list[str], float]:
    nh = cham_het(teps, lambda t, n: t.kenh[n]["T0"], True, lencal, calib)
    khac = [(t.id, t.got, nh[t.id][0]) for t in teps if nh[t.id][0] != t.got]
    ty = 1 - len(khac) / len(teps)
    L = [f"\n## 0. Kiểm công cụ: giải mã lại bằng ngưỡng sản phẩm trong `scores.npz` → khớp nhãn e2e ở {len(teps) - len(khac)}/{len(teps)} tệp ({100 * ty:.2f} %)\n",
         f"Lệch: {Counter((a, b) for _, a, b in khac).most_common(8)}; ví dụ {[x[0] for x in khac[:5]]}.\n"]
    return L, ty


def chay(giu: bool) -> None:
    from v6.product import calib as CB
    with open(os.path.join(RES, "lencal_v9F.json"), encoding="utf-8") as fh:
        lencal = json.load(fh)
    calib = CB.load("h2")
    teps, bo_qua = nap_cao()
    print("nap", len(teps), "tep cao;", dict(bo_qua), flush=True)
    L0, ty = kiem_tai_tao(teps, lencal, calib)
    print("\n".join(L0), flush=True)
    if ty < KHOP_TOI_THIEU:
        raise SystemExit(f"giai ma lai chi khop {100 * ty:.2f} % < {100 * KHOP_TOI_THIEU:.0f} %: cong cu lech san pham, khong lap bang")
    ctx = tao_ctx()
    ngoai = quan_the_cao(teps, lencal)
    KQ: dict = {"bo_qua": dict(bo_qua), "n_quan_the": {k: Counter(l_ for l_, _, _ in v) for k, v in ngoai.items()},
                "n_tu_nhien": Counter(ctx.lang[i] for i in ctx.real)}
    for ten_ns, ns in NGAN_SACH.items():
        T, oof = {}, {}
        for kieu in KIEU:
            ctx.dat_ngoai(None if kieu == "tn" else ngoai, kieu)
            T[kieu], oof[kieu] = nguong_bang(ctx, ns), tu_nhien_oof(ctx, ns)
        nhan = {}
        for cd in CHE_DO:
            kieu, luat = cd.split("_")
            if kieu == "tn" or luat == "diem":
                T_of = lambda t, n, A=T[kieu]: A[(t.lang, t.fold)]                                                  # noqa: E731
            else:                                                       # _hc: kenh doan theo kieu, dau ca tep giu nguong tu nhien (xac suat hieu chinh)
                T_of = lambda t, n, A=T["tn"], B=T[kieu]: {**A[(t.lang, t.fold)], **{k: B[(t.lang, t.fold)][k] for k in NG.DOAN}}   # noqa: E731
            nhan[cd] = cham_het(teps, T_of, luat == "hc", lencal, calib)
        KQ[ten_ns] = {"T": T, "oof": oof, "nhan": nhan}
        print(ten_ns, "xong", flush=True)
    KQ["sp"] = {t.id: t.got for t in teps}
    with open(OUT_PKL, "wb") as fh:
        pickle.dump(KQ, fh)
    import bang_gop as BG
    L = BG.lap_bao_cao(teps, KQ, L0, tap_con(teps, False), tap_con(teps, True) if giu else None)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("->", OUT_MD)


def selftest() -> None:
    t = Tep("a", "scrapevi", "01", "nguyen_ban", "g1", 1, "vi", "01", False, False)
    rows = [{"nhom": "g1", "x": 1}, {"nhom": "g2", "x": 0}]
    assert ci_nhom(rows, lambda r: r["x"]).startswith(" (")
    assert ti_le(1, 4) == "1/4 = 25.0 %" and ti_le(0, 0) == "—"
    assert tap_con([t], False)["vi cũ (`scrapevi`, 8 nhóm)"] == [t]
    print("mo_phong selftest dat")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--giu-rieng", action="store_true", help="cham them tap do chung (nhom giu rieng) - chi chay mot lan cho ban da chot")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    chay(a.giu_rieng)
    return 0


if __name__ == "__main__":
    sys.exit(main())
