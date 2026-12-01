# -*- coding: utf-8 -*-
"""P5 · mo phong LUAT PHAN LOAI DONG GHEP theo diem may (01/12, mo rong DE_XUAT 24/11 'doi_ghep'):
dong ghep mot doan (kenh ranh gioi P0) co diem may (OOF da lam muot, MAX trong dong +-0,25 s) >= t  -> doi thanh 03_chen_giong_may.
Nguong t theo NGON NGU, dat tren cac tep GHEP THAT (khong co may) o FOLD KHAC = phan vi (1 - a) cua diem dong ghep lon nhat moi tep
-> a ~ ty le tep ghep that bi doi nham (Req 6 them). Khong nhin nhan may khi dat nguong.
  .venv/bin/python experts/P5/phan_tich/mo_phong_ghep.py gt_p5_<tag> <oof_lam_muot.pkl> [a1 a2 ...]"""
import collections, copy, pickle, sys
import numpy as np
sys.path.insert(0, ".")
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC

tag, oofp = sys.argv[1], sys.argv[2]
AS = [float(x) for x in sys.argv[3:] if not x.startswith("b=")] or [0.0, 0.002, 0.005, 0.01, 0.02]
BS = [float(x[2:]) for x in sys.argv[3:] if x.startswith("b=")] or [0.0]     # b: bao nham dong MAY tren MOI tep khong may (fold khac)
oof = pickle.load(open(oofp, "rb"))
ctx = F9.Ctx9(tag, tag, tag, F.NAT_SETS)
recs = ctx.records(0.005, 0.005, 0.0025, 0.0025)


def sc(i, x):
    q = oof.get(i)
    if q is None: return 0.0
    q = np.asarray(q[:, 0], float); a = max(0, int((x["start"] - .25) / .02)); b = min(len(q), int((x["end"] + .25) / .02) + 1)
    return float(q[a:b].max()) if b > a else 0.0


def is_real_splice(r):
    et = set(RC.edit_type(e) for e in r["_m"].get("edits") or [])
    return "ghep" in et and not ({"may", "may_file"} & et)


# diem lon nhat tren dong ghep cua moi tep ghep that (de dat nguong)
ref = collections.defaultdict(list)                    # (lang, fold) -> [diem]
for r in recs:
    if r["set"] in ("v6natvi", "v6naten") and is_real_splice(r):
        v = [sc(r["id"], x) for x in RC.live_rows(r) if RC.row_type(x) == "ghep" and RC.is_segment(x)]
        ref[(r["set"], ctx.fold[r["id"]])].append(max(v) if v else 0.0)


def is_no_tts(r):
    return not ({"may", "may_file"} & set(RC.edit_type(e) for e in r["_m"].get("edits") or []))


refm = collections.defaultdict(list)                   # (set, fold) -> diem p lon nhat cua dong MAY mot doan tren tep KHONG may
for r in recs:
    if r["set"] in ("v6natvi", "v6naten") and is_no_tts(r):
        v = [float(x.get("p", 0)) for x in RC.live_rows(r) if RC.row_type(x) == "may" and RC.is_segment(x)]
        refm[(r["set"], ctx.fold[r["id"]])].append(max(v) if v else 0.0)


def thr_m(s, f, b):
    if b <= 0: return -np.inf
    v = np.concatenate([refm[(s, k)] for k in range(5) if k != f and refm[(s, k)]])
    return float(np.quantile(v, 1 - b))


def thr(s, f, a):
    v = np.concatenate([ref[(s, k)] for k in range(5) if k != f and ref[(s, k)]])
    return np.inf if a <= 0 else float(np.quantile(v, 1 - a))


def conv(r, a, doi_toan, b=0.0):
    r = copy.deepcopy(r); tb = thr_m(r["set"], ctx.fold[r["id"]], b)
    rows = [x for x in (r.get("rows") or []) if not (RC.row_type(x) == "may" and RC.is_segment(x) and float(x.get("p", 0)) < tb)]
    glob = any(x.get("level2") == "03_chen_giong_may" and x.get("kind") == "global" for x in rows)
    t = thr(r["set"], ctx.fold[r["id"]], a)
    out = []
    for x in rows:
        if RC.row_type(x) == "ghep" and RC.is_segment(x) and ((doi_toan and glob) or sc(r["id"], x) >= t):
            x = dict(x, level2="03_chen_giong_may")
        out.append(x)
    r["rows"] = out; return r


for b in BS:
  for doi_toan in (False, True):
    for a in AS:
        by = collections.defaultdict(list)
        for r in recs: by[r["set"]].append(conv(r, a, doi_toan, b))
        for s in ("v6natvi", "v6naten"):
            m = RC.metrics(by[s]); g = lambda k: round(float(m.get(k, float("nan"))), 3)
            print(f"b={b:<6} {'doi_ghep+' if doi_toan else ''}a={a:<6} {s} 8a {g('8a')} (P {g('8a_P')} R {g('8a_R')}) 8b {g('8b')} Req6 {g('6')} Req1 {g('1')} Req4 {g('4')} 7a {g('7a')}", flush=True)
