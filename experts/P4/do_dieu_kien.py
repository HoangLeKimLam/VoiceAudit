# -*- coding: utf-8 -*-
"""P4 - T4.5: cham mot arm tren bo p4_dieukien THEO TUNG DIEU KIEN: % tep sua bat dung (req_check.edit_detected tren dong
decode_file, nguong 0,5 %/kenh tu tep THAT natvi / naten goc cung ngon ngu o fold KHAC, nhu Ctx9) so voi MUC GOC (cung tep nguon
khong ap dieu kien), va vu oan tren tep that cua tung dieu kien -> bang markdown experts/P4/dem/DIEU_KIEN_<tag>.md.
Diem (T, 2) [ghep, xoa] lay tu --oof <pkl H3> (nhieu tep duoc; tep goc + tep that lay o day, vd fuse1 hoac arm) va / hoac
--score-mod <module|duong dan .py co ham score_file(wav_path, fold=<int>) -> (T, 2)> cho id chua co diem (tep p4_dieukien KHONG co khung XLS-R).
  fold = person_fold(meta) cua tep (= fold tep nguon): score_file PHAI dung model KHONG hoc fold do (OOF, CHUNG §2.3); ham khong nhan
  `fold` -> in canh bao 'KHONG OOF'. Cung thang do: khi co --score-mod thi tep GOC cung duoc cham lai bang score_file (--rescore goc,
  mac dinh); --rescore all cham lai ca tep that dat nguong; --rescore none chi cham tep chua co diem (chi dung khi --oof la CUNG arm).
  Tep dieu kien ma tep goc khong co diem bi bo (mau so goc = mau so dieu kien).
  python -m experts.P4.do_dieu_kien --tag fuse1_smoke --bo p4_dieukien_smoke --oof .tmp_v6/cache/boundary_oof_fuse1.pkl --score-mod experts.P4.verify_v1.score [--rescore goc|all|none] [--save-oof experts/P4/oof/dk_<tag>.pkl] [--bo-vss]
  python -m experts.P4.do_dieu_kien selftest"""
from __future__ import annotations

import argparse
import collections
import importlib
import importlib.util
import inspect
import json
import os
import pickle
import sys

import numpy as np

from experts.P4 import common as C

Q = C.OP["f03"]
TRUC = ("goc", "vang03", "vang06", "vang10", "on10", "on25", "opus24", "amrwb", "mp3_32", "chong")
OPS = ("thay", "chen", "xoa", "that")


def op_of(kind: str) -> str:
    return "that" if kind.startswith("nguyen_ban") else "xoa" if kind.startswith("xoa") else "chen" if "chen" in kind else "thay"


def nguong(scores: dict, real: dict, q: float = Q) -> dict:
    """{(lang, fold): (th ghep, th xoa)} = phan vi 1 - q cua max diem tep THAT cung ngon ngu o fold KHAC (real: {id: (lang, fold)})."""
    mx = {i: np.asarray(scores[i], np.float32)[:, :2].max(0) for i in real if i in scores}
    out = {}
    for lg in {v[0] for v in real.values()}:
        for f in range(5):
            v = np.array([mx[i] for i, (l, fo) in real.items() if i in mx and l == lg and fo != f])
            out[(lg, f)] = tuple(float(np.quantile(v[:, c], 1 - q)) for c in (0, 1))
    return out


def cham_tep(P: np.ndarray, th: tuple, meta: dict):
    """(bat dung MOI thao tac 03 | None neu tep that, co dong 03 nao)."""
    from v6.natural import req_check as RC
    P = np.asarray(P, np.float32)
    rows = C.D.decode_file(P, th, len(P) * C.DT)
    eds = [e for e in meta.get("edits", []) if str(e.get("level2", "")).startswith("03")]
    return (all(RC.edit_detected(e, rows) for e in eds) if eds else None), bool(rows)


def bang(ket: list, tag: str = "") -> str:
    """ket: [{cond, lang, op, bat (bool|None), bao (bool)}] -> markdown % bat dung theo cond x ngon ngu x thao tac (so goc, '!' < 60 %), vu oan tep that."""
    agg = collections.defaultdict(lambda: [0, 0])
    for k in ket:
        a = agg[(k["cond"], k["lang"], k["op"])]
        a[1] += 1
        a[0] += bool(k["bao"] if k["op"] == "that" else k["bat"])
    conds = [c for c in TRUC if any(k[0] == c for k in agg)] + sorted({k[0] for k in agg} - set(TRUC))
    L = [f"# T4.5 dieu kien sau khi sua — {tag} (ngan sach {Q:.1%}/kenh, nguong tu tep that goc fold khac)", "",
         "| cond | " + " | ".join(f"{lg} {o}" for lg in ("vi", "en") for o in ("thay", "chen", "xoa", "vu oan")) + " |", "|---" * 9 + "|"]
    for c in conds:
        row = []
        for lg in ("vi", "en"):
            for o in OPS:
                k, n = agg.get((c, lg, o), (0, 0))
                if not n:
                    row.append("-"); continue
                s = f"{k}/{n}={k / n:.0%}"
                g = agg.get(("goc", lg, o))
                if c != "goc" and o != "that" and g and g[0]:
                    r = (k / n) / (g[0] / g[1])
                    s += f" ×{r:.2f}" + ("!" if r < 0.6 else "")
                row.append(s)
        L.append(f"| {c} | " + " | ".join(row) + " |")
    L += ["", "×: ti le so muc goc (chi tieu >= 0,60, '!' = hut); vu oan = tep that co dong 03."]
    return "\n".join(L) + "\n"


def load_score_mod(s: str):
    """-> ham cham(wav, fold) -> (T, 2). Module .py hoac ten module co score_file(wav[, fold]); khong nhan fold -> canh bao KHONG OOF."""
    if s.endswith(".py"):
        spec = importlib.util.spec_from_file_location("p4_score_mod", s)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    else:
        m = importlib.import_module(s)
    return boc_fold(m.score_file)


def boc_fold(fn):
    """fn(wav, fold=..) giu nguyen; fn(wav) -> boc bo fold va canh bao (ham thuan, dung cho selftest)."""
    sig = inspect.signature(fn)
    if "fold" in sig.parameters or any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()):
        return fn
    print("CANH BAO: score_file khong nhan `fold` -> diem tep dieu kien KHONG phai OOF neu model hoc fold cua nguoi noi", file=sys.stderr, flush=True)
    return lambda wav, fold=None: fn(wav)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bo", default="p4_dieukien")
    ap.add_argument("--oof", nargs="*", default=[], help="pkl H3 {id: (T, >=2)}; nhieu tep: tep sau ghi de tep truoc")
    ap.add_argument("--score-mod", help="module / .py co score_file(wav_path, fold) -> (T, 2) cho id chua co diem")
    ap.add_argument("--rescore", choices=("goc", "all", "none"), default="goc",
                    help="voi --score-mod: cham lai tep goc (mac dinh) / ca tep that dat nguong (all) / chi id thieu (none, chi khi --oof cung arm)")
    ap.add_argument("--save-oof", help="luu diem da tinh bang score_file (pkl)")
    ap.add_argument("--bo-vss", action="store_true", help="bo tep that VSS khoi tap dat nguong")
    a = ap.parse_args()
    pkl = {}
    for p in a.oof:
        pkl.update(pickle.load(open(p, "rb")))
    scores = dict(pkl)
    items = C.items_nat()
    real = {i: (it["meta"]["lang"], it["fold"]) for i, it in items.items() if it["set"] in C.NAT and it["cfg"] == "goc" and it["real"]
            and not (a.bo_vss and str(it["meta"].get("source")) == "vss")}
    dk = json.load(open(os.path.join(C.BASE, "data_labels", "v6", a.bo, "manifest.json"), encoding="utf-8"))
    need = {r["id"]: (os.path.normpath(os.path.join(C.D.V4, r["wav"])), C.D.person_fold(r["meta"])) for r in dk}      # (wav, fold)
    goc = {r["src"]: (items[r["src"]]["wav"], items[r["src"]]["fold"]) for r in dk if r["src"] in items}
    need.update(goc)
    need.update({i: (items[i]["wav"], items[i]["fold"]) for i in real})
    lai = (set(goc) if a.rescore == "goc" else set(goc) | set(real) if a.rescore == "all" else set()) if a.score_mod else set()
    miss = [i for i in need if i not in scores or i in lai]
    if miss and a.score_mod:
        sm, new = load_score_mod(a.score_mod), {}
        if a.rescore != "all":
            print("LUU Y: nguong tu tep that trong --oof, diem dieu kien tu --score-mod -> --oof phai la CUNG arm (hoac dung --rescore all)", flush=True)
        print(f"score_file cho {len(miss)} tep ({sum(i in real for i in miss)} tep that nguong, {sum(i in goc for i in miss)} goc, "
              f"{sum(i not in real and i not in goc for i in miss)} dieu kien)", flush=True)
        for k, i in enumerate(miss):
            w, f = need[i]
            if w and os.path.exists(w):
                new[i] = np.asarray(sm(w, fold=f), np.float16)
            if k % 200 == 199:
                print(f"  {k + 1}/{len(miss)}", flush=True)
        scores.update(new)
        if a.save_oof:
            pickle.dump(new, open(a.save_oof, "wb")); print("->", a.save_oof)
    # nguong: tep that lay tu pkl tru khi --rescore all (tep nguyen_ban vua la goc vua la tep that -> khong de diem cham lai lot vao nguong)
    th = nguong(scores if a.rescore == "all" else {**scores, **pkl}, real)
    n0 = len(dk)
    dk = [r for r in dk if r["src"] in scores]                       # goc khong co diem -> bo ca cac hang dieu kien cua tep do
    ket, bo_qua = [], collections.Counter()
    if n0 - len(dk):
        print(f"bo {n0 - len(dk)}/{n0} ban ghi vi tep goc khong co diem", flush=True)
        bo_qua["goc_khong_diem(ban ghi)"] = n0 - len(dk)
    for r in dk:
        lg, f = r["meta"]["lang"], C.D.person_fold(r["meta"])
        for cond, i in (("goc", r["src"]), (r["id"][:-len(r["src"]) - 1].split("_", 1)[1], r["id"])):      # p4dk_<cond>_<id goc>
            if i not in scores:
                bo_qua[cond] += 1; continue
            bat, bao = cham_tep(scores[i], th[(lg, f)], r["meta"])
            ket.append({"cond": cond, "lang": lg, "op": op_of(r["kind"]), "bat": bat, "bao": bao, "id": i})
    # tep goc duoc lap lai moi dieu kien -> giu mot lan
    seen, uniq = set(), []
    for k in ket:
        if (k["cond"], k["id"]) not in seen:
            seen.add((k["cond"], k["id"])); uniq.append(k)
    md = bang(uniq, a.tag) + (f"\nKhong co diem (bo qua): {dict(bo_qua)}\n" if bo_qua else "") + \
        f"\nNguong (lang, fold) -> (ghep, xoa): {json.dumps({f'{k[0]}{k[1]}': [round(x, 4) for x in v] for k, v in sorted(th.items())})}\n"
    os.makedirs(C.DEM, exist_ok=True)
    out = os.path.join(C.DEM, f"DIEU_KIEN_{a.tag}.md")
    open(out, "w", encoding="utf-8").write(md)
    print(md); print("->", out)


def selftest() -> None:
    rng = np.random.default_rng(0)
    real = {f"r{k}": ("vi" if k % 2 else "en", k % 5) for k in range(40)}
    scores = {i: rng.uniform(0, 0.5, size=(100, 2)).astype(np.float32) for i in real}
    th = nguong(scores, real, q=0.1)
    assert len(th) == 10 and all(0 < v[0] <= 0.5 for v in th.values())
    meta = {"edits": [{"level2": "03_ghep_giong_that", "kind": "segment", "sub": "cat_bo", "op": "xoa_loi", "start": 0.8, "end": 1.2, "joint": 1.0}]}
    P = np.zeros((100, 2), np.float32); P[50, 1] = 0.9                       # moi xoa tai 1,0 s
    assert cham_tep(P, (0.6, 0.6), meta) == (True, True)
    assert cham_tep(np.zeros((100, 2), np.float32), (0.6, 0.6), meta) == (False, False)
    assert cham_tep(P, (0.6, 0.6), {"edits": []}) == (None, True)            # tep that bi bao = vu oan
    ket = [{"cond": "goc", "lang": "vi", "op": "xoa", "bat": True, "bao": True}, {"cond": "goc", "lang": "vi", "op": "xoa", "bat": True, "bao": True},
           {"cond": "vang06", "lang": "vi", "op": "xoa", "bat": True, "bao": True}, {"cond": "vang06", "lang": "vi", "op": "xoa", "bat": False, "bao": False},
           {"cond": "vang06", "lang": "vi", "op": "that", "bat": None, "bao": True}, {"cond": "vang06", "lang": "vi", "op": "that", "bat": None, "bao": False}]
    md = bang(ket, "t")
    assert "| goc | - | - | 2/2=100% | - |" in md and "| vang06 | - | - | 1/2=50% ×0.50! | 1/2=50% |" in md, md
    assert op_of("ghep_chen_ky") == "chen" and op_of("xoa_loi_vung") == "xoa" and op_of("nguyen_ban") == "that" and op_of("ghep_thay") == "thay"
    f1 = boc_fold(lambda wav, fold: (wav, fold))
    assert f1("a.wav", fold=3) == ("a.wav", 3)
    f2 = boc_fold(lambda wav: wav)                                   # khong nhan fold -> canh bao, van chay
    assert f2("a.wav", fold=3) == "a.wav"
    print("do_dieu_kien selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
