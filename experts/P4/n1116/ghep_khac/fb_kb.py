# -*- coding: utf-8 -*-
"""ghep_khac: cua so fbank 2 s (dinh dang n1113_x1_cao, zc.py doc qua HN_XC) = 2 500 cua so am TR (n1115_tr_zip, chep nguyen) + cua so moi:
  DUONG (y 1): moi mep (start, end) cua thao tac ghep trong p4_dd_khacbg_{vi,en} + p4_dd_voices (ghep khac / cung phong);
  AM (y 0)   : tep THAT cua cac bo do — tam khoang lang tu nhien (chuoi khung < nguong lang >= 80 ms, toi da 3 / tep) + 1 vi tri ngau nhien / tep.
fold -1 (luon o phia hoc): nguoi / kenh YouTube, VOiCES libri:* — khong trung natvi / naten.
  python experts/P4/n1116/ghep_khac/fb_kb.py --ra experts/P4/cache/n1116_ghep_khac/xc"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4 import e2_sua_thuoc as E2  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a2z as AZ  # noqa: E402

TR = os.path.join(C.P4, "cache", "n1115_tr_zip")
BO = ("p4_dd_khacbg_vi", "p4_dd_khacbg_en", "p4_dd_voices")


def lang_tam(x: np.ndarray, k: int, rng) -> list:
    """<= k tam khoang lang tu nhien (giay) cach mep tep >= 1,2 s."""
    e = E2.db10(x); thr = E2.nguong_lang(e); lo = e < thr; out, s = [], None
    for j, v in enumerate(np.r_[lo, False]):
        if v and s is None:
            s = j
        elif not v and s is not None:
            if j - s >= 8 and 1.2 <= (s + j) / 200 <= len(x) / 16000 - 1.2:
                out.append((s + j) / 200)
            s = None
    rng.shuffle(out)
    return out[:k]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ra", required=True); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    os.makedirs(a.ra, exist_ok=True); rng = np.random.default_rng(0)
    F, K, Y, meta = [], [], [], []
    for bo in BO:
        recs = json.load(open(os.path.join(C.BASE, "data_labels", "v6", bo, "manifest.json"), encoding="utf-8"))[: a.limit or None]
        for n, r in enumerate(recs):
            x = AZ.A1.doc_wav(os.path.normpath(os.path.join(C.D.V4, r["wav"]))).astype(np.float32); dur = len(x) / 16000
            if r["kind"] == "nguyen_ban":
                ts = [(t, "lang") for t in lang_tam(x, 3, rng)] + ([(float(rng.uniform(1.2, dur - 1.2)), "ngau_nhien")] if dur > 3 else []); y = 0
            else:
                ts = [(float(e[k]), k) for e in r["meta"]["edits"] if e.get("op") in ("ghep_thay", "ghep_chen") for k in ("start", "end")]; y = 1
            ts = [(t, w) for t, w in ts if 0 < t < dur]
            if not ts:
                continue
            fr = np.array([int(round(t / C.DT)) for t, _ in ts]); W, st, kk = AZ.cua_so(len(x), fr)
            if W != AZ.L:
                continue
            Fb = AZ.fbank([x[s:s + W] for s in st]); o = np.zeros((len(ts), 200, 80), np.float16); o[:, : Fb.shape[1]] = Fb[:, :200]
            F.append(o); K.append(AZ.k_ra(kk)); Y += [y] * len(ts)
            meta += [{"id": r["id"], "bo": bo, "t": t, "vi_tri": w, "lang": r["meta"]["lang"], "person": r["meta"]["person"]} for t, w in ts]
            if n % 500 == 0:
                print(f"  {bo} {n}/{len(recs)}: {len(Y)} cua so", flush=True)
    Fn, Kn, Yn = np.concatenate(F), np.concatenate(K), np.array(Y, np.int8)
    Ft = np.load(os.path.join(TR, "fb_c.npy")); Kt = np.load(os.path.join(TR, "kz_c.npy")); Lt = np.load(os.path.join(TR, "lab_c.npz"))
    np.save(os.path.join(a.ra, "fb_c.npy.tmp.npy"), np.concatenate([Ft, Fn])); os.replace(os.path.join(a.ra, "fb_c.npy.tmp.npy"), os.path.join(a.ra, "fb_c.npy"))
    np.save(os.path.join(a.ra, "kz_c.npy"), np.concatenate([Kt, Kn]))
    np.savez(os.path.join(a.ra, "lab_c.npz"), y=np.r_[Lt["y"], Yn].astype(np.int8), yx=np.r_[Lt["yx"], np.zeros(len(Yn), np.int8)])
    shutil.copy2(os.path.join(TR, "meta_c.json"), os.path.join(a.ra, "meta_tr.json")); json.dump(meta, open(os.path.join(a.ra, "meta_c.json"), "w"))
    from collections import Counter
    c = Counter((m["bo"], m["vi_tri"]) for m in meta)
    print(f"XC: TR {len(Ft)} am + moi {len(Yn)} (duong {int(Yn.sum())}, am {int((Yn == 0).sum())}); {dict(c)} -> {a.ra}")


if __name__ == "__main__":
    main()
