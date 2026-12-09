# -*- coding: utf-8 -*-
"""Do mo hinh chuoi P3 (OOF theo fold nguoi noi, train_seq.py --extra-sets) tren BO NGOAI p3nen / p3giong bang NGUONG HE THONG:
nguong = phan vi 1 - q cua diem max (da hau xu ly) tren tep THAT natvi / naten goc cung ngon ngu o fold KHAC (nhu fuse9.Ctx9.th),
q = 0,5 % cho kenh khung den / voi, 0,25 % cho dau nen / giong. Tep bo ngoai duoc cham bang mo hinh cua dung fold nguoi noi cua no.

Ra: ti le bi bao theo (bo, nhan, kieu, cong cu, muc NS / dich, giu kin) cho tung kenh — 02 la TPR, 01 la vu oan — kem KTC Wilson.
CLI: python experts/P3/p3_v3/do_ngoai.py --seq .tmp_v6/cache/p3v2_seq_s3.pkl [--out .tmp_v6/results/p3v3_ngoai_s3.md]"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "p3_v2"))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

from do_p3nen import wilson  # noqa: E402


def key_of(r: dict) -> tuple:
    """(nhan, kieu, cong cu, tham so, giu kin) (ham thuan)."""
    m = r["meta"]
    eds = m.get("edits") or []
    e = (eds or m.get("edits_khong_tinh") or [{}])[0]
    par = e.get("ns_level") if e.get("ns_level") is not None else (abs(e["f0_shift_st"]) if e.get("f0_shift_st") is not None else None)
    if e.get("toc_do_pct") is not None:
        par = f"toc do {abs(e['toc_do_pct']):.0f}%"
    return ("02" if eds else "01", r["kind"], str(e.get("tool_group") or e.get("tool") or "-"), par, bool(m.get("giu_kin")))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--sets", nargs="+", default=["p3nen", "p3giong"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from post import post2, post_raw_mx
    from v6.boundary import detect as D
    from v6.data.kiem_bo import dung_de_hoc
    S = pickle.load(open(a.seq, "rb"))
    fr, hd = S["frames"], S["heads"]
    items = D.load_items(keep=("lang", "level2"))
    # diem tep: max diem khung da hau xu ly (den: post2 mo 21; voi: vi raw_mx / en post2 — nhu ban nop) + dau
    def fscore(i, c, lg):
        s = fr[i][:, c].astype(np.float32)
        return float((post_raw_mx(s, 9, 9) if (c == 1 and lg == "vi") else post2(s, 9, 9, 21, 0.5, 3)).max())
    real = [i for i, it in items.items() if it["set"] in ("v6natvi", "v6naten") and it["cfg"] == "goc" and it["real"] and i in fr]
    lang_r = {i: "en" if items[i]["set"] == "v6naten" else "vi" for i in real}
    sc_r = {i: [fscore(i, 0, lang_r[i]), fscore(i, 1, lang_r[i]), float(hd[i][0]), float(hd[i][1])] for i in real}
    th = {}
    for lg in ("vi", "en"):
        for f in range(5):
            r = [i for i in real if lang_r[i] == lg and items[i]["fold"] != f]
            for k, q in enumerate((0.005, 0.005, 0.0025, 0.0025)):
                th[(lg, f, k)] = float(np.quantile([sc_r[i][k] for i in r], 1 - q))
    L = [f"# Bo ngoai do bang nguong he thong — `{os.path.basename(a.seq)}`", "",
         "Nguong: phan vi diem tep THAT natvi / naten (fold khac, cung ngon ngu): kenh den / voi 0,5 %, dau nen / giong 0,25 %. "
         "Cot = ti le tep bi bao boi tung kenh (02: TPR, 01: vu oan).", "",
         "| bo | ngon ngu | nhan | kieu | cong cu | tham so | giu kin | n | den | voi | nen | giong | bat ky 02 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    agg = defaultdict(lambda: np.zeros(6))
    for st in a.sets:
        for r in json.load(open(os.path.join(BASE, "data_labels", "v6", st, "manifest.json"), encoding="utf-8")):
            i = r["id"]
            if not dung_de_hoc(r) or i not in fr:
                continue
            lg, f = r["meta"]["lang"], D.person_fold(r["meta"])
            s = [fscore(i, 0, lg), fscore(i, 1, lg), float(hd[i][0]), float(hd[i][1])]
            hit = [s[k] >= th[(lg, f, k)] for k in range(4)]
            g = agg[(st, lg) + key_of(r)]
            g += np.r_[1, hit, any(hit)]
    for k, v in sorted(agg.items(), key=lambda t: str(t[0])):
        n = int(v[0])
        cells = [f"{v[j] / n:.2f}" for j in range(1, 6)]
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {k[5] if k[5] is not None else '-'} | {'co' if k[6] else ''} | {n} | " + " | ".join(cells) + " |")
    txt = "\n".join(L) + "\n"
    out = a.out or os.path.join(BASE, ".tmp_v6", "results", f"p3v3_ngoai_{os.path.basename(a.seq)[:-4]}.md")
    open(out, "w", encoding="utf-8").write(txt)
    print(txt)
    print("->", out)


def selftest() -> None:
    r = {"kind": "giong_cuc_bo", "meta": {"edits": [{"tool_group": "psola", "f0_shift_st": -3.0}], "giu_kin": False}}
    assert key_of(r) == ("02", "giong_cuc_bo", "psola", 3.0, False)
    r = {"kind": "doi_toc_do", "meta": {"edits": [], "edits_khong_tinh": [{"tool": "ffmpeg asetrate", "toc_do_pct": -7.2, "f0_shift_st": -1.3}]}}
    assert key_of(r)[0] == "01" and key_of(r)[3] == "toc do 7%"
    print("do_ngoai selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
