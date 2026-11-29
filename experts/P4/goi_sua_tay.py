# -*- coding: utf-8 -*-
"""P4 - T4.7: dung GOI GIAO VIEC sua tay cho nguoi ngoai nhom (huong dan: lanes/P4/HUONG_DAN_SUA_TAY.md; chuyen ket qua: experts/P4/sua_tay.py).
Moi nguoi sua 1 thu muc nXX/: goc/<id>.wav (tep that nguyen_ban natvi / naten, cfg goc, khong VSS, 4-20 s), nguon/<id>.wav (2 tep khac cua CUNG nguoi
noi cho moi tep goc -> ghep khac ban ghi), phan_cong.csv (tep, kieu, lam_muot, ghi_chu), HUONG_DAN_SUA_TAY.md. Mac dinh 8 nguoi x 20 tep = 160 ca
(>= 50 moi kieu), n01-n04 tieng Viet, n05-n08 tieng Anh (doi tay trong phan_cong neu can). Tap sua tay CHI DE CHAM (P4/CLAUDE §6).
  python -m experts.P4.goi_sua_tay [--nguoi 8 --moi 20 --seed 150] [--ra <thu muc ngoai kho>]
  python -m experts.P4.goi_sua_tay selftest"""
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
import sys
from collections import defaultdict

import soundfile as sf

from experts.P4 import common as C

KIEU = ("xoa", "thay", "chen")


def phan_kieu(n: int, lech: int = 0) -> list[str]:
    """n kieu luan phien xoa / thay / chen, bat dau o vi tri lech (ham thuan)."""
    return [KIEU[(k + lech) % 3] for k in range(n)]


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--nguoi", type=int, default=8)
    ap.add_argument("--moi", type=int, default=20)
    ap.add_argument("--seed", type=int, default=150)
    ap.add_argument("--ra", default=os.path.join(os.path.dirname(C.BASE), "VoiceAudit_dl", "goi_sua_tay"))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    g = Guard(set_name="p4_suatay", allow_unknown_ids=True)
    items = C.items_nat(keep=("lang", "source", "person", "speaker"))
    by = defaultdict(list)                                                 # (lang, person) -> [id]
    for i, v in items.items():
        m = v["meta"]
        if v["kind"] != "nguyen_ban" or v.get("cfg") != "goc" or not v.get("wav") or str(m.get("source")) == "vss" or g.why({"id": i, "meta": m}) is not None:
            continue
        if 4.0 <= sf.info(v["wav"]).duration <= 20.0:
            by[(m.get("lang"), m.get("person"))].append(i)
    if os.path.exists(a.ra):
        sys.exit(f"{a.ra} da co — doi ten / chuyen di truoc (khong ghi de)")
    tong = defaultdict(int)
    nua = a.nguoi // 2
    for lang, nguoi_ds in (("vi", range(1, nua + 1)), ("en", range(nua + 1, a.nguoi + 1))):
        persons = [p for (lg, p), ids in by.items() if lg == lang and len(ids) >= 3]
        rng.shuffle(persons)
        need = a.moi * len(nguoi_ds)
        if len(persons) < need:                                             # it nguoi noi hon so ca -> moi nguoi noi cho nhieu tep goc
            persons = (persons * (need // max(1, len(persons)) + 1))[:need]
        dung = set()
        for k, n in enumerate(nguoi_ds):
            d = os.path.join(a.ra, f"n{n:02d}")
            os.makedirs(os.path.join(d, "goc")); os.makedirs(os.path.join(d, "nguon"))
            rows = []
            for p, kieu in zip(persons[k * a.moi:(k + 1) * a.moi], phan_kieu(a.moi, n)):
                con = [i for i in by[(lang, p)] if i not in dung]             # dung = tep da lam goc; tep nguon duoc dung lai
                if not con:
                    continue
                goc = rng.choice(con)
                nguon = rng.sample([j for j in by[(lang, p)] if j != goc], 2)
                dung.add(goc)
                shutil.copy(items[goc]["wav"], os.path.join(d, "goc", goc + ".wav"))
                for j in nguon:
                    shutil.copy(items[j]["wav"], os.path.join(d, "nguon", j + ".wav"))
                rows.append([goc, kieu, " ".join(nguon), "", ""]); tong[(lang, kieu)] += 1
            with open(os.path.join(d, "phan_cong.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["tep", "kieu", "nguon (tep cung nguoi noi, trong nguon/)", "lam_muot (co / khong)", "ghi_chu"]); w.writerows(rows)
            shutil.copy(os.path.join(C.BASE, "lanes", "P4", "HUONG_DAN_SUA_TAY.md"), d)
            print(f"n{n:02d} ({lang}): {len(rows)} tep goc")
    print("tong:", dict(tong), "=", sum(tong.values()), "ca ->", a.ra)


def selftest() -> None:
    assert phan_kieu(4) == ["xoa", "thay", "chen", "xoa"] and phan_kieu(2, 1) == ["thay", "chen"]
    k = phan_kieu(20 * 8)
    assert min(k.count(x) for x in KIEU) >= 50
    print("goi_sua_tay selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
