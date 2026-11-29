# -*- coding: utf-8 -*-
"""m08_kenh y 2: FT-4v voi NGAN HANG ON RONG tach khoi bo cham. Lop boc experts/P4/ft4.py (KHONG sua ban goc): nap module ft4 roi THAY bien
toan cuc ft4.NZ (danh sach tep on dung cho kieu "on" / "vang_on" / ...) bang: 60 tep MUSAN cu + cache/n1111_m08_kenh/on/train (MS-SNSD train
khong tieng noi + 8 tep moi truong DEMAND). KHONG chua on/test (bo cham on10b / c / on25b) va on/dev (cong fold 0).
Cong thuc giu nhu FT-4v (thay ft3d dong bang nghe ban kho, tro LoRA r16 12 tang, lr 2e-4, rir_bank_day) — chi doi FT4_KIEU (dat o job,
vd vang:0.55,vang_on:0.25,on:0.20) va ngan hang on. Checkpoint ft_<tag>_f<fold>.pt cung dinh dang -> eval / chambo dung ft3.py.
  FT4_BANK=rir_bank_day.npz FT4_KIEU=... FT3_THEM=p4_hoc_ft3 [FT3_SEED=s] python experts/P4/n1111/m08_kenh/ft4n.py train --fold 0 --tag m08on --thay ft3d --layers 12 --rank 16 --lr 2e-4
  python experts/P4/n1111/m08_kenh/ft4n.py selftest"""
from __future__ import annotations

import glob
import os
import sys

P4 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, P4)
import ft4  # noqa: E402

CACHE = os.path.join(P4, "cache", "n1111_m08_kenh", "on")


def ngan_hang() -> list:
    cu = sorted(glob.glob(os.path.join(ft4.KHO, "data", "musan_noise", "noise", "**", "*.wav"), recursive=True))
    moi = sorted(glob.glob(os.path.join(CACHE, "train", "*.wav")))
    # Claude 11/11 12:25: so NOI DUNG (md5), khong so ten — MS-SNSD dat trung ten giua noise_train va noise_test (vd AirConditioner_1.wav) du la tep khac
    import hashlib
    h = lambda q: hashlib.md5(open(q, "rb").read()).hexdigest()
    cam = {h(p) for d in ("test", "dev") for p in glob.glob(os.path.join(CACHE, d, "*.wav"))}
    assert len(cu) == 60 and len(moi) >= 40, (len(cu), len(moi))
    assert not cam & {h(p) for p in moi}, "train giao test / dev (cung noi dung)"
    return cu + moi


if __name__ == "__main__":
    import argparse
    ft4.NZ = ngan_hang()
    print(f"ft4n: ngan hang on {len(ft4.NZ)} tep (60 MUSAN + {len(ft4.NZ) - 60} MS-SNSD / DEMAND train); KIEU {ft4.KIEU}", flush=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", nargs="?", default="train", choices=["train", "selftest"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="m08on")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--thay", default="ft3d")
    a = ap.parse_args()
    assert a.tag.startswith("m08"), "tag phai bat dau bang khoa m08"
    if a.buoc == "selftest":
        ft4.selftest()
        print("ft4n selftest dat")
    else:
        ft4.train4(a.fold, a.tag, a.lam, n_layers=a.layers, epochs=a.epochs, lr=a.lr, rank=a.rank, thay=a.thay)
