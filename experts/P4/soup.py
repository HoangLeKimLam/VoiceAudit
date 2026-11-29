# -*- coding: utf-8 -*-
"""P4 10/11 (S2) - soup trong so FT nhieu thanh vien CUNG khoi tao (vd ft4v + ft4w): LoRA r ghep thanh hang k*r (A noi theo cot, B noi theo hang,
he so alpha/(k r) vs alpha/r -> nhan B voi 1/k * (k r)/r = 1: dW_soup = (1/k) sum B_i A_i dung bang trung binh dW), tham so con lai trung binh.
Checkpoint cung dinh dang -> ft3.py eval / chambo dung ngay; RTF +0 (LoRA gop vao trong so khi nop).
  .venv/bin/python experts/P4/soup.py --tags ft4v,ft4w --out ft4soup --fold 0"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft3 as F3  # noqa: E402

CDIR = F3.FTM.CDIR


def soup(tags: list, fold: int) -> dict:
    sds = [torch.load(os.path.join(CDIR, f"ft_{t}_f{fold}.pt"), map_location="cpu", weights_only=True) for t in tags]
    assert all(set(s) == set(sds[0]) for s in sds)
    out = {}
    for k in sds[0]:
        if k.endswith(".A"):
            out[k] = torch.cat([s[k] for s in sds], 1)           # (in, k r)
        elif k.endswith(".B"):
            out[k] = torch.cat([s[k] for s in sds], 0)           # (k r, out); he so alpha/(k r) = (1/k) alpha/r -> dung trung binh
        else:
            out[k] = sum(s[k].float() for s in sds) / len(sds)
    return out


def kiem(tags: list, fold: int, out: dict) -> float:
    sds = [torch.load(os.path.join(CDIR, f"ft_{t}_f{fold}.pt"), map_location="cpu", weights_only=True) for t in tags]
    k = next(x for x in out if x.endswith(".A"))[:-2]
    r = sds[0][k + ".A"].shape[1]
    tb = sum(s[k + ".A"] @ s[k + ".B"] * (32.0 / r) for s in sds) / len(sds)
    ms = out[k + ".A"] @ out[k + ".B"] * (32.0 / out[k + ".A"].shape[1])
    return float((tb - ms).abs().max() / (tb.abs().max() + 1e-12))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tags", required=True); ap.add_argument("--out", required=True); ap.add_argument("--fold", type=int, required=True)
    a = ap.parse_args(); tags = a.tags.split(",")
    o = soup(tags, a.fold); e = kiem(tags, a.fold, o); assert e < 1e-5, e
    torch.save(o, os.path.join(CDIR, f"ft_{a.out}_f{a.fold}.pt"))
    print(f"soup {tags} f{a.fold} -> ft_{a.out}_f{a.fold}.pt; sai so dW tuong doi {e:.1e}; hang LoRA {next(v for k, v in o.items() if k.endswith('.A')).shape[1]}")
