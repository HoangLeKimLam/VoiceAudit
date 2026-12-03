# -*- coding: utf-8 -*-
"""P2 — SINH CAP DOI CHUNG quy mo lon cho hai dau ca tep: voi moi doan ghi am that ngoai doi (host cao), lay vector gop XLS-R cua
ban GOC, ban DOI GIONG ca tep va ban KHU ON ca tep (cong cu lanes/P2/cao/cong_cu_02.py — da doi chung voi ban cua nhom).

Vi sao: tep that va tep sua cua CUNG mot doan -> mo hinh hoc tren cap buoc phai hoc dau vet cua thao tac, khong hoc «nguon nay la that».
Khong luu wav (chi luu vector): moi ban ghi ra tep tam, qua K1 co ban nhu san pham (vaudit.k1.check), roi Product.encode — cung duong voi trich_gop.py.
Nguon host: vi_moi = data/scrape/p2x_hosts_vi (37 nhom) · vi_cu = hosts_vi (8 nhom) · en_cu = hosts_en (36 nhom); moi nhom lay toi da CAP doan.
Nhom thuoc tap khoa (fold nguoi noi 0 voi nguon cao) bi bo. Chay tren GPU fp32, noi tiep duoc.

Ra: .tmp_v6/cache/p2_cap_ca_tep.npz = {doan, nhom, fold, lang, nguon, loai (goc / giong / nen), ho, buoc, X (n, 6144)}

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/dau_ca_tep/sinh_cap.py [--limit N]
  python lanes/P2/dau_ca_tep/sinh_cap.py selftest"""
from __future__ import annotations

import argparse
import collections
import os
import random
import sys
import tempfile
import time
import zlib
from typing import Any

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "lanh_tinh"))
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "cao"))
import numpy as np  # noqa: E402

RA = os.path.join(BASE, ".tmp_v6", "cache", "p2_cap_ca_tep.npz")
CAP = {"vi_moi": 60, "vi_cu": 120, "en_cu": 40}                      # doan toi da moi nhom kenh, dat truoc
LUU_MOI = 100
SO_LAN_THU = 3
COT = ("doan", "nhom", "fold", "lang", "nguon", "loai", "ho", "buoc")


def chon_theo_nhom(rows: list[dict], cap: int, seed: int) -> list[dict]:
    """Toi da `cap` doan moi nhom, chon tat dinh (ham thuan)."""
    theo: dict[str, list[dict]] = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["file"]):
        theo[r["group"]].append(r)
    out = []
    for g in sorted(theo):
        xs = theo[g]
        random.Random(f"{seed}:{g}").shuffle(xs)
        out += sorted(xs[:cap], key=lambda r: r["file"])
    return out


def hat_giong(file: str) -> int:
    return zlib.crc32(file.encode("utf-8"))


def ke_hoach() -> list[dict]:
    """Danh sach doan se xu ly: {file, nhom, fold, lang, nguon, path}; bo nhom tap khoa (fold 0)."""
    from v6.boundary import detect as D
    from v6.scrape import util as U
    nguon = (("vi_moi", os.path.join(U.SCRAPE, "p2x_hosts_vi", "hosts.jsonl"), "vi"), ("vi_cu", os.path.join(U.hosts_dir("vi"), "hosts.jsonl"), "vi"),
             ("en_cu", os.path.join(U.hosts_dir("en"), "hosts.jsonl"), "en"))
    out, da = [], set()
    for ten, path, lang in nguon:
        for r in chon_theo_nhom(U.read_jsonl(path), CAP[ten], 0):
            fold = D.person_fold({"person": r["group"]})
            if fold == 0 or r["file"] in da:
                continue
            da.add(r["file"])
            out.append({"file": r["file"], "nhom": r["group"], "fold": fold, "lang": lang, "nguon": ten,
                        "path": os.path.join(U.hosts_dir(lang), r["source"], r["file"] + ".wav")})
    return out


def ban_sua(y: np.ndarray, op: str, rng: np.random.Generator) -> tuple[np.ndarray | None, dict]:
    """Mot ban doi giong / khu on ca tep; doi ho neu ho dang thu khong dat cong QC. (None, {}) neu khong ho nao dat."""
    import cong_cu_02 as C2
    for _ in range(SO_LAN_THU):
        fam = str(rng.choice(C2.HO_GIONG if op == "giong" else C2.HO_NEN))
        try:
            z, p = C2.doi_giong(y, fam, int(rng.choice(C2.BUOC)), rng) if op == "giong" else C2.khu_on(y, fam, rng)
        except C2.LoiCongCu:
            continue
        if z is not None:
            return z, p
    return None, {}


class BoLuu:
    def __init__(self) -> None:
        self.d: dict[str, list[Any]] = {k: [] for k in COT}
        self.X: list[np.ndarray] = []
        if os.path.exists(RA):
            z = np.load(RA, allow_pickle=False)
            for k in COT:
                self.d[k] = list(z[k])
            self.X = list(z["X"])

    def xong(self) -> set[str]:
        return {str(f) for f, loai in zip(self.d["doan"], self.d["loai"]) if str(loai) == "goc"}

    def them(self, h: dict, loai: str, ho: str, buoc: int, v: np.ndarray) -> None:
        for k, x in (("doan", h["file"]), ("nhom", h["nhom"]), ("fold", h["fold"]), ("lang", h["lang"]), ("nguon", h["nguon"]), ("loai", loai), ("ho", ho),
                     ("buoc", buoc)):
            self.d[k].append(x)
        self.X.append(np.asarray(v, np.float32))

    def luu(self) -> None:
        tmp = RA + ".tmp.npz"
        np.savez(tmp, X=np.stack(self.X) if self.X else np.zeros((0, 6144), np.float32), **{k: np.array(self.d[k]) for k in COT})
        os.replace(tmp, RA)


def selftest() -> None:
    rows = [{"file": f"f{i}", "group": "a" if i < 5 else "b"} for i in range(8)]
    got = chon_theo_nhom(rows, 2, 0)
    assert len(got) == 4 and collections.Counter(r["group"] for r in got) == {"a": 2, "b": 2} and got == chon_theo_nhom(list(reversed(rows)), 2, 0)
    assert hat_giong("x") == hat_giong("x") != hat_giong("y")
    print("selftest dat")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="chay", choices=("chay", "selftest"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.cmd == "selftest":
        selftest()
        return 0
    import soundfile as sf
    import chay_gpu as G
    G.va_gpu()
    from v6.product.pipeline import Product
    from vaudit import k1
    P = Product(thr="thresholds_v9F.json", threads=2)
    P.ft = None
    B = BoLuu()
    da = B.xong()
    todo = [h for h in ke_hoach() if h["file"] not in da]
    todo = todo[:a.limit] if a.limit else todo
    print(f"da co {len(da)} doan · con {len(todo)} · theo nguon {dict(collections.Counter(h['nguon'] for h in todo))}", flush=True)
    dem: collections.Counter = collections.Counter()
    t0 = time.time()

    def vector(wav: np.ndarray, tmp: str) -> np.ndarray | None:
        sf.write(tmp, np.asarray(wav, np.float32), 16000)
        ck = k1.check(tmp, extended=False)
        if ck["decision"] in ("04", "tu_choi") or not ck.get("channels"):
            return None
        return P.encode(np.asarray(ck["channels"][0], np.float32))[1]

    with tempfile.TemporaryDirectory() as d:
        tmp = os.path.join(d, "x.wav")
        for n, h in enumerate(todo, 1):
            y = sf.read(h["path"], dtype="float32")[0].astype(float)
            v = vector(y, tmp)
            if v is None:
                dem["goc_k1_bo"] += 1
            else:
                B.them(h, "goc", "", 0, v)                           # ban goc luon ghi truoc: danh dau doan da xu ly
                rng = np.random.default_rng(hat_giong(h["file"]))
                for op in ("giong", "nen"):
                    z, p = ban_sua(y, op, rng)
                    vz = vector(z, tmp) if z is not None else None
                    if vz is None:
                        dem[f"{op}_khong_dat"] += 1
                        continue
                    B.them(h, op, str(p["family"]), int(p.get("n_steps", 0)), vz)
            if n % LUU_MOI == 0 or n == len(todo):
                B.luu()
                print(f"  {n}/{len(todo)} · {(time.time() - t0) / n:.2f} s/doan · {dict(dem)}", flush=True)
    print(f"xong: {dict(collections.Counter(map(str, B.d['loai'])))} -> {RA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
