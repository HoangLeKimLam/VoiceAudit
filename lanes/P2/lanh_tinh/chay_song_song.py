# -*- coding: utf-8 -*-
"""P2 — chay v6.product.e2e_test SONG SONG nhieu tien trinh ma KHONG sua e2e_test.py (tep cua P0).
Moi tien trinh nhan mot phan tep (crc32(id) % N == i), ghi ket qua rieng (tag <tag>_s<i>of<N>), xong thi gop ve e2e_v9F<tag>.json.
Ket qua tung tep khong doi so voi chay mot tien trinh: cung cau hinh, cung dinh tuyen fold.

  bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/lanh_tinh/chay_song_song.py chay --n 4 --tag _p2_lanh -- \
       --sets p2xlanhvi p2xlanhen --n-real 5000 --n-app 0 --no-pdf
  python lanes/P2/lanh_tinh/chay_song_song.py gop --n 4 --tag _p2_lanh        (gop lai khi can)
  python lanes/P2/lanh_tinh/chay_song_song.py selftest

An toan: neu K1 bao «không đọc được tệp» (xay ra khi tien trinh cha bi dung giua chung — ffprobe khong goi duoc) thi phan do DUNG NGAY,
khong ghi dong hong. Chay lai lenh `chay` se tiep tuc tu cho dung (--resume)."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import zlib

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
RES = os.path.join(BASE, ".tmp_v6", "results")
OP = "F"
HONG = "không đọc được tệp"
MA_DUNG_HONG = 3


def phan_cua(rid: str, n: int) -> int:
    return zlib.crc32(rid.encode("utf-8")) % n


def duong_json(tag: str) -> str:
    return os.path.join(RES, f"e2e_v9{OP}{tag}.json")


def tag_phan(tag: str, i: int, n: int) -> str:
    return f"{tag}_s{i}of{n}"


def dong_hong(r: dict) -> bool:
    return any(HONG in s for s in (r.get("k1_reasons") or []))


def doc_dong(path: str) -> tuple[dict, list[dict]]:
    if not os.path.exists(path):
        return {}, []
    d = json.load(open(path, encoding="utf-8"))
    return d.get("meta", {}), d.get("rows", [])


def gieo(tag: str, i: int, n: int) -> int:
    """Dua cac dong hop le da co trong tep chinh vao tep cua phan i (neu phan chua co tep) de --resume bo qua. Tra so dong da gieo."""
    jp = duong_json(tag_phan(tag, i, n))
    if os.path.exists(jp):
        return 0
    meta, rows = doc_dong(duong_json(tag))
    mine = [r for r in rows if phan_cua(r["id"], n) == i and not dong_hong(r)]
    if mine:
        json.dump({"meta": meta, "rows": mine}, open(jp, "w", encoding="utf-8"), ensure_ascii=False, default=float)
    return len(mine)


def gop(tag: str, n: int) -> tuple[int, int]:
    """Gop cac phan + tep chinh cu -> tep chinh (moi id mot dong, bo dong hong). Tra (so dong, so dong hong da bo)."""
    meta, rows = doc_dong(duong_json(tag))
    by_id = {r["id"]: r for r in rows}
    for i in range(n):
        m, rs = doc_dong(duong_json(tag_phan(tag, i, n)))
        meta = m or meta
        by_id.update({r["id"]: r for r in rs})
    ok = [r for r in by_id.values() if not dong_hong(r)]
    meta = {**meta, "song_song": f"{n} tien trinh, gop boi lanes/P2/lanh_tinh/chay_song_song.py"}
    json.dump({"meta": meta, "rows": sorted(ok, key=lambda r: r["id"])}, open(duong_json(tag), "w", encoding="utf-8"), ensure_ascii=False, default=float)
    return len(ok), len(by_id) - len(ok)


def chay_phan(i: int, n: int, tag: str, e2e_args: list[str]) -> None:
    """Trong tien trinh con: e2e_test chi thay cac tep cua phan i; dong hong -> dung ngay."""
    from v6.product import e2e_test as E
    samples0, run_one0 = E.samples, E.run_one

    def samples(*a, **kw):
        S, why = samples0(*a, **kw)
        return [t for t in S if phan_cua(t[1]["id"], n) == i], why

    def run_one(*a, **kw):
        r = run_one0(*a, **kw)
        if dong_hong(r):
            print(f"  phan {i}: K1 khong doc duoc {r['id']} — dung phan nay, khong ghi dong hong", flush=True)
            os._exit(MA_DUNG_HONG)
        return r

    E.samples, E.run_one = samples, run_one
    sys.argv = ["e2e_test", *e2e_args, "--resume", "--tag", tag_phan(tag, i, n)]
    E.main()


def moi_truong_con(luong: int) -> dict[str, str]:
    """Moi tien trinh con chi dung `luong` luong tinh toan: khong de OpenMP / BLAS tu mo them luong va quay cho (ton CPU, nong may)."""
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = str(luong)
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    return env


def chay(n: int, tag: str, e2e_args: list[str], luong: int = 1) -> int:
    log_dir = os.path.join(BASE, ".tmp_v6", "logs")
    os.makedirs(log_dir, exist_ok=True)
    if "--threads" not in e2e_args:
        e2e_args = [*e2e_args, "--threads", str(luong)]
    uu_tien = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)          # nhuong may cho viec khac cua nguoi dung
    procs = []
    for i in range(n):
        print(f"phan {i}/{n}: gieo {gieo(tag, i, n)} dong da co", flush=True)
        log = open(os.path.join(log_dir, f"e2e{tag_phan(tag, i, n)}.log"), "w", encoding="utf-8")
        cmd = [sys.executable, os.path.abspath(__file__), "phan", "--i", str(i), "--n", str(n), "--tag", tag, "--", *e2e_args]
        procs.append(subprocess.Popen(cmd, cwd=BASE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                      env=moi_truong_con(luong), creationflags=uu_tien))
    codes = [p.wait() for p in procs]
    rows, bad = gop(tag, n)
    print(f"ma thoat cac phan: {codes} · da gop {rows} dong (bo {bad} dong hong) -> {duong_json(tag)}", flush=True)
    return 0 if not any(codes) else 1


def selftest() -> None:
    global RES
    import tempfile
    assert {phan_cua(f"id{k}", 4) for k in range(200)} == {0, 1, 2, 3} and phan_cua("abc", 4) == phan_cua("abc", 4)
    assert dong_hong({"k1_reasons": ["04 · “không đọc được tệp” — x"]}) and not dong_hong({"k1_reasons": []}) and not dong_hong({})
    old = RES
    with tempfile.TemporaryDirectory() as tmp:
        RES = tmp
        try:
            ids = [f"t{k}" for k in range(40)]
            main_rows = [{"id": x, "got": "01", "k1_reasons": []} for x in ids[:10]] + [{"id": "bad", "got": "04", "k1_reasons": [f"04 · “{HONG}”"]}]
            json.dump({"meta": {"a": 1}, "rows": main_rows}, open(duong_json("_t"), "w", encoding="utf-8"), ensure_ascii=False)
            seeded = [gieo("_t", i, 3) for i in range(3)]
            assert sum(seeded) == 10 and gieo("_t", 0, 3) == 0                       # khong gieo dong hong; khong gieo lai
            for i in range(3):                                                         # moi phan chay them cac tep cua minh
                m, rs = doc_dong(duong_json(tag_phan("_t", i, 3)))
                assert all(phan_cua(r["id"], 3) == i for r in rs)
                rs += [{"id": x, "got": "02", "k1_reasons": []} for x in ids[10:] if phan_cua(x, 3) == i]
                json.dump({"meta": {"a": 2}, "rows": rs}, open(duong_json(tag_phan("_t", i, 3)), "w", encoding="utf-8"), ensure_ascii=False)
            n_ok, n_bad = gop("_t", 3)
            meta, rows = doc_dong(duong_json("_t"))
            assert (n_ok, n_bad) == (40, 1) and sorted(r["id"] for r in rows) == sorted(ids) and meta["a"] == 2 and "song_song" in meta
        finally:
            RES = old
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chay", "phan", "gop", "selftest"))
    ap.add_argument("--n", type=int, default=4, help="so tien trinh")
    ap.add_argument("--i", type=int, default=0)
    ap.add_argument("--tag", default="_p2_lanh")
    ap.add_argument("--luong", type=int, default=1, help="so luong tinh toan moi tien trinh (mac dinh 1: mat may, hieu qua hon nhieu luong)")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "phan":
        chay_phan(a.i, a.n, a.tag, extra)
    elif a.cmd == "gop":
        print("da gop %d dong, bo %d dong hong" % gop(a.tag, a.n))
    else:
        return chay(a.n, a.tag, extra, a.luong)
    return 0


if __name__ == "__main__":
    sys.exit(main())
