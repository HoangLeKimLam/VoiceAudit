# -*- coding: utf-8 -*-
"""P4 - T4.6: sinh CHO SUA NGAN trong TEP DAI (31-120 s) tu kho cao dai (data/scrape/hosts_long_{vi,en}/hosts.jsonl, co moc tung tu ASR).
Moi tep goc -> 1 ban sua (xoa / thay / chen lan luot; cat tai ranh gioi tu; doan cho lay tu CHINH tep do, cach >= 2 s = cung ban ghi; fade 10-50 ms)
+ 1 ban ghi tep that (tro thang toi wav goc, khong chep) de do vu oan tep dai. Bo kenh tap khoa (lockbox.Guard). Chi de CHAM.
Luat P0 24/10 (supplement/P4.md muc 4): BO moi kenh (person) cua tap cham longvi / longen (--loai, mac dinh supplement/kenh_tap_cham_long.md);
hosts_long_vi khong con kenh nao dung duoc -> bo dev chi co en (3 kenh ngoai longen co trong ban cao may nay). --moi-tep 3 = xoa + thay + chen tren cung tep nguon.
  python -m experts.P4.sinh_tep_dai --nguon hosts_long_en --n 999 --moi-tep 3 --ten p4_tepdai_dev_en
  roi: kiem_bo --moi · lockbox check · trich_khung chay --gpu · cham_bo_moi --bo <ten> · do_tep_dai --bo <ten>
  python -m experts.P4.sinh_tep_dai selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4.mo_phong_tay import ghep, xoa

SCRAPE = os.path.join(C.BASE, "data", "scrape")


def ranh_gioi_tu(words: list, dur: float) -> list[float]:
    """moc (giay) giua hai tu lien tiep (diem giua khe), bo 1 s dau / cuoi (ham thuan)."""
    out = [(words[k][2] + words[k + 1][1]) / 2 for k in range(len(words) - 1)]
    return [t for t in out if 1.0 < t < dur - 1.0]


def kenh_cam(md: str) -> set:
    """person bi cam = moi dong '- `...`' trong tep md cua P0 (ham thuan tren noi dung tep)."""
    return {l.strip()[3:-1] for l in open(md, encoding="utf-8") if l.strip().startswith("- `") and l.strip().endswith("`")}


def main() -> None:
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--nguon", default="hosts_long_vi")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--ten", default="p4_tepdai_smoke")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loai", default=os.path.join(C.BASE, "supplement", "kenh_tap_cham_long.md"), help="tep md liet ke kenh tap cham (dong '- `person`')")
    ap.add_argument("--tien-to", dest="tien_to", default="p4td", help="tien to id (doi khi sinh nhieu seed tu cung nguon, tranh trung id / khung)")
    ap.add_argument("--khong-that", dest="khong_that", action="store_true", help="khong them ban ghi tep that (seed phu)")
    ap.add_argument("--moi-tep", dest="moi_tep", type=int, default=1, help="so thao tac tren MOT tep nguon (1 = luan phien, 3 = ca xoa / thay / chen)")
    a = ap.parse_args()
    loai = kenh_cam(a.loai)
    rng = np.random.default_rng(a.seed)
    hosts = [json.loads(l) for l in open(os.path.join(SCRAPE, a.nguon, "hosts.jsonl"), encoding="utf-8")]
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    root = os.path.join(C.BASE, "data_labels", "v6", a.ten)
    recs, bo_khoa, bo_kenh, k = [], 0, 0, 0
    for h in [hosts[j] for j in rng.permutation(len(hosts))]:
        if len([r for r in recs if r["kind"] != "nguyen_ban"]) >= a.n:
            break
        w = os.path.join(SCRAPE, a.nguon, h["source"], h["file"] + ".wav")
        meta0 = {"lang": h.get("lang", "vi"), "source": h["source"], "person": h["person"], "speaker": h.get("cluster"), "host_file": h["file"],
                 "url": h.get("url"), "license": h.get("license"), "tier": "tep_dai"}
        if h["person"] in loai:
            bo_kenh += 1
            continue
        if g.why({"id": a.tien_to + "_" + h["file"], "meta": meta0}) is not None or not os.path.exists(w):
            bo_khoa += 1
            continue
        x, sr = sf.read(w, dtype="float32")
        bds = ranh_gioi_tu(h.get("words") or [], len(x) / sr)
        if len(bds) < 6:
            continue
        that = False
        for _ in range(a.moi_tep):
            op = ("xoa", "thay", "chen")[k % 3]; k += 1
            if op == "xoa":
                out = xoa(x, bds, rng)
            else:
                mid = float(rng.choice(bds))
                far = [t for t in bds if abs(t - mid) >= 2.0]
                out = ghep(x, [mid, mid + 0.001] if op == "chen" else [t for t in bds if abs(t - mid) < 3.0] or [mid], x, far, rng, op == "thay") if len(far) >= 2 else None
            if out is None:
                continue
            y, e = out
            kind = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}[op]
            rid = f"{a.tien_to}_{kind}_{h['file']}"
            e.update(donor_file=None if op == "xoa" else h["file"], donor_where=None if op == "xoa" else "cung_ban_ghi", tool="p4_sinh_tep_dai", nguoi_sua="may")
            os.makedirs(os.path.join(root, kind), exist_ok=True)
            sf.write(os.path.join(root, kind, rid + ".wav"), y, sr, subtype="PCM_16")
            recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{a.ten}/{kind}/{rid}.wav",
                         "meta": {**meta0, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may", "edits": [e]}})
            that = True
        if that and not a.khong_that:
            recs.append({"id": f"{a.tien_to}_that_{h['file']}", "kind": "nguyen_ban", "cfg": "goc", "src": f"{a.tien_to}_that_{h['file']}",
                         "wav": os.path.relpath(w, C.D.V4), "meta": {**meta0, "level1": ["01_nguyen_ban"], "level2": [], "edits": []}})
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    ns = sum(r["kind"] != "nguyen_ban" for r in recs)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {a.ten} — T4.6 cho sua ngan trong tep dai (DEV, chi de cham / phat trien)\n\nNguon `data/scrape/{a.nguon}` (cao, giay phep ghi trong meta.license), seed {a.seed}. "
        f"{ns} tep sua (xoa / thay / chen, {a.moi_tep} thao tac / tep nguon, cat tai ranh gioi tu ASR, doan cho cung tep cach >= 2 s, fade 10-50 ms) + {len(recs) - ns} tep that goc. "
        f"Bo {bo_kenh} tep thuoc kenh tap cham longvi / longen (`{os.path.relpath(a.loai, C.BASE)}`, luat P0 24/10), {bo_khoa} tep tap khoa / thieu wav.\n")
    print(f"{len(recs)} ban ghi ({ns} sua + {len(recs) - ns} that), bo kenh tap cham {bo_kenh}, bo khoa {bo_khoa} -> {root}/manifest.json")


def selftest() -> None:
    words = [["a", 0.0, 1.2], ["b", 1.4, 2.0], ["c", 2.6, 3.0], ["d", 3.1, 9.0], ["e", 9.2, 10.0]]
    b = ranh_gioi_tu(words, 10.0)
    assert np.allclose(b, [1.3, 2.3, 3.05]), b
    ban = kenh_cam(os.path.join(C.BASE, "supplement", "kenh_tap_cham_long.md"))
    assert len(ban) == 47 and "yt:UCAd__HpYO1As5vHX5XhZSCg" in ban and "fosdem:fosdem:2024/k3401" not in ban, len(ban)
    print("sinh_tep_dai selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
