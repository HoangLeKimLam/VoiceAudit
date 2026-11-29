# -*- coding: utf-8 -*-
"""sinh_o 15/11: kiem bang MA rang chỗ sửa nằm đúng nơi nhãn ghi (giong kiem_sua.py cua cao_en_dai, chat hon). GHI meta.kiem_o, khong loc ngam.
Moi ban ghi co meta.ban_do:
  (1) dung lai tep tu NGUON tren dia theo ban do manh (+ dieu kien sau sua neu co) va so tung mau voi wav (lech <= 1,5 LSB 16 bit; DTX <= 1e-3);
  (2) tien to: doan dau tep ra (truoc moi dau tien, tru fade) trung tung mau voi tep nguon (doc lap voi ban do; bo qua khi co dieu kien);
  (3) moi moi noi (cho hai manh khong lien nhau) phai nam trong mot dong edits cua DUNG kenh (ben); moi dong edits phai chua >= 1 moi noi;
      ghep: start / end trung moi noi (+-1 mau, co gian theo toc do); xoa: joint trung moi noi;
  (4) do cac chi tieu: B2 tam 3 cho trong 1 khuc 16 s; B3 khoang ho < 1 s; B4 ty le nang luong nen 5-10 %; B5 muc -40..-26 dBFS,
      cat dinh 0 < ty le <= 1 %, do dai theo toc do; B9 removed == inserted.
Ban ghi «giong het»: hai kenh trung tung mau va trung tep mono nguon.
  .venv/bin/python -X utf8 -B -m experts.P4.thay_nguoi.sinh_o.kiem_o data_labels/v6/<bo>/manifest.json [...]"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4.thay_nguoi.sinh_o import loi as L

SR, Q = L.SR, 1.5 / 32768


def moi_noi(P: list) -> list[float]:
    """Moc (giay, trong tep ra) cua cac cho hai manh lien tiep KHONG lien nhau trong nguon."""
    out, t = [], 0
    for p, q in zip(P, P[1:]):
        t += p[3]
        if not (p[0] == q[0] and p[1] == q[1] and p[2] + p[3] == q[2]):
            out.append(t / SR)
    return out


def kiem_ban_ghi(r: dict) -> dict:
    from experts.P4.thay_nguoi.sinh_o.sinh_o import dieu_kien
    m = r["meta"]
    y = sf.read(os.path.normpath(os.path.join(L.BASE, "data_labels", "realistic_v4", r["wav"])), dtype="float32", always_2d=True)[0]
    k: dict = {"loi": []}
    if m.get("hai_kenh") == "giong_het":
        x = L.doc(m["nguon_mono"])[:, 0]
        k["hai_kenh_trung"] = bool(np.array_equal(y[:, 0], y[:, 1]))
        k["trung_nguon"] = bool(len(x) == len(y) and np.abs(y[:, 0] - x).max() <= Q)
        if not (k["hai_kenh_trung"] and k["trung_nguon"]):
            k["loi"].append("giong_het")
        k["dat"] = not k["loi"]
        return k
    dk = m.get("dieu_kien")
    eds = m.get("edits") or []
    lech = 0.0
    for ch, P in m["ban_do"].items():
        c = int(ch)
        z = L.lam(P)
        ref = dieu_kien(z, dk) if dk else z
        n = min(len(ref), len(y))
        if abs(len(ref) - len(y)) > 0:
            k["loi"].append(f"do_dai_kenh{c}")
        d = float(np.abs(np.clip(ref[:n], -1, 1) - y[:n, c]).max())
        lech = max(lech, d)
        if d > (1e-3 if dk and dk["loai"] == "dtx" else Q):
            k["loi"].append(f"dung_lai_kenh{c}")
        if not dk:                                                     # (2) tien to doc lap
            p0 = P[0]; nf = int(SR * p0[6] / 1000) + 1
            src = L.doc(p0[0])[p0[2]:p0[2] + p0[3] - nf, p0[1]]
            if not np.abs(src - y[:len(src), c]).max() <= Q:
                k["loi"].append(f"tien_to_kenh{c}")
        # (3) moi noi <-> nhan
        sc = (dk["up"] / dk["down"]) if dk and dk["loai"] == "toc_do" else 1.0
        mn = [t * sc for t in moi_noi(P)]
        mine = [e for e in eds if e.get("ben") in (None, "ca_hai") or e.get("ben") == ("trai", "phai")[c]]
        tol = 1.5 / SR + (0.002 if sc != 1 else 0)
        for t in mn:
            if not any(e["start"] - tol <= t <= e["end"] + tol for e in mine):
                k["loi"].append(f"moi_noi_ngoai_nhan_kenh{c}@{t:.3f}")
        for e in mine:
            if e["op"] == "xoa_loi":
                ok = any(abs(t - e["joint"]) <= tol for t in mn)
            else:
                ok = any(abs(t - e["start"]) <= tol for t in mn) and any(abs(t - e["end"]) <= tol for t in mn)
            if not ok:
                k["loi"].append(f"nhan_khong_co_moi_noi_kenh{c}@{e['start']:.3f}")
    k["lech_max"] = round(lech, 6)
    # (4) chi tieu cua o
    o = m.get("o")
    if o == "B2":
        pts = [e.get("joint", (e["start"] + e["end"]) / 2) for e in eds]
        kh = int(min(pts) // 14)
        k["ba_cho_mot_khuc"] = bool(len(pts) == 3 and max(pts) <= 14 * kh + 16)
        k["loi"] += [] if k["ba_cho_mot_khuc"] else ["B2"]
    if o == "B3":
        iv = sorted((e["joint"], e["joint"]) if e["op"] == "xoa_loi" else (e["start"], e["end"]) for e in eds)
        k["khoang_ho_s"] = round(iv[1][0] - iv[0][1], 3)
        k["loi"] += [] if len(iv) == 2 and 0 < k["khoang_ho_s"] < 1 else ["B3"]
    if o == "B9":
        k["trung_loi"] = all(e.get("removed") == e.get("inserted") and e.get("removed") for e in eds)
        k["loi"] += [] if k["trung_loi"] else ["B9"]
    if dk:
        z = L.lam(m["ban_do"]["0"]); yy = y[:, 0].astype(np.float64)
        if dk["loai"] in ("nen_nhac", "nen_tv"):
            bg = yy / dk["he_so_sau"] - z
            r_ = float((bg ** 2).mean() / ((z.astype(np.float64) ** 2).mean() + (bg ** 2).mean()))
            k["ty_le_nen_do"] = round(r_, 4)
            k["loi"] += [] if 0.045 <= r_ <= 0.105 else ["B4_ty_le"]
        elif dk["loai"] == "muc_thap":
            k["muc_do_dbfs"] = round(L.muc_noi_dbfs(y[:, 0]), 2)
            k["loi"] += [] if -40.5 <= k["muc_do_dbfs"] <= -25.5 else ["B5_muc"]
        elif dk["loai"] == "cat_dinh":
            k["ty_le_cat_do"] = round(float((np.abs(yy) >= 0.99 - 1e-4).mean()), 5)
            k["loi"] += [] if 0 < k["ty_le_cat_do"] <= 0.01 else ["B5_cat"]
        elif dk["loai"] == "toc_do":
            k["ty_le_do_dai"] = round(len(yy) / len(z), 5)
            k["loi"] += [] if abs(k["ty_le_do_dai"] - dk["up"] / dk["down"]) < 1e-3 else ["B5_toc"]
    k["dat"] = not k["loi"]
    return k


def main(paths: list[str]) -> None:
    for p in paths:
        recs = json.load(open(p, encoding="utf-8"))
        bad = 0
        for r in recs:
            if "ban_do" in r["meta"] or r["meta"].get("hai_kenh") == "giong_het":
                r["meta"]["kiem_o"] = kiem_ban_ghi(r)
                bad += not r["meta"]["kiem_o"]["dat"]
        json.dump(recs, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        loi = {}
        for r in recs:
            for e in (r["meta"].get("kiem_o") or {}).get("loi", []):
                loi[e.split("@")[0]] = loi.get(e.split("@")[0], 0) + 1
        n = sum("kiem_o" in r["meta"] for r in recs)
        print(f"{p}: kiem {n}, KHONG DAT {bad}; loi {loi}")


def selftest() -> None:
    P = [["a", 0, 0, 100, 1, 0, 10], ["b", 0, 50, 30, 1, 10, 10], ["a", 0, 100, 50, 1, 10, 0]]
    assert moi_noi(P) == [100 / SR, 130 / SR]
    assert moi_noi([["a", 0, 0, 10, 1, 0, 0], ["a", 0, 10, 10, 1, 0, 0]]) == []


if __name__ == "__main__":
    selftest()
    main(sys.argv[1:])
