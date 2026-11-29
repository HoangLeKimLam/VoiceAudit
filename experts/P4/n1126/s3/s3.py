# -*- coding: utf-8 -*-
"""S3 (HUONG_FABLE_2611.md, 26/11): BO XAC NHAN chua dung toi — sua tep THAT ngoai mien p4_hoc_am_ngoai (CV vi / FOSD / VLSP / CV en, nguoi noi
khong trung natvi / naten / moi bo cham) -> data_labels/v6/p4_xacnhan_ngoai. CHI CHAM, CAM HOC. Cham ung vien DUNG MOT LAN (ty le bat theo thao tac);
bao nham do tren chinh cac tep goc (S4, cung bo p4_hoc_am_ngoai).
  Moi tep goc -> 1 ban sua, thao tac xoay vong xoa / thay / chen; kieu noi xoay vong «tay» (mo_phong_tay.xoa / ghep: bien khoang lang VAD,
  fade 10-50 ms, +-2 dB) va «khop» (xoa_khop / ghep_khop: kieu sox splice); donor = tep khac cung nguoi neu co, khong thi chinh tep do.
  Luu y: B4V da hoc tep goc VI cua bo nay lam am => khong dung S3 / S4 de do B4V / B3V.
  python experts/P4/n1126/s3/s3.py sinh"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
SET, NGUON, SR = "p4_xacnhan_ngoai", "p4_hoc_am_ngoai", 16000
KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}


def sinh() -> None:
    import tt
    from experts.P4 import mo_phong_tay as M
    rng = np.random.default_rng(2611); tb = tt.tep_bo(NGUON); ids = sorted(tb); rng.shuffle(ids)
    by_p = {}
    for i in ids:
        by_p.setdefault(str(tb[i][1].get("person")), []).append(i)
    root = os.path.join(KHO, "data_labels", "v6", SET); recs = []; dem = {}; bo = 0
    for n, i in enumerate(ids):
        wav, m0 = tb[i][0], tb[i][1]; op = ("xoa", "thay", "chen")[n % 3]; kieu = ("tay", "khop")[(n // 3) % 2]
        x, sr = sf.read(wav, dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
        if sr != SR or len(x) < 2 * SR:
            bo += 1; continue
        bds = M.ranh_gioi(x)
        if len(bds) < 2:
            bo += 1; continue
        khac = [j for j in by_p[str(m0.get("person"))] if j != i]; dj = rng.choice(khac) if khac else i
        donor = sf.read(tb[dj][0], dtype="float32")[0] if dj != i else x; donor = donor.mean(1) if donor.ndim > 1 else donor; dbds = M.ranh_gioi(donor)
        if op == "xoa":
            out = M.xoa(x, bds, rng) if kieu == "tay" else M.xoa_khop(x, bds, rng)
        else:
            out = None if len(dbds) < 2 else (M.ghep(x, bds, donor, dbds, rng, op == "thay") if kieu == "tay" else M.ghep_khop(x, bds, donor, dbds, rng, op == "thay"))
        if out is None:
            bo += 1; continue
        y, e = out; kind = KIND[op]; rid = f"p4xn_{kind}_{len(recs):05d}"
        e.update(donor_file=None if op == "xoa" else dj, donor_where="cung_tep" if dj == i else "cung_nguoi", tool=f"s3_{kieu}", nguoi_sua="MO_PHONG_may")
        os.makedirs(os.path.join(root, kind), exist_ok=True); sf.write(os.path.join(root, kind, rid + ".wav"), y, SR, subtype="PCM_16")
        recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{SET}/{kind}/{rid}.wav",
                     "meta": {"lang": m0.get("lang"), "source": m0.get("source"), "person": m0.get("person"), "speaker": m0.get("speaker"), "host_file": i,
                              "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": f"s3_{kieu}", "edits": [e], "chi_cham": True}})
        dem[(m0.get("lang"), op, kieu)] = dem.get((m0.get("lang"), op, kieu), 0) + 1
    json.dump(recs, open(os.path.join(root, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(root, "README.md"), "w", encoding="utf-8").write(
        f"# {SET} — S3 bộ xác nhận (26/11), CHỈ CHẤM, CẤM HỌC\n\n{len(recs)} tệp sửa từ tệp thật `{NGUON}` (người nói ngoài natvi / naten / mọi bộ chấm). "
        "Mỗi tệp gốc 1 bản sửa; xoá / thay / chèn xoay vòng; kiểu «tay» (biên khoảng lặng VAD, fade 10–50 ms) và «khop» (kiểu sox splice) xoay vòng. "
        "Báo nhầm đo trên chính tệp gốc (S4). B4V đã học tệp gốc vi của bộ nguồn làm âm ⇒ không dùng bộ này để đo B4V / B3V. Mã `experts/P4/n1126/s3/s3.py`.\n")
    print(f"{len(recs)} tep sua -> {root}; bo {bo}; theo (ngon ngu, thao tac, kieu):", {f"{a}|{b}|{c}": v for (a, b, c), v in sorted(dem.items())})


if __name__ == "__main__":
    sinh()
