# -*- coding: utf-8 -*-
"""20/11 (Long: «xac nhan khong mat nhung cai van xai, van tot va root cua chung»): kiem GOC tren kho local sau khi xoa nhom B.
  (1) moi checkpoint mo hinh trong cac thu muc cache cua ung vien FBGME3_FTBE3 + W6 doc duoc (torch.load / np.load / joblib.load)
  (2) moi tep wav ma natvi / naten + 18 bo thuc te + cac bo p4_* tro toi deu ton tai tren local (khong tro NAS)
  (3) moi symlink trong HF cache (VoiceAudit_dl/.cache/hf, .hf_cache) khong gay; mo hinh nen dung boi ung vien co snapshot
  python experts/P4/n1118/on_dinh_2011/kiem_goc.py > experts/P4/dem/N1120_KIEM_GOC.md"""
from __future__ import annotations

import glob
import json
import os
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te"))
CA = os.path.join(KHO, "experts", "P4", "cache")
DIRS = ["n1116_ssl_ft", "n1116_ft_ben", "n1117_ket_hop", "n1115_tr_zip", "n1111_m01_nen_vi", "n1111_q03_xoa_tvien", "n1113_h6i8", "n1118_vong",
        "n1116_mep_ghep", "n1116_ssl_lon", "n1111_q06_i8d", "n1113_f3_h32_bag3", "n1112_h32", "n1113_x1_cao", "n1116_thuc_te"]
print("# N1120 — kiểm GỐC trên kho local sau khi xoá nhóm B (20/11)\n")

# (1) mo hinh
import numpy as np  # noqa: E402
import torch  # noqa: E402
print("## 1. Checkpoint mô hình đọc được\n\n| thư mục cache | .pt | .npz / .npy | .joblib | lỗi |\n|---|---|---|---|---|")
tong_loi = []
for d in DIRS:
    p = os.path.join(CA, d)
    if not os.path.isdir(p):
        print(f"| {d} | — | — | — | **THIẾU THƯ MỤC** |"); tong_loi.append(d); continue
    n = {"pt": 0, "np": 0, "jl": 0}; loi = []
    for f in glob.glob(os.path.join(p, "**", "*"), recursive=True):
        if os.path.islink(f) and not os.path.exists(f):
            loi.append(f"symlink gãy {os.path.relpath(f, CA)}"); continue
        try:
            if f.endswith(".pt"):
                torch.load(f, map_location="cpu", weights_only=False); n["pt"] += 1
            elif f.endswith(".npz"):
                with np.load(f, allow_pickle=True) as z:
                    [z[k].shape for k in z.files[:3]]
                n["np"] += 1
            elif f.endswith(".npy"):
                np.load(f, mmap_mode="r").shape; n["np"] += 1
            elif f.endswith(".joblib"):
                import joblib; joblib.load(f); n["jl"] += 1
        except Exception as e:  # noqa: BLE001
            loi.append(f"{os.path.relpath(f, CA)}: {type(e).__name__}")
    tong_loi += loi
    print(f"| {d} | {n['pt']} | {n['np']} | {n['jl']} | {len(loi)}{(': ' + '; '.join(loi[:3])) if loi else ''} |")

# (2) du lieu
from experts.P4 import common as C  # noqa: E402
import tt  # noqa: E402
print("\n## 2. Tệp âm thanh mà dữ liệu trỏ tới\n\n| bộ | tệp | có trên local | thiếu | trỏ NAS |\n|---|---|---|---|---|")
items = C.items_nat()
w = [it["wav"] for it in items.values()]
print(f"| natvi + naten (items_nat) | {len(w)} | {sum(os.path.exists(x) for x in w)} | {sum(not os.path.exists(x) for x in w)} | {sum('GuestShare' in x for x in w)} |")
BO = ["p4_tepdai_dev_vi", "p4_tepdai_dev_en", "p4_vangtruoc", "p4_that_ngoai_icsi", "p4_that_ngoai_cven", "p4_that_ngoai_vlsp", "p4_that_ngoai_vlsp2",
      "p4_that_ngoai_fosd", "p4_that_ngoai_fosd2", "p4_that_ngoai_yodas2", "p4_that_ngoai_cvvi", "p4_that_ngoai_datahive", "p4_suatay_claude",
      "p4_suatay_mophong", "p4_dieukien_kenh", "p4_catlang_B", "p4_xoakhop_mophong", "p4_tachkenh", "p4_catlang_A", "p4_suatay_mp",
      "p4_cao_vi_dai", "p4_cao_vi_hoithoai", "p4_cao_vi_hoithoai_dz", "p4_cao_en_dai_d5", "p4_cao_en_dai", "p4_hoc_bien", "p4_dd_tepdai_vi", "p4_dd_tepdai_en"]
for b in BO:
    try:
        tb = tt.tep_bo(b)
    except FileNotFoundError:
        print(f"| {b} | — | — | **không có manifest** | — |"); tong_loi.append(b); continue
    ws = [v[0] for v in tb.values()]; thieu = [x for x in ws if not os.path.exists(x)]
    tong_loi += thieu[:3]
    print(f"| {b} | {len(ws)} | {len(ws) - len(thieu)} | {len(thieu)}{(' (vd ' + thieu[0] + ')') if thieu else ''} | {sum('GuestShare' in x for x in ws)} |")

# (3) HF
print("\n## 3. Cache mô hình HF\n")
for root in (os.path.join(KHO, "..", "VoiceAudit_dl", ".cache", "hf"), os.path.join(KHO, ".hf_cache")):
    root = os.path.normpath(root); gay = []; n = 0
    for dp, dn, fn in os.walk(root):
        for f in fn:
            q = os.path.join(dp, f); n += 1
            if os.path.islink(q) and not os.path.exists(q):
                gay.append(os.path.relpath(q, root))
    tong_loi += gay[:3]
    print(f"- `{root}`: {n} tệp, symlink gãy {len(gay)}{(' (vd ' + gay[0] + ')') if gay else ''}")
hub = os.path.join(KHO, "..", "VoiceAudit_dl", ".cache", "hf", "hub")
for m in ("models--facebook--w2v-bert-2.0", "models--facebook--wav2vec2-xls-r-1b", "models--openai--whisper-small", "models--Gustking--wav2vec2-large-xlsr-deepfake-audio-classification"):
    s = glob.glob(os.path.join(hub, m, "snapshots", "*", "*"))
    print(f"- {m}: {'có' if s else '**THIẾU**'} ({len(s)} tệp snapshot)")
    if not s:
        tong_loi.append(m)
print(f"\n**Tổng lỗi: {len(tong_loi)}**" + (" — " + "; ".join(map(str, tong_loi[:10])) if tong_loi else " ✅"))
