# -*- coding: utf-8 -*-
"""k10_nguong: kiem CPU (khong GPU) cho ft4_am.py — light_items co tap am them, setup(fold) dua tap am vao HOC va KHONG vao CHAM, dem am kho vi.
  K10_AM=<manifest> .venv/bin/python experts/P4/n1011/k10_nguong/ft_kiem.py [--fold 0]"""
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ft4_am as F4  # noqa: E402

fold = int(sys.argv[sys.argv.index("--fold") + 1]) if "--fold" in sys.argv else 0
items, wp, tr, te, _ = F4.FTM.setup(fold, 0)
them = [i for i in items if items[i]["set"] == "v6x_k10am"]
assert them, "khong co tep v6x_k10am"
assert not any(items[i]["set"].startswith("v6x_") for i in te), "tap am lot vao CHAM"
assert all(os.path.exists(wp[i]) for i in them), "thieu wav"
am = [i for i in tr if items[i]["real"] and items[i]["cfg"] == "goc" and items[i]["set"] in ("v6natvi", "v6x_k10am")]
print(f"fold {fold}: v6x_k10am {len(them)} tep, vao hoc {sum(i in tr for i in them)}; am kho vi (that goc natvi + k10am) trong hoc {len(am)}; hoc {len(tr)}, cham {len(te)}")
print("FT_KIEM DAT")
