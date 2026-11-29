# -*- coding: utf-8 -*-
"""k06_xoa_en: chay experts/P4/cham_bo_moi.py (verify_v1, doi so y het) nhung KHONG ghi LEDGER.md / MOPHONG_*.md chung (BRIEF §5.3-5.4).
  .venv/bin/python experts/P4/n1011/k06_xoa_en/cham.py --ban k06_xoa_en_sp2w --p6-tron k06_xoa_en_sp2w --cham-nat --bo --jobs 1"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))
from experts.P4 import cham_bo_moi as M  # noqa: E402

M.C.danh_gia = lambda *a, **k: None
M.bang_mophong = lambda *a, **k: None
if __name__ == "__main__" and sys.argv[1:2] == ["selftest"]:
    M.selftest()
elif __name__ == "__main__":
    i = sys.argv.index("--ban") if "--ban" in sys.argv else -1
    assert i > 0 and sys.argv[i + 1].startswith("k06_xoa_en_"), "can --ban k06_xoa_en_*"
    M.main()
