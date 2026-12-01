# -*- coding: utf-8 -*-
"""Ghép các ô mã của P1_3011.ipynb thành một script cho Colab CLI (`colab exec -f`), đặt sẵn JOB.
  python experts/P1/cloud/nb_sang_py.py <JOB> <thư mục ra> [UV_LO]   → <thư mục ra>/job_<JOB>.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
job, dst = sys.argv[1], sys.argv[2]
uv_lo = sys.argv[3] if len(sys.argv) > 3 else ""
nb = json.load(open(os.path.join(HERE, "P1_3011.ipynb"), encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
assert cells[0].startswith('JOB = "J12"'), cells[0][:40]
cells[0] = cells[0].replace('JOB = "J12"', f'JOB = "{job}"', 1).replace('UV_LO = ""', f'UV_LO = "{uv_lo}"', 1)
src = "\n\n".join(cells) + "\n"
compile(src, "job", "exec")
out = os.path.join(dst, f"job_{job}.py")
open(out, "w", encoding="utf-8", newline="\n").write(src)
print(out)
