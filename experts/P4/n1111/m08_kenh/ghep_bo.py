# -*- coding: utf-8 -*-
"""m08_kenh: fuse1' (fu_<tag>_<bo>.pkl) cho bo MOI, dung NGUYEN ham ghep / nap_fold cua experts/P4/ft3_ghep.py (ban goc co danh sach BO co dinh,
khong co bo cua m08). Can oof/fuse1_<bo>.pkl (trich_khung) + ft_ft2_f*_<bo>.pkl + ft_<tag>_f*_<bo>.pkl (ft3.py chambo).
  python experts/P4/n1111/m08_kenh/ghep_bo.py --bo m08_dieukien2 --tag ft4v ft4vs1 ft4vs2"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))
from experts.P4 import common as C  # noqa: E402
from experts.P4.ft3_ghep import ghep, nap_fold  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", required=True)
    ap.add_argument("--tag", nargs="+", required=True)
    a = ap.parse_args()
    fb, a2 = pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{a.bo}.pkl"), "rb")), nap_fold("ft2", a.bo)
    for t in a.tag:
        a3 = nap_fold(t, a.bo)
        o = {i: ghep(fb[i], a2[i], a3[i]) for i in a3 if i in a2 and i in fb}
        assert len(o) >= 0.98 * len(fb), (t, len(o), len(fb), len(a2), len(a3))
        pickle.dump(o, open(os.path.join(C.OOF_DIR, f"fu_{t}_{a.bo}.pkl"), "wb"))
        print(f"{t} {a.bo}: {len(o)}/{len(fb)} tep (ft2 {len(a2)}, {t} {len(a3)})", flush=True)
