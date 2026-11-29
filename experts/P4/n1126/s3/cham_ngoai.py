# -*- coding: utf-8 -*-
"""26/11: boc experts/P4/n1116/thuc_te/tt.py cham cho bo NGOAI MIEN (p4_hoc_am_ngoai, p4_xacnhan_ngoai): checkpoint FT-2 fp theo fold
(.tmp_v6/cache/ft_ft2_f{k}.pt) da xoa 18/11 (DA_XOA_1811_tmpv6.txt) -> tro FT-2 sang mo hinh san pham h6i8_v1/weights/ft_ft2_cuoi.pt.
Khong ro: nguoi noi cua hai bo nay khong co trong natvi / naten (tap hoc FT-2). Cac thanh phan khac giu mo hinh fold k nhu cu.
  python experts/P4/n1126/s3/cham_ngoai.py --bo B --fold k   (CHI dung cho bo ngoai mien)"""
import argparse, os, sys
_ENV0 = dict(os.environ)                                             # moi truong TRUOC khi nap torch / mo hinh (cho worker f0)
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "thuc_te")); sys.path.insert(0, KHO)
import tt  # noqa: E402
NGOAI = {"p4_hoc_am_ngoai", "p4_xacnhan_ngoai"}
goc = tt.S._duong


def _duong(fold):
    d = dict(goc(fold))
    if fold != 5:
        d["ft2"] = os.path.join(tt.S.WD, "ft_ft2_cuoi.pt")
    return d


tt.S._duong = _duong

# 26/11: librosa.yin (numba gufunc) segfault trong tien trinh da nap torch + mo hinh (dau vao lanh: chay lai dung dau vao do trong Python moi thi
# binh thuong) -> tinh _f0 o worker DOC LAP f0_tho.py (chi numpy + librosa). Cung ham, cung tham so => gia tri y het ham goc.
import pickle as _pk, struct as _st, subprocess as _sp  # noqa: E402
import _p4 as _P4  # noqa: E402
_W = None


def _f0_sach(x):
    global _W
    if _W is None:
        _W = _sp.Popen([sys.executable, "-X", "utf8", "-B", "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)), "f0_tho.py")],
                       stdin=_sp.PIPE, stdout=_sp.PIPE, env={k: _ENV0[k] for k in ("PATH", "HOME", "LANG") if k in _ENV0} | {"OMP_NUM_THREADS": "1"})
    b = _pk.dumps(np.ascontiguousarray(x, dtype=np.float32)); _W.stdin.write(_st.pack("<I", len(b)) + b); _W.stdin.flush()
    n = _st.unpack("<I", _W.stdout.read(4))[0]; return _pk.loads(_W.stdout.read(n))


_P4._f0 = _f0_sach
import numpy as np  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--bo", required=True); ap.add_argument("--fold", type=int, required=True); a = ap.parse_args()
    assert a.bo in NGOAI, f"chi dung cho bo ngoai mien {NGOAI}"
    tt.cham(argparse.Namespace(bo=a.bo, fold=a.fold, shard=0, nshard=1, limit=0, n=8, goc=False))
