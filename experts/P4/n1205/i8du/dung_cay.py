# -*- coding: utf-8 -*-
"""05/12 (Long: «nhung gi can chay thi xep het len cuda0»): CAY RIENG cho viec DUNG LAI chuoi P4 tren nen INT8 DU TEP (P0 thu 04/12 toi:
3 086 tep OOF FT-4v con diem fp32). Cung TEN tep voi kho goc (khong phai doi ten seed trong ~15 script), nhung:
  - ma (*.py, *.sh) CHEP THAT (KHO tinh tu __file__ -> tro ve cay rieng; duong dan tuyet doi cua kho goc trong ma duoc thay bang cay rieng);
  - du lieu vao = LIEN KET TUONG TRUNG toi kho goc (chi doc);
  - bang / diem trung gian cua chuoi = KHONG lien ket (chuoi phai dung lai; quen buoc nao -> thieu tep -> job loi ngay, khong lang le dung bang cu);
  - .gac/sitecustomize.py: CAM GHI ra ngoai cay (ghi xuyen lien ket vao kho goc -> PermissionError), ghi nhat ky moi tep goc duoc DOC.
KHONG dong vao: experts/P4/nghe_vss*, experts/P4/bo_nghe_vss.py, moi */_quarantine/ (khong chep, khong lien ket), experts/P4/dem/hang (hang doi).
  python experts/P4/n1205/i8du/dung_cay.py [--cay /data/work/longvnm/local/VA_i8du]     (cay da ton tai -> dung, khong ghi de)"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys

GOC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
MA = (".py", ".sh")
ABS = ("/data/work/longvnm/local/VoiceAudit_longvnm", "/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm")
CAM = re.compile(r"^(nghe_vss.*|bo_nghe_vss\.py|_quarantine|__pycache__)$")
# thu muc cache cua chuoi: chi lien ket mo hinh (*.pt) + ngoai le; con lai (bang, diem tai hang, dac trung) phai dung lai
CHUOI = {"n1112_h32": (), "n1111_q06": (r"^whq_pred_f\d\.npy$",), "n1111_q06_i8d": (), "n1113_f3_h32": (), "n1113_f3_h32_bag3": (),
         "n1113_h6i8": (), "n1116_ssl_ghep": (), "n1116_ft_ben": (), "n1116_mep_ghep": (r"^QUYET$",), "n1116_ssl_lon": (),
         "n1120_b2": (r"^rl$", r"^rl\.json$"), "n1118_vong": (), "n1117_ket_hop": (r"^CONG",)}
TR_BO = re.compile(r"^n1115_tr_zip/(zc/h32(_bag3)?|base1)(/|$)")          # TR: giu mo hinh zc/m_s*_f*.pt + du lieu hoc; bo bang / du doan
NEN = re.compile(r"^boundary_oof_ft4v(s1|s2)?[hq]_f\d\.pkl$")              # nen int8 moi: gop.py ghi vao cay
SEED = re.compile(r"ft4v")
# 05/12: cache KET QUA theo TEN bound (tc.py n1113_thuoc_cuoi chi kiem os.path.exists, giai_ma_hoc_*, req10_*, giai_phau, don_bay, n1126_gmh)
# -> lien ket = doc lai so CU lang le. Bo moi tep ten co ft4v + ten chuoi duoi day, va toan bo n1126_gmh (ban dau xoa tay 112 + 9 lien ket).
KQ = re.compile(r"w6b2m3|tr3_|q06i8d|h6i8f|fbgme3|fbgm3|fbg3|fbg_|mepd|h32f3|h32tr3")
# them tay sau khi dung: n1116_ssl_lon/day_w2vbert_m.pkl (lien ket; tam_hn nhom c dung nguyen ban CU)


def bo_qua(rel: str, ten: str) -> bool:
    """True = KHONG lien ket tep / thu muc rel (duong dan tuong doi tu goc kho)."""
    if rel.startswith("experts/P4/oof/"):
        return bool(SEED.search(ten))
    if rel.startswith(".tmp_v6/cache/"):
        return bool(NEN.match(ten)) or (ten.startswith("boundary_oof_gt_") and bool(SEED.search(ten)))
    if rel.startswith(".tmp_v6/results/"):
        return bool(SEED.search(ten))
    if rel.startswith("experts/P4/cache/"):
        r = rel[len("experts/P4/cache/"):]
        if TR_BO.match(r) or r.startswith("n1126_gmh/") or (SEED.search(ten) and KQ.search(ten)):
            return True
        top = r.split("/", 1)[0]
        if top in CHUOI and "/" in r:
            if ten.endswith(".pt"):
                return False
            return not any(re.match(p, r.split("/")[1]) for p in CHUOI[top])
    return rel.startswith("experts/P4/dem/hang")


def chep_ma(s: str, d: str, cay: str) -> None:
    t = open(s, encoding="utf-8", errors="surrogateescape").read()
    for a in ABS:
        t = t.replace(a, cay)
    open(d, "w", encoding="utf-8", errors="surrogateescape").write(t); shutil.copystat(s, d)


def lien(s: str, d: str) -> bool:
    r = os.path.realpath(s)
    if not os.path.exists(r):
        return False
    os.symlink(r, d); return True


def trai(goc_rel: str, cay: str, dem: dict) -> None:
    """Trai cay thu muc goc_rel: thu muc that, ma chep, tep khac lien ket (tru bo_qua / CAM)."""
    for root, dirs, files in os.walk(os.path.join(GOC, goc_rel)):
        rr = os.path.relpath(root, GOC); dst = os.path.join(cay, rr)
        os.makedirs(dst, exist_ok=True)
        giu = []
        for x in dirs:
            rel = os.path.join(rr, x)
            if CAM.match(x) or rel.startswith("experts/P4/dem/hang"):
                continue
            if os.path.islink(os.path.join(root, x)):                    # thu muc lien ket -> lien ket toi dich that
                if not bo_qua(rel, x):
                    dem["lk"] += lien(os.path.join(root, x), os.path.join(dst, x))
                continue
            if rel.startswith("experts/P4/cache/") and TR_BO.match(rel[len("experts/P4/cache/"):] + "/"):
                continue
            giu.append(x)
        dirs[:] = giu
        for f in files:
            rel = os.path.join(rr, f)
            if CAM.match(f) or bo_qua(rel, f):
                dem["bo"] += 1; continue
            s = os.path.join(root, f)
            if f.endswith(MA) and not os.path.islink(s):
                chep_ma(s, os.path.join(dst, f), cay); dem["ma"] += 1
            else:
                dem["lk"] += lien(s, os.path.join(dst, f))


GAC = r'''# -*- coding: utf-8 -*-
"""CHOT CHAN cay VA_i8du (dung_cay.py): cam GHI ra ngoai cay (tru /tmp, /dev, /proc, HF cache); ghi nhat ky tep KHO GOC duoc DOC (GAC_LOG)."""
import builtins, os, sys
_R = os.path.realpath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_G = os.path.realpath(@GOC@)
_OK = (_R,) + tuple(os.path.realpath(p) for p in ("/tmp", "/dev", "/proc", "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf"))
_LOG = os.environ.get("GAC_LOG"); _seen = set(); _open0 = builtins.open; _osopen0 = os.open


def _trong(rp, goc):
    return any(rp == p or rp.startswith(p + os.sep) for p in goc)


def _p(file):
    if isinstance(file, int):
        return None
    try:
        p = os.fspath(file)
    except TypeError:
        return None
    return p.decode(errors="replace") if isinstance(p, bytes) else p


def _kiem(file, ghi):
    p = _p(file)
    if p is None:
        return
    rp = os.path.realpath(p)
    if ghi:
        if not _trong(rp, _OK):
            raise PermissionError(f"GAC: cam ghi ra ngoai cay VA_i8du: {p} -> {rp}")
    elif _LOG and _trong(rp, (_G,)) and rp not in _seen and ("/experts/" in rp or "/.tmp_v6/" in rp):
        _seen.add(rp)
        with _open0(_LOG, "a") as f:
            f.write(rp + "\n")


def _thu_muc(p):
    p = _p(p)
    if p is not None and not _trong(os.path.realpath(os.path.dirname(os.path.abspath(p))), _OK):
        raise PermissionError(f"GAC: cam xoa / doi ten ngoai cay VA_i8du: {p}")


def open(file, mode="r", *a, **k):
    _kiem(file, any(c in mode for c in "wax+")); return _open0(file, mode, *a, **k)


def _os_open(path, flags, *a, **k):
    _kiem(path, bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))); return _osopen0(path, flags, *a, **k)


builtins.open = open
import io  # noqa: E402
io.open = open
os.open = _os_open
for _ten in ("remove", "unlink", "rmdir"):
    _f0 = getattr(os, _ten)
    setattr(os, _ten, (lambda f0: lambda p, *a, **k: (_thu_muc(p), f0(p, *a, **k))[1])(_f0))
for _ten in ("rename", "replace"):
    _f0 = getattr(os, _ten)
    setattr(os, _ten, (lambda f0: lambda s, d, *a, **k: (_thu_muc(s), _thu_muc(d), f0(s, d, *a, **k))[2])(_f0))
_imp0 = builtins.__import__; _xong = set()


def _boc():
    m = sys.modules
    if "torch" not in _xong and "torch.serialization" in m and hasattr(m.get("torch"), "save"):
        _xong.add("torch"); import torch.serialization as S; g = S.save
        def save(obj, f, *a, **k):
            if not hasattr(f, "write"):
                _kiem(f, True)
            return g(obj, f, *a, **k)
        S.save = save; m["torch"].save = save
    if "sf" not in _xong and "soundfile" in m and hasattr(m["soundfile"], "SoundFile"):
        _xong.add("sf"); sfm = m["soundfile"]; w0 = sfm.write; c0 = sfm.SoundFile.__init__
        def write(file, *a, **k):
            _kiem(file, True); return w0(file, *a, **k)
        def init(self, file, mode="r", *a, **k):
            _kiem(file, any(c in mode for c in "wx+")); return c0(self, file, mode, *a, **k)
        sfm.write = write; sfm.SoundFile.__init__ = init


def _imp(name, *a, **k):
    r = _imp0(name, *a, **k)
    if len(_xong) < 2:
        _boc()
    return r


builtins.__import__ = _imp
'''


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--cay", default="/data/work/longvnm/local/VA_i8du"); a = ap.parse_args()
    cay = a.cay
    if os.path.exists(cay):
        sys.exit(f"{cay} da ton tai -> dung (khong ghi de)")
    os.makedirs(cay); dem = {"ma": 0, "lk": 0, "bo": 0}
    for x in sorted(os.listdir(GOC)):
        if x in (".git", "experts", "v6", ".tmp_v6"):
            continue
        lien(os.path.join(GOC, x), os.path.join(cay, x)); dem["lk"] += 1
    trai("v6", cay, dem); trai("experts", cay, dem)
    T = os.path.join(cay, ".tmp_v6"); os.makedirs(T)
    for x in sorted(os.listdir(os.path.join(GOC, ".tmp_v6"))):
        s = os.path.join(GOC, ".tmp_v6", x)
        if x in ("cache", "results"):
            trai(os.path.join(".tmp_v6", x), cay, dem)
        elif x == "wf":
            os.makedirs(os.path.join(T, x))
            for f in os.listdir(s):
                if os.path.isfile(os.path.join(s, f)):
                    chep_ma(os.path.join(s, f), os.path.join(T, x, f), cay) if f.endswith(MA) else shutil.copy2(os.path.join(s, f), os.path.join(T, x, f))
        elif os.path.isdir(s):
            os.makedirs(os.path.join(T, x))
        elif os.path.getsize(s) < 50_000_000:
            shutil.copy2(s, os.path.join(T, x))
    led = os.path.join(cay, "experts", "P4", "dem", "LEDGER.md")
    if os.path.islink(led):
        os.remove(led); shutil.copy2(os.path.join(GOC, "experts", "P4", "dem", "LEDGER.md"), led)
    os.makedirs(os.path.join(cay, ".gac"))
    open(os.path.join(cay, ".gac", "sitecustomize.py"), "w", encoding="utf-8").write(GAC.replace("@GOC@", repr(GOC)))
    print(f"cay {cay}: ma chep {dem['ma']}, lien ket {dem['lk']}, bo qua {dem['bo']}")


if __name__ == "__main__":
    main()
