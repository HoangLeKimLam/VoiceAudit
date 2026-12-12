# -*- coding: utf-8 -*-
"""P5 · E3 hau xu ly (giong E1): trung binh truot 25 khung (0,5 s) tren diem khung E1 -> vung vuot nguong du dai cho decode_regions (0,4-8 s).
07/12: tham so 2 = tp / tp=eps,qq,lam -> kenh DOAN ghi diem TUONG PHAN (tuong_phan.py); dau ca tep van tinh tren diem lam muot goc.
Ra: oof_e3m.pkl {id: (T, 1)} · heads_e3m.pkl {"ids", "P": (N, 3)} = top-50 % / phan vi 90 % / trung binh cua diem da lam muot.
07/12: tham so dau=<hau_to khac> -> dau ca tep lay tu oof_e3<hau_to khac>.pkl (kenh doan van tu oof_e3<hau_to>.pkl).
07/12: tham so im=1 -> kenh doan: noi diem tho qua khung im lang (cache e3_moi/im_lang.pkl) roi moi lam muot; dau ca tep khong doi.
07/12: tham so nv=k2,L -> kenh doan = DIEM NO VUNG (no_vung.py: vung r_k2 >= L nhan diem dinh q25 cua vung; diem cao nhat cua tep khong doi).
  python experts/P5/e3_moi/lam_muot.py [hau_to] [tp=eps,qq,lam] [dau=<hau_to goc>] [im=1] [nv=5,0.3]"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2_tuongphan"))
import numpy as np  # noqa: E402

from train import mav  # noqa: E402  (experts/P5/e2_tuongphan/train.py)

SUF = sys.argv[1] if len(sys.argv) > 1 else ""
TP = None; DAU = None; NV = None
for a in sys.argv[2:]:
    if a.startswith("tp"):
        sys.path.insert(0, HERE)
        import tuong_phan as _TP  # noqa: E402
        TP = _TP.tu_chuoi(a[3:])
    elif a.startswith("nv="):
        sys.path.insert(0, HERE)
        from no_vung import no_vung as _NV  # noqa: E402
        _nv = a[3:].split(","); NV = (int(_nv[0]), float(_nv[1]), int(_nv[2]) if len(_nv) > 2 else 0)   # nv=k2,L[,n_min]; n_min 20 = chi noi mep dong da co
    elif a.startswith("dau="):                  # 07/12: dau CA TEP tinh tu OOF khac (vd ban goc khi kenh doan da qua tang kiem chung - kiem_chung.py)
        DAU = pickle.load(open(os.path.join(HERE, f"oof_e3{a[4:]}.pkl"), "rb"))
IMC = None
if any(a.startswith("im") for a in sys.argv[2:]):               # 07/12: im=1 -> noi diem tho qua khung IM LANG truoc khi lam muot (im_lang.py), chi kenh DOAN
    sys.path.insert(0, HERE)
    import im_lang as _IM  # noqa: E402
    IMC = _IM.tai()
oof = pickle.load(open(os.path.join(HERE, f"oof_e3{SUF}.pkl"), "rb"))
out, H = {}, {}
for i, p in oof.items():
    r = p[:, 0].astype(np.float32); q = mav(r, 25); qd = q; sil = None
    if IMC is not None:
        sil = _IM.cua(IMC, i, len(r))
        if sil is not None:
            qd = mav(_IM.noi(r, sil), 25)
    rd = r
    if IMC is not None and sil is not None:
        rd = _IM.noi(r, sil)
    if NV is not None:
        qd = _NV(rd, NV[0], NV[1], qd, NV[2])
    out[i] = (TP(qd) if TP else qd)[:, None].astype(np.float16)
    if DAU is not None and i in DAU:
        q = mav(DAU[i][:, 0].astype(np.float32), 25)
    s = np.sort(q)[::-1]
    H[i] = (float(s[: max(1, len(s) // 2)].mean()), float(np.quantile(q, 0.9)), float(q.mean()))
pickle.dump(out, open(os.path.join(HERE, f"oof_e3m{SUF}.pkl"), "wb"))
hid = sorted(H)
pickle.dump({"ids": hid, "P": np.array([H[i] for i in hid], np.float32)}, open(os.path.join(HERE, f"heads_e3m{SUF}.pkl"), "wb"))
print(len(out), "tep ->", HERE)
