# -*- coding: utf-8 -*-
"""Cham chung cac bo tach nguoi tren DataHive (200 s dau, 6 cuoc, bo tap khoa) — CONTEXT #276. Vao: <B>/out/<tag>_<rid>.rttm.
Hai cach anh xa nhan -> kenh that: (a) TOAN doan 200 s (nhan phai nhat quan ca doan = tach nguoi dung nghia); (b) tung cua so 25 s (nhu thu MOSS).
Chi so: dung nguoi tren khung 1 nguoi that; DER khung (bo sot + bao thua + nham nguoi, khong vung dung sai); noi chong uoc vs that.
  python experts/P4/n1115/moss_thu/cham_diar.py ecapa 3d dz nemo"""
import json
import os
import sys

import numpy as np

B = "/data/work/longvnm/local/VoiceAudit_dl/models_ngoai/diar"
S = "/data/work/longvnm/local/VoiceAudit_longvnm/data/scrape/cao_vi_hoithoai"
IDS = ("dh_vi_000001", "dh_vi_000003", "dh_vi_000004", "dh_vi_000005", "dh_vi_000007", "dh_vi_000008")
ST, DUR, W = 0.02, 200.0, 25.0


def mat(turns, a, b):
    n = int(round((b - a) / ST)); out = {}
    for k, s, e in turns:
        s, e = max(s, a), min(e, b)
        if e > s:
            out.setdefault(k, np.zeros(n, bool))[int((s - a) / ST):int((e - a) / ST)] = True
    return out, n


def cham(T, U, a, b):
    A, n = mat(T, a, b); P, _ = mat(U, a, b)
    na = sum(v.astype(int) for v in A.values()) if A else np.zeros(n, int)
    npd = sum(v.astype(int) for v in P.values()) if P else np.zeros(n, int)
    one = na == 1
    mp = {k: max(A, key=lambda c: (u & A[c]).sum()) for k, u in P.items()} if A else {}
    ok = sum(((P[k] & A[mp[k]]) & one).sum() for k in P)
    # DER khung: moi khung, so nguoi that vs uoc; dung = so cap (uoc k -> that mp[k]) trung
    hit = sum((P[k] & A[mp[k]]).sum() for k in P)
    der = (na.sum() - hit + np.maximum(npd - na, 0).sum() * 0 + (npd.sum() - hit)) / max(na.sum(), 1)
    return dict(one=int(one.sum()), dung=int(ok), der_num=float(na.sum() + npd.sum() - 2 * hit), der_den=float(na.sum()),
                ch_t=float((na >= 2).sum() / max((na >= 1).sum(), 1)), ch_u=float((npd >= 2).sum() / max((npd >= 1).sum(), 1)), nu=len(P), nt=len(A))


def doc(p):
    out = []
    for l in open(p):
        f = l.split()
        if f and f[0] == "SPEAKER":
            out.append((f[7], float(f[3]), float(f[3]) + float(f[4])))
    return out


def main():
    tags = sys.argv[1:]
    L = ["# Tách người trên DataHive — 6 cuộc (bỏ tập khoá), 200 s đầu / cuộc; nhãn thật từ 2 kênh stereo", "",
         "Đúng người = tỉ lệ khung 1 người thật gán đúng người (ánh xạ nhãn → kênh theo trùng lặp lớn nhất). DER khung = (sót + thừa + nhầm) / thời lượng lời thật, không vùng dung sai.", "",
         "| bộ | đúng người (toàn đoạn) | DER (toàn đoạn) | đúng người (cửa sổ 25 s) | số nhãn TB / cuộc | nói chồng ước (thật TB) |", "|---|---|---|---|---|---|"]
    for tg in tags:
        a = dict(one=0, dung=0, dn=0.0, dd=0.0); w = dict(one=0, dung=0); nu, ch_u, ch_t, thieu = [], [], [], 0
        for r in IDS:
            p = os.path.join(B, "out", f"{tg}_{r}.rttm")
            if not os.path.exists(p):
                thieu += 1; continue
            T = json.load(open(os.path.join(S, "xu_ly", f"{r}.that.json")))["turns"]; U = doc(p)
            x = cham(T, U, 0, DUR); a["one"] += x["one"]; a["dung"] += x["dung"]; a["dn"] += x["der_num"]; a["dd"] += x["der_den"]
            nu.append(x["nu"]); ch_u.append(x["ch_u"]); ch_t.append(x["ch_t"])
            t0 = 0.0
            while t0 < DUR:
                y = cham(T, U, t0, t0 + W); w["one"] += y["one"]; w["dung"] += y["dung"]; t0 += W
        if not nu:
            L.append(f"| {tg} | (chưa có) | | | | |"); continue
        L.append(f"| {tg}{f' (thiếu {thieu})' if thieu else ''} | **{a['dung'] / max(a['one'], 1):.3f}** | {a['dn'] / max(a['dd'], 1):.3f} | {w['dung'] / max(w['one'], 1):.3f} | "
                 f"{np.mean(nu):.1f} | {np.mean(ch_u):.3f} ({np.mean(ch_t):.3f}) |")
    s = "\n".join(L); print(s)
    open("/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1115/moss_thu/KQ_TACH_NGUOI.md", "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
