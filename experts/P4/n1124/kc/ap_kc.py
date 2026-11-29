# -*- coding: utf-8 -*-
"""KC (lanes/P4/moi_1116/BAO_KC.md): ap dau KC (diem day _kc) len cot xoa dm3 / dm3l bang ap.ap_dung (khong doi tham so).
  cot   -> oof/kc.pkl, oof/kcl.pkl
  auc   -> chan doan AUC OOF theo loai am (bang tam_kc)
  cong --md M -> cong natvi (so DM3L cho lai, so ung vien cho giu) -> cache/n1124_kc/{QUA_NAT|TRUOT_NAT} (noi dung = ban chon,ngon ngu)"""
import argparse, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1122", "loai"))
import ap as AP  # noqa: E402
O = AP.O; FT8 = AP.FT8; CD = os.path.join(KHO, "experts", "P4", "cache", "n1124_kc"); S3 = AP.S3


def cot(a) -> None:
    K = pickle.load(open(os.path.join(FT8, "day_ft_kc_tatca.pkl"), "rb"))
    for vao, ra in (("dm3", "kc"), ("dm3l", "kcl")):
        U = pickle.load(open(os.path.join(O, f"{vao}.pkl"), "rb")); out = {}; ha = 0
        for i, P in U.items():
            P = np.asarray(P, np.float32).copy(); n = P[:, 1].copy(); P[:, 1] = AP.ap_dung(n, np.asarray(K[i], np.float32)); ha += int((P[:, 1] < n - 1e-6).any()); out[i] = P.astype(np.float16)
        p = os.path.join(O, f"{ra}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(f"{vao} -> {ra}: {len(out)} tep, {ha} tep co dinh bi ha", flush=True)


def auc(a) -> None:
    from sklearn.metrics import roc_auc_score
    T = pickle.load(open(os.path.join(CD, "tam_kc.pkl"), "rb")); o = np.full(len(T["y"]), np.nan)
    for f in range(5):
        x = np.load(os.path.join(FT8, f"oof_kc_f{f}.npy")); o[x[:, 0].astype(int)] = x[:, 1]
    L = ["", "**Chẩn đoán AUC OOF KC (dương = đỉnh tại mối xoá thật, nhóm a)**", "", "| ngôn ngữ | âm | n+ / n− | AUC |", "|---|---|---|---|"]
    for lg in (True, False):
        pos = (T["nhom"] == "a") & (T["vi"] == lg) & (T["y"] == 1)
        for nm, neg in (("mọi âm", (T["vi"] == lg) & (T["y"] == 0)), ("tệp thật natvi", (T["nhom"] == "a") & (T["vi"] == lg) & (T["y"] == 0) & T["real"]),
                        ("tệp sửa (mép ghép / sửa khác)", (T["nhom"] == "a") & (T["vi"] == lg) & (T["y"] == 0) & ~T["real"]), ("tệp thật ngoài miền", (T["nhom"] == "d2") & (T["vi"] == lg))):
            m = pos | neg
            if neg.sum() and pos.sum():
                L.append(f"| {'vi' if lg else 'en'} | {nm} | {pos.sum()} / {neg.sum()} | {roc_auc_score(T['y'][m], o[m]):.3f} |")
    s = "\n".join(L); print(s); open(a.md, "a", encoding="utf-8").write(s + "\n")


def cong(a) -> None:
    TC = os.path.join(KHO, "experts", "P4", "cache", "n1113_thuoc_cuoi")
    R = {(n, s): json.load(open(os.path.join(TC, f"cuoi_gt_p4_{n}_{s}_ns005.json"))) for n in ("w6b2m3", "dm3l", "kc", "kcl") for s in S3}
    m = lambda n, lg, k: float(np.mean([R[(n, s)][lg][k] for s in S3]))  # noqa: E731
    vu = lambda n, lg: sum(R[(n, s)][lg]["vg"] + R[(n, s)][lg]["v03"] for s in S3)  # noqa: E731
    L = ["", "**Cổng natvi KC (đặt trước, BAO_KC.md)** — mục 1, 4 so DM3L; mục 2, 3 so ứng viên W6B2M3", ""]; qua = []
    for ban in ("kc", "kcl"):
        lgd = [lg for lg in ("vi", "en") if m(ban, lg, "7b") >= m("dm3l", lg, "7b") + 0.02]
        ns = {lg: [R[(ban, s)][lg]["7b"] - R[("dm3l", s)][lg]["7b"] for s in S3] for lg in ("vi", "en")}
        ok = [("1. 7b ≥ DM3L + 0,02 ở một ngôn ngữ; ngôn ngữ kia ≥ DM3L − 0,01", bool(lgd) and all(m(ban, lg, "7b") >= m("dm3l", lg, "7b") - 0.01 for lg in ("vi", "en")),
               ", ".join(f"7b {lg} {m('dm3l', lg, '7b'):.4f} → {m(ban, lg, '7b'):.4f}" for lg in ("vi", "en"))),
              ("2. 7a, 10g, 11g ≥ ứng viên − 0,005", min(m(ban, lg, k) - m("w6b2m3", lg, k) for lg in ("vi", "en") for k in ("7a", "10g", "11g")) >= -0.005,
               ", ".join(f"{k} {lg} {m(ban, lg, k) - m('w6b2m3', lg, k):+.4f}" for lg in ("vi", "en") for k in ("7a", "10g", "11g"))),
              ("3. vu oan (vg + v03, tổng 3 nền) ≤ ứng viên + 1", all(vu(ban, lg) - vu("w6b2m3", lg) <= 1 for lg in ("vi", "en")), ", ".join(f"{lg} {vu('w6b2m3', lg)} → {vu(ban, lg)}" for lg in ("vi", "en"))),
              ("4. lãi 7b so DM3L dương cả 3 nền (ngôn ngữ đạt mục 1)", bool(lgd) and all(all(x > 0 for x in ns[lg]) for lg in lgd), "; ".join(f"{lg} " + " / ".join(f"{x:+.3f}" for x in ns[lg]) for lg in ("vi", "en")))]
        q = all(o for _, o, _ in ok); qua += [(ban, lgd, m(ban, "vi", "7b") + m(ban, "en", "7b"))] if q else []
        L += [f"*{ban.upper()}*", ""] + [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + \
             [f"- (báo thêm) 10x vi {m(ban, 'vi', '10x'):.4f}, en {m(ban, 'en', '10x'):.4f}; Req 4 vi {100 * m(ban, 'vi', '4'):.2f} %, en {100 * m(ban, 'en', '4'):.2f} %", "", f"⇒ **{ban.upper()}: {'QUA' if q else 'TRƯỢT'}**", ""]
    chon = None
    if qua:
        qua.sort(key=lambda z: -z[2]); chon = qua[0]
        if len(qua) == 2 and abs(qua[0][2] - qua[1][2]) < 0.005:
            chon = next(z for z in qua if z[0] == "kc")
        L.append(f"⇒ **Chọn {chon[0].upper()}** (ngôn ngữ đạt mục 1: {chon[1]})")
    s = "\n".join(L); print(s); open(a.md, "a", encoding="utf-8").write(s + "\n")
    for f in ("QUA_NAT", "TRUOT_NAT"):
        if os.path.exists(os.path.join(CD, f)):
            os.remove(os.path.join(CD, f))
    open(os.path.join(CD, "QUA_NAT" if chon else "TRUOT_NAT"), "w").write(f"{chon[0]},{chon[1][0]}" if chon else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["cot", "auc", "cong"]); ap.add_argument("--md"); a = ap.parse_args()
    {"cot": cot, "auc": auc, "cong": cong}[a.cmd](a)
