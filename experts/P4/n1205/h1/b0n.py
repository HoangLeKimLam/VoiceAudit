# -*- coding: utf-8 -*-
"""05/12 H1 mo lai (thu P0 05/12 muc 2): FT-4v CHI chay tren cua so quanh de cu fuse1 chung — CHUA lech chuan hoa.
13/11 (N1112_H1_B1.md) dong vi diem tai dinh lech p95 0,71: b1.py chay lai CA than XLS-R tren doan cat (chuan hoa song am theo doan, CNN mep,
attention ngan) VA dau FT-4v tru trung vi THEO KHUC (h - median_t(h), j = log1p(d / median_t(d))) tren ngu canh ngan.
San pham da co hs[0] chung ca tep (ctx) -> o day CAT hs[0] cua ca tep (khong chay lai than), chi doi cach lay trung vi cua dau FT-4v:
  A cat      : cua so hs[0], trung vi trong cua so (= cat thang)
  B oracle   : cua so hs[0], trung vi CUA KHUC 32 s chay ca tep (chan doan: phan con lai = do attention ngan, khong sua duoc bang trung vi)
  C hangso   : trung vi = hang so cua mo hinh (trung vi theo phan tu cua trung vi khuc tren 40 tep fold 0 NGOAI tap do)
  D hop      : trung vi tren HOP moi cua so cua tep (khong ton them)
  E4 / E8    : cua so dem them +-4 / +-8 s ngu canh, trung vi trong cua so dem, chi giu phan giua
Cua so = +-2 s quanh khung fuse1 chung (cot ghep / xoa) >= tau (nhu b1). Dau FT-4v fold 0 int8 (nhu b1). Tep = 300 tep cua b1 (cache/n1112_h1/ds.pkl).
CONG DAT TRUOC (CONTEXT #468): o tau 0,01, mot cach THUC DUNG (C / D / E4 / E8) dat CA: tai dinh ca-tep >= 0,1 (top 8 / tep / cot, ca 2 cot FT-4v)
  |dp| p95 <= 0,02, doi phia 0,5 <= 0,5 %, thoi luong phai chay vi (gom dem) <= 0,70 ca tep; VA rieng dinh trong tep CAT THAT (cua so phu < 95 % tep)
  cung |dp| p95 <= 0,02, doi phia <= 0,5 % (tep ngan bi phu tron thi khop hien nhien, khong duoc tinh la bang chung). Dat -> xep do day du (chuoi dung lai tren diem cua so); nhieu cach dat -> it thoi luong nhat.
  hang_so                    -> cache/n1205_h1/hang_so.pt
  chay --shard j --nshard m  -> cache/n1205_h1/b0n_s{j}of{m}.pkl
  gop --nshard m             -> experts/P4/dem/N1205_H1_B0N.md"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4.n1111.q06_rtf import int8_ft4v as Q  # noqa: E402  (khong import v6 cua kho: FTHead lay tu he_thong_p1 nhu b1)

CD = os.path.join(KHO, "experts", "P4", "cache", "n1205_h1")
DS = os.path.join(KHO, "experts", "P4", "cache", "n1112_h1", "ds.pkl")
OOF_I8 = "/data/work/longvnm/local/VA_i8du/.tmp_v6/cache/boundary_oof_ft4vq_f0.pkl"      # OOF FT-4v int8 du tep (kiem khop duong ca tep)
TAUS, DT, W = (0.01, 0.03), 0.02, 100                     # +-2 s
CACH = ("A", "B", "C", "D", "E4", "E8")
THUC = ("C", "D", "E4", "E8")


def nap():
    sys.path.insert(0, Q.HT)
    from v6.product.fthead import FTHead
    mq, L12, ln, fx = Q.nap(1)
    return mq, FTHead(os.path.join(Q.CACHE, "ft_ft4v_f0.pt"), L12, ln, int8=True), fx, FTHead


def than(H, h0):
    """cac tang FT-4v + ln -> h (1, T, D) float (truoc khi tru trung vi)."""
    h = h0
    for layer in H.layers:
        o = layer(h); h = o[0] if isinstance(o, tuple) else o
    return H.ln(h).float()


def duoi(H, h, mh, md=None):
    """= FTHead.chunk_probs sau than(): tru trung vi mh (1,1,D); md None = trung vi theo thoi gian cua d (nhu goc) -> (probs (T, n), md)."""
    import torch
    import torch.nn.functional as Fn
    p = H.proj(h - mh).float()
    d = Fn.pad((p[:, 1:] - p[:, :-1]).abs(), (0, 0, 1, 0))
    md = d.median(dim=1, keepdim=True).values if md is None else md
    j = torch.log1p(d / (md + 1e-6))
    out = H.tcn(torch.cat([p, j], -1).transpose(1, 2))
    return torch.softmax(out[0].float(), 0).T.cpu().numpy(), md


def trung_vi(h):
    return h.median(dim=1, keepdim=True).values


def ca_tep(mq, H, fx, y):
    """nhu Q.diem nhung tra them hs[0] ca tep (ghep khuc bo nua chong) + trung vi (mh, md) cua khuc chua moi khung."""
    import torch
    n, L, ov = len(y), int(Q.CHUNK_S * Q.SR), int(Q.OVL_S * Q.SR)
    starts = list(range(0, max(1, n - ov), L - ov)) or [0]
    ps, hs, MH, MD = [], [], [], []; ca_tep.t = 0.0
    for ci, s0 in enumerate(starts):
        seg = y[s0:s0 + L]
        if len(seg) < Q.SR // 2:
            break
        x = fx(seg.astype(np.float32), sampling_rate=Q.SR, return_tensors="pt").input_values
        with torch.no_grad():
            h0 = mq(x, output_hidden_states=True).hidden_states[0]
            c0 = time.process_time(); h = than(H, h0); mh = trung_vi(h); p, md = duoi(H, h, mh); ca_tep.t += time.process_time() - c0
        T = p.shape[0]
        a = 0 if ci == 0 else int(round(ov / 2 / Q.SR / DT))
        b = T if ci == len(starts) - 1 or s0 + L >= n else (L - ov) // (Q.SR // 50) + int(round(ov / 2 / Q.SR / DT))
        ps.append(p[a:b]); hs.append(h0[0, a:b]); MH += [mh] * (min(b, T) - a); MD += [md] * (min(b, T) - a)
    return np.concatenate(ps), torch.cat(hs), MH, MD


def runs(mask):
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def cua_so(B, t, T):
    gate = (B[:T] >= t).any(1); win = np.zeros(T, bool)
    for d0, d1 in runs(gate):
        win[max(0, d0 - W):min(T, d1 + W)] = True
    return runs(win)


def hang_so(n: int = 40) -> None:
    """trung vi theo phan tu cua (mh, md) khuc tren n tep fold 0 natvi / naten NGOAI ds.pkl (deu theo thu tu id)."""
    import torch
    torch.set_num_threads(1)
    bo = {x[0] for x in pickle.load(open(DS, "rb"))}
    ds = [x for x in Q.ds_tep(0) if x[0] not in bo]; ds = ds[:: max(1, len(ds) // n)][:n]
    mq, H, fx, _ = nap(); MH, MD = [], []
    for i, wav in ds:
        with torch.no_grad():
            _, _, mh, md = ca_tep(mq, H, fx, Q.doc(wav))
        MH += [m[0, 0].numpy() for m in {id(x): x for x in mh}.values()]; MD += [m[0, 0].numpy() for m in {id(x): x for x in md}.values()]
    os.makedirs(CD, exist_ok=True)
    torch.save({"mh": torch.from_numpy(np.median(MH, 0))[None, None], "md": torch.from_numpy(np.median(MD, 0))[None, None], "ids": [i for i, _ in ds]},
               os.path.join(CD, "hang_so.pt"))
    print(f"hang_so: {len(ds)} tep ngoai tap do -> {CD}/hang_so.pt")


def chay(j: int, m: int) -> None:
    import torch
    torch.set_num_threads(1)
    mq, H, fx, FT = nap(); HS = torch.load(os.path.join(CD, "hang_so.pt"))
    ds = pickle.load(open(DS, "rb"))[j::m]; oof = pickle.load(open(OOF_I8, "rb")); out = {}
    for k, (i, wav, meta, B) in enumerate(ds):
        y = Q.doc(wav)
        with torch.no_grad():
            raw, h0, MH, MD = ca_tep(mq, H, fx, y); tf = ca_tep.t            # CPU dau FT-4v ca tep (khong gom than hs[0]: san pham co san trong ctx)
            full = FT.smooth_cols(raw); T = len(full)
            r = {"full": full.astype(np.float16), "tf": tf, "T": T, "lang": meta["lang"], "real": meta["real"],
                 "oof_lech": float(np.abs(full[:, :2] - np.asarray(oof[i], np.float32)[:T, :2]).max()) if i in oof else None}
            for t in TAUS:
                ws = cua_so(B, t, T); R = {c: [np.zeros_like(raw), 0.0, 0] for c in CACH}
                hw, th = {}, {}
                for a, b in ws:
                    c0 = time.process_time(); hw[(a, b)] = than(H, h0[a:b][None]); th[(a, b)] = time.process_time() - c0
                hop = trung_vi(torch.cat([v for v in hw.values()], 1)) if hw else None
                dhop = None
                if hw:                                       # md cua D = trung vi d tren hop moi cua so (d tinh trong tung cua so)
                    import torch.nn.functional as Fn
                    ds_ = []
                    for v in hw.values():
                        p = H.proj(v - hop).float(); ds_.append(Fn.pad((p[:, 1:] - p[:, :-1]).abs(), (0, 0, 1, 0)))
                    dhop = trung_vi(torch.cat(ds_, 1))
                for a, b in ws:
                    h, tth = hw[(a, b)], th[(a, b)]
                    for c, (mh, md) in {"A": (trung_vi(h), None), "B": (MH[(a + b) // 2], MD[(a + b) // 2]),
                                        "C": (HS["mh"], HS["md"]), "D": (hop, dhop)}.items():
                        c1 = time.process_time(); p, _ = duoi(H, h, mh, md); R[c][0][a:b] = p; R[c][1] += tth + time.process_time() - c1; R[c][2] += b - a
                    for c, e in (("E4", 200), ("E8", 400)):
                        a2, b2 = max(0, a - e), min(T, b + e)
                        c1 = time.process_time(); hh = than(H, h0[a2:b2][None]); p, _ = duoi(H, hh, trung_vi(hh))
                        R[c][0][a:b] = p[a - a2:a - a2 + b - a]; R[c][1] += time.process_time() - c1; R[c][2] += b2 - a2
                r[t] = {"ws": ws, **{c: (FT.smooth_cols(v[0]).astype(np.float16), v[1], v[2]) for c, v in R.items()}}
        out[i] = r
        if k % 20 == 0:
            print(f"  {k}/{len(ds)}", flush=True)
    os.makedirs(CD, exist_ok=True)
    p = os.path.join(CD, f"b0n_s{j}of{m}.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
    print("->", p)


def gop(m: int, md: str) -> None:
    from scipy.signal import find_peaks
    R = {}
    for j in range(m):
        R.update(pickle.load(open(os.path.join(CD, f"b0n_s{j}of{m}.pkl"), "rb")))
    ol = [r["oof_lech"] for r in R.values() if r["oof_lech"] is not None]
    L = [f"# N1205 H1 bước 0 (mở lại) — FT-4v fold 0 int8 theo cửa sổ ±2 s, chữa lệch chuẩn hoá ({len(R)} tệp của N1112_H1_B1, CPU 1 luồng)", "",
         f"Đường cả tệp của mã này khớp OOF FT-4v int8 đủ tệp (VA_i8du): max|Δ| cột 0–1 trung vị {np.median(ol):.4f}, max {max(ol):.4f} ({len(ol)} tệp; OOF lưu float16).", "",
         "Cách: A cắt thẳng (trung vị trong cửa sổ) · B oracle (trung vị của khúc 32 s chạy cả tệp — chẩn đoán) · C hằng số mô hình (40 tệp fold 0 ngoài tập đo) · "
         "D trung vị trên hợp mọi cửa sổ của tệp · E4 / E8 đệm ±4 / ±8 s ngữ cảnh. hs[0] cắt từ hs[0] cả tệp (như ctx sản phẩm), không chạy lại thân.", "",
         "| τ | cách | Δp tại đỉnh (p50 / p95 / max) | % đổi phía 0,5 | khung phải chạy / cả tệp: vi mọi / vi thật / en | Δp đỉnh tệp CẮT THẬT (p50 / p95) | % đổi phía, tệp cắt thật | CPU đầu FT-4v / cả tệp (vi) | cổng |",
         "|---|---|---|---|---|---|---|---|---|"]
    dat = {}
    for t in TAUS:
        for c in CACH:
            dp, flip, npk, dpc, flc = [], 0, 0, [], 0; fr = {k: [0, 0] for k in ("vi", "vi_that", "en")}; tc = [0.0, 0.0]
            for r in R.values():
                F = r["full"].astype(np.float32); P, tw, nf = r[t][c]; P = P.astype(np.float32)
                for k in (["vi", "vi_that"] if r["lang"] == "vi" and r["real"] else [r["lang"]]):
                    fr[k][0] += nf; fr[k][1] += r["T"]
                if r["lang"] == "vi":
                    tc[0] += tw; tc[1] += r["tf"]
                for col in (0, 1):
                    pks, pr = find_peaks(F[:, col].astype(float), height=0.1, distance=15)
                    for pk in pks[np.argsort(-pr["peak_heights"])][:8]:
                        npk += 1; dp.append(abs(float(P[pk, col]) - float(F[pk, col]))); flip += (F[pk, col] >= 0.5) != (P[pk, col] >= 0.5)
                        if sum(b - a for a, b in r[t]["ws"]) < 0.95 * r["T"]:        # tep CAT THAT (cua so khong phu ca tep)
                            dpc.append(dp[-1]); flc += (F[pk, col] >= 0.5) != (P[pk, col] >= 0.5)
            f = {k: v[0] / max(v[1], 1) for k, v in fr.items()}; p95 = np.percentile(dp, 95); fl = 100 * flip / max(npk, 1)
            p95c = np.percentile(dpc, 95) if dpc else float("nan"); flc_ = 100 * flc / max(len(dpc), 1)
            ok = c in THUC and p95 <= 0.02 and fl <= 0.5 and f["vi"] <= 0.70 and len(dpc) > 0 and p95c <= 0.02 and flc_ <= 0.5
            if t == 0.01 and ok:
                dat[c] = f["vi"]
            L.append(f"| {t:g} | {c} | {np.percentile(dp, 50):.4f} / {p95:.4f} / {max(dp):.4f} (n {npk}) | {fl:.2f} % | {f['vi']:.3f} / {f['vi_that']:.3f} / {f['en']:.3f} | "
                     f"{np.percentile(dpc, 50) if dpc else float('nan'):.4f} / {p95c:.4f} (n {len(dpc)}) | {flc_:.2f} % | {tc[0] / max(tc[1], 1e-9):.3f} | {'✅' if ok else ('—' if c not in THUC else '❌')} |")
    L += ["", "**Cổng đặt trước (CONTEXT #468):** ở τ 0,01 một cách thực dụng (C / D / E4 / E8) đạt cả Δp p95 ≤ 0,02, đổi phía ≤ 0,5 %, khung vi ≤ 0,70, VÀ riêng đỉnh trong tệp CẮT THẬT (cửa sổ phủ < 95 % tệp) cũng Δp p95 ≤ 0,02, đổi phía ≤ 0,5 % "
          "(đỉnh cả tệp ≥ 0,1, top 8 / tệp / cột, cả cột ghép và xoá của FT-4v). B chỉ để chẩn đoán (cần chạy cả tệp).", "",
          f"⇒ **{'ĐẠT: ' + min(dat, key=dat.get) + ' (khung vi ' + f'{min(dat.values()):.3f}' + ') → xếp đo đầy đủ' if dat else 'BẠI: không cách thực dụng nào đạt → giữ FT-4v cả tệp'}**"]
    s = "\n".join(L); print(s)
    open(os.path.join(KHO, md), "w", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("hang_so", "chay", "gop"))
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshard", type=int, default=1); ap.add_argument("--md", default="experts/P4/dem/N1205_H1_B0N.md")
    a = ap.parse_args()
    hang_so() if a.cmd == "hang_so" else chay(a.shard, a.nshard) if a.cmd == "chay" else gop(a.nshard, a.md)
