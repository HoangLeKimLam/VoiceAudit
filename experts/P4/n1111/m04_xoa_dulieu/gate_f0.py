# -*- coding: utf-8 -*-
"""m04_xoa_dulieu CONG 1 — pilot fold 0, FT rieng cot xoa: <tag> vs <ref> (ft4v), natvi / naten goc fold 0 (vi bo VSS).
«vuot» = max cot xoa trong +-0,75 s quanh moi >= nguong rieng cua model = phan vi q max cot xoa tep that fold 0 cung ngon ngu;
lay TRUNG BINH q in {98; 99; 99,6 %} (do dai, vi 1 phan vi tren ~120 tep that qua nhieu). Nguong rieng => phinh duoi tep that tu bi phat.
HIEU CHINH 11/11 11:55 (truoc khi co ket qua pilot): smoke cho thay doi seed CUNG cong thuc (ft4vs1 vs ft4v) da cho o manh vi -15,6 diem,
nguong +0,0034 -> cong ban dau (dung sai 0,0005 / -3 diem) truot ca voi nhieu thuan. Nay dung sai lay tu NHIEU SEED do ngay trong cong
(--null ft4vs1,ft4vs2 vs ref): DAT khi du ca 3:
  (1) o yeu vi (fade >= 20 ms | muc ky) Δ >= max(+8; 2 x max|Δ null|);
  (2) o manh (fade 0-5, khong ky, moi trong loi; vi + en) Δ >= -max(3; max|Δ null|);
  (3) tat ca moi xoa vi + en Δ >= -max(3; max|Δ null|).
Exit 0 = DAT, 3 = TRUOT.  python gate_f0.py --tag m04ab --ref ft4v [--null ft4vs1,ft4vs2] [--out N1111_M04_XOA_DULIEU.md]"""
import argparse, os, pickle, sys, time
_D = os.path.dirname(os.path.abspath(__file__))
KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_D))))
sys.path.insert(0, KHO); sys.path.insert(0, _D)
import numpy as np
import soundfile as sf
from experts.P4 import common as C
import m04lib as M

ap = argparse.ArgumentParser(); ap.add_argument("--tag"); ap.add_argument("--ref", default="ft4v"); ap.add_argument("--null", default="ft4vs1,ft4vs2")
ap.add_argument("--out"); ap.add_argument("--fold", type=int, default=0)
a = ap.parse_args()
QS = (0.98, 0.99, 0.996)
tags = [a.ref, a.tag] + [t for t in a.null.split(",") if t and t != a.tag]
O = {t: pickle.load(open(f"{KHO}/.tmp_v6/cache/boundary_oof_{t}_f{a.fold}.pkl", "rb")) for t in tags}
items = C.items_nat()
ok = lambda it: it["set"] in C.NAT and it["cfg"] == "goc" and it["fold"] == a.fold and not (it["meta"]["lang"] == "vi" and str(it["meta"].get("source")) == "vss")
real = {i: it["meta"]["lang"] for i, it in items.items() if ok(it) and it["real"] and all(i in o for o in O.values())}
th = {t: {lg: [float(np.quantile([float(np.asarray(o[i], np.float32)[:, 1].max()) for i in real if real[i] == lg], q)) for q in QS] for lg in ("vi", "en")} for t, o in O.items()}
rows = []
for i, it in items.items():
    if not (ok(it) and not it["real"] and it.get("wav") and all(i in o for o in O.values())):
        continue
    eds = M.xoa_edits(it["meta"])
    if not eds:
        continue
    x, _ = sf.read(it["wav"], dtype="float32"); x = x.mean(1) if x.ndim > 1 else x
    e = M.db10(x); thr = M.nguong_lang(e); lg = it["meta"]["lang"]
    for ed in eds:
        j = float(ed["joint"]); lang = M.lang_run(e, thr, j) is not None; fade = ed.get("fade_ms") or 0; ky = "_ky" in it["kind"]
        r = {"lg": lg, "yeu": fade >= 20 or ky, "manh": fade <= 5 and not ky and not lang, "lang": lang, "all": True}
        for t, o in O.items():
            p = np.asarray(o[i], np.float32)[:, 1]; tt = (np.arange(len(p)) + 0.5) * M.DT
            m = p[np.abs(tt - j) <= 0.75].max()
            r[t] = float(np.mean([m >= h for h in th[t][lg]]))
        rows.append(r)
O_ = (("yeu", "yếu (fade ≥ 20 | kỹ)"), ("manh", "mạnh (fade 0–5, lời)"), ("lang", "trong lặng"), ("all", "tất cả"))
sel = lambda c, lg: [r for r in rows if r[c] and (lg == "vi+en" or r["lg"] == lg)]
rate = lambda t, c, lg: 100 * float(np.mean([r[t] for r in sel(c, lg)])) if sel(c, lg) else float("nan")
D = {(t, c, lg): rate(t, c, lg) - rate(a.ref, c, lg) for t in tags[1:] for c, _ in O_ for lg in ("vi", "en", "vi+en")}
nulls = tags[2:]
tol = lambda c, lg: max([abs(D[(t, c, lg)]) for t in nulls] or [0.0])
need1 = max(8.0, 2 * tol("yeu", "vi")); need2 = -max(3.0, tol("manh", "vi+en")); need3 = -max(3.0, tol("all", "vi+en"))
L = [f"## Cổng 1 — pilot fold {a.fold}: {a.tag} (bước 0 lặp ×3 ô yếu + B ignore lặng) vs {a.ref}; nhiễu seed: {', '.join(nulls) or '—'} ({time.strftime('%d/%m %H:%M')}, job tự ghi)", "",
     f"FT riêng, cột xoá; «vượt» = TB trên q ∈ {{98; 99; 99,6 %}} của [max ±0,75 s ≥ phân vị q max tệp thật fold {a.fold}] (vi bỏ VSS), ngưỡng riêng từng model. "
     "Ngưỡng q 99,6 % vi / en: " + "; ".join(f"{t} {th[t]['vi'][2]:.4f} / {th[t]['en'][2]:.4f}" for t in tags) + ".", "",
     "| ô | lang | n | " + " | ".join(f"{t} vượt %" for t in tags) + f" | Δ {a.tag} | " + " | ".join(f"Δ {t} (nhiễu)" for t in nulls) + " |",
     "|---|---|---|" + "---|" * (len(tags) + 1 + len(nulls))]
for c, nm in O_:
    for lg in ("vi", "en", "vi+en"):
        L.append(f"| {nm} | {lg} | {len(sel(c, lg))} | " + " | ".join(f"{rate(t, c, lg):.1f}" for t in tags)
                 + f" | {D[(a.tag, c, lg)]:+.1f} | " + " | ".join(f"{D[(t, c, lg)]:+.1f}" for t in nulls) + " |")
c1 = D[(a.tag, "yeu", "vi")] >= need1; c2 = D[(a.tag, "manh", "vi+en")] >= need2; c3 = D[(a.tag, "all", "vi+en")] >= need3
dat = c1 and c2 and c3
L += ["", f"- (1) ô yếu vi Δ ≥ {need1:+.1f}: {'đạt' if c1 else 'TRƯỢT'} ({D[(a.tag, 'yeu', 'vi')]:+.1f})",
      f"- (2) ô mạnh vi+en Δ ≥ {need2:+.1f}: {'đạt' if c2 else 'TRƯỢT'} ({D[(a.tag, 'manh', 'vi+en')]:+.1f})",
      f"- (3) tất cả vi+en Δ ≥ {need3:+.1f}: {'đạt' if c3 else 'TRƯỢT'} ({D[(a.tag, 'all', 'vi+en')]:+.1f})",
      f"- **CỔNG 1: {'ĐẠT → xếp 4 fold + chấm' if dat else 'TRƯỢT → dừng'}**", ""]
txt = "\n".join(L)
print(txt)
if a.out:
    if not os.path.exists(a.out):
        open(a.out, "w", encoding="utf-8").write("# N1111 m04_xoa_dulieu — FT-4v + bước 0 (lặp ô yếu) + B (ignore lặng chứa mối), do job tự ghi\n\n"
                                                 "Đề xuất: `lanes/P4/nghien_cuu_1111/m04_xoa_dulieu.md`. Phần A «sinh dữ liệu ô yếu» CHỜ mã bộ sinh của P0 — chưa làm.\n\n")
    open(a.out, "a", encoding="utf-8").write(txt + "\n")
sys.exit(0 if dat else 3)
