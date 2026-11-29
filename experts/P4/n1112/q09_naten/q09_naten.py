# -*- coding: utf-8 -*-
"""q09 cho naten (P0 B4) + bo nghe mu (P0 B1). Dung lai nguoinoi.py n1111 (KHONG sua): ECAPA, cat <= 8 s giua tep, nguong FAR, fold = crc32(person) % 5.
  emb       --shard i --n k --out <npz>      : CV en (client_id that: p4_hoc_am_ngoai + p4_that_ngoai_cven) + naten (tep goc that, <= 6 host / nguoi; voxp:None lay het)
  phan_tich --emb <npz...> --out <md>        : nguong tren CV en; cap id naten KHAC nhau ma trung vi cos >= tau01 -> <md> + <md>_cap.json
  bo_nghe   --bo natvi|naten --emb <npz...> --cap p,q ... --out <dir> --khoa <md> : bo nghe mu = cap nghi + 4 cap doi chung (cung nguon, cung gioi neu biet, cos thap)
Tep goc that cua mot nguoi = dong kind nguyen_ban cfg goc, roi host goc data/natural_v6/hosts[_en]/<nguon>/<host_file>.wav cua moi host ma dong
sach (khong lockbox / chinh_sach / tam_loai) cua nguoi do dung; host khong co ban goc thi lay wav cua dong (ghi ro kind)."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import zlib
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "n1111", "q09_dulieu_vi"))
import nguoinoi as NN  # noqa: E402

ROOT, V6, R4 = NN.ROOT, NN.V6, NN.R4
FLAG = ("lockbox", "chinh_sach", "tam_loai")
CV_EN = ("p4_hoc_am_ngoai", "p4_that_ngoai_cven")
BO_QUA = ("vss", "voxp:None")   # khong dung lam doi chung / khong tinh trung vi theo id (vss: luat; voxp:None: khong co speaker id)


def man(bo: str) -> list:
    return [r for r in json.load(open(os.path.join(V6, bo, "manifest.json"), encoding="utf-8")) if not any(r.get("meta", {}).get(k) for k in FLAG)]


def gioi(rs: list) -> str | None:
    g = Counter(r["meta"].get("host_info", {}).get("gender") for r in rs).most_common()
    g = [x for x, _ in g if x]
    if g:
        return g[0]
    p = rs[0]["meta"]["person"]
    return {"M": "male", "F": "female"}.get(p.split(":", 1)[1][:1]) if p.startswith("ami:") else None


def goc(bo: str) -> tuple[dict, dict]:
    """person -> [tep {wav, tu, that}] (moi host mot tep), person -> gioi."""
    hd = "hosts" if bo == "natvi" else "hosts_en"
    by = defaultdict(list)
    for r in man(bo):
        by[r["meta"]["person"]].append(r)
    out, gi = {}, {}
    for p, rs in by.items():
        gi[p] = gioi(rs); seen = {}
        for r in sorted(rs, key=lambda r: (not (r["kind"] == "nguyen_ban" and r["cfg"] == "goc"), r["cfg"] != "goc", r["id"])):
            m = r["meta"]; h = m["host_file"]
            if h in seen:
                continue
            raw = os.path.join(ROOT, "data", "natural_v6", hd, m["source"], h + ".wav")
            if r["kind"] == "nguyen_ban" and r["cfg"] == "goc":
                seen[h] = {"wav": os.path.normpath(os.path.join(R4, r["wav"])), "tu": f"{bo} {r['id']} (nguyen_ban, goc)", "that": True}
            elif os.path.exists(raw):
                seen[h] = {"wav": raw, "tu": f"host gốc data/natural_v6/{hd}/{m['source']}/{h}.wav (host của dòng {bo} {r['id']}, {r['kind']})", "that": True}
            else:
                seen[h] = {"wav": os.path.normpath(os.path.join(R4, r["wav"])), "tu": f"{bo} {r['id']} ({r['kind']}, {r['cfg']}) — KHÔNG phải bản gốc thật", "that": False}
        out[p] = sorted(seen.values(), key=lambda f: (not f["tu"].startswith(bo), zlib.crc32(f["wav"].encode()), f["wav"]))
    return out, gi


def chon_en() -> list:
    rs = []
    for bo in CV_EN:
        rs += [{"id": r["id"], "bo": bo, "kind": r["kind"], "person": r["meta"]["person"], "source": r["meta"]["source"], "gioi": None,
                "wav": os.path.normpath(os.path.join(R4, r["wav"]))} for r in man(bo) if r["meta"].get("lang") == "en"]
    G, gi = goc("naten")
    for p in sorted(G):
        fs = G[p] if p == "voxp:None" else G[p][:6]
        rs += [{"id": f["tu"], "bo": "naten", "kind": "goc" if f["that"] else "khong_goc", "person": p, "source": p.split(":")[0], "gioi": gi[p], "wav": f["wav"]} for f in fs]
    return rs


def emb(a) -> None:
    import time
    rs = chon_en()[a.shard::a.n]; f = NN.mo_hinh(); E, keep, t0 = [], [], time.time()
    print(f"{len(rs)} tep", flush=True)
    for j, r in enumerate(rs):
        w = NN.doc(r["wav"])
        if w is not None:
            E.append(f(w)); keep.append(r)
        if j % 200 == 0:
            print(f"  {j}/{len(rs)} {time.time() - t0:.0f} s", flush=True)
    tmp = a.out[:-4] + ".tam.npz"
    np.savez(tmp, E=np.array(E, dtype=np.float32), meta=np.array([json.dumps(r, ensure_ascii=False) for r in keep]))
    os.replace(tmp, a.out); print(f"-> {a.out} ({len(keep)} tep, {time.time() - t0:.0f} s)")


def trung_vi(E, P, ids):
    """(p, q) -> (trung vi cos moi cap tep, cos tam)."""
    C = {p: E[P == p].mean(0) / np.linalg.norm(E[P == p].mean(0)) for p in ids}
    S = E @ E.T; out = {}
    for i, p in enumerate(ids):
        for q in ids[i + 1:]:
            out[(p, q)] = (float(np.median(S[np.ix_(P == p, P == q)])), float(C[p] @ C[q]))
    return out


def phan_tich(a) -> None:
    E, M = NN.lay(a.emb)
    cv = np.array([m["bo"] in CV_EN for m in M]); nt = np.array([m["bo"] == "naten" and m["person"] != "voxp:None" for m in M])
    hc, hn = NN.nguong(E, M, cv), NN.nguong(E, M, nt); T1, T01 = hc["t1"], hc["t01"]
    En = E[nt]; Mn = [m for m, k in zip(M, nt) if k]; P = np.array([m["person"] for m in Mn]); ids = sorted(set(P))
    gi = {m["person"]: m["gioi"] for m in Mn}; n = Counter(P)
    L = ["# naten — kiểm cặp mã người nói KHÁC nhau mà cùng giọng (P0 B4)", "",
         "Phương pháp q09 (`experts/P4/n1111/q09_dulieu_vi/nguoinoi.py`, không sửa; lệnh mới `experts/P4/n1112/q09_naten/q09_naten.py`): "
         "ECAPA speechbrain/spkrec-ecapa-voxceleb (Apache-2.0), CPU 1 luồng, cắt ≤ 8 s giữa tệp, bỏ tệp < 1,5 s; cặp mã nghi = trung vị cos mọi cặp tệp ≥ τ01; fold = crc32(person) % 5.",
         f"Tệp naten: tệp gốc thật (bản `nguyen_ban` / `goc` hoặc host gốc trong `data/natural_v6/hosts_en/` của mọi host mà dòng naten sạch dùng), ≤ 6 host / mã: "
         f"{len(Mn)} tệp / {len(ids)} mã (không tính `voxp:None`). Khác q09 vi: q09 vi lấy cả tệp đã sửa khi mã thiếu bản gốc; ở đây chỉ tệp gốc.", "",
         "## 1. Hiệu chuẩn (cặp khác id = khác người)", "",
         "| tập | tệp | cặp cùng id | ngưỡng FAR 1 % | FAR 0,1 % | TPR cùng id @1 % | @0,1 % |", "|---|---|---|---|---|---|---|",
         f"| Common Voice en (client_id thật; `p4_hoc_am_ngoai` en + `p4_that_ngoai_cven`) | {hc['n']} | {hc['n_cung']} | {hc['t1']:.3f} | {hc['t01']:.3f} | {hc['tpr1']:.2f} | {hc['tpr01']:.2f} |",
         f"| naten (id; cặp khác id có thể chứa chính chỗ rò) | {hn['n']} | {hn['n_cung']} | {hn['t1']:.3f} | {hn['t01']:.3f} | {hn['tpr1']:.2f} | {hn['tpr01']:.2f} |",
         "", f"Dùng ngưỡng CV en: τ1 = {T1:.3f} (FAR 1 %), τ01 = {T01:.3f} (FAR 0,1 %). CV en chỉ có {hc['n_cung']} cặp cùng id nên TPR thô; ngưỡng FAR tính trên {len(hc['khac'])} cặp khác id.", ""]
    tv = trung_vi(En, P, ids)
    cap = sorted(((m, p, q, c) for (p, q), (m, c) in tv.items() if m >= T01), reverse=True)
    kf = [x for x in cap if NN.fold(x[1]) != NN.fold(x[2])]
    L += ["## 2. Cặp mã khác nhau mà cùng giọng (trung vị cos ≥ τ01)", "",
          f"{len(cap)} cặp; {len(kf)} cặp khác fold (⚠). Số cặp mã đã so: {len(tv)}.", "",
          "| trung vị cos | id 1 | id 2 | nguồn | giới | cos tâm | số tệp | fold 1 / 2 |", "|---|---|---|---|---|---|---|---|"]
    for m, p, q, c in cap:
        L.append(f"| {m:.3f} | {p} | {q} | {p.split(':')[0]} / {q.split(':')[0]} | {gi[p] or '?'} / {gi[q] or '?'} | {c:.3f} | {n[p]} / {n[q]} | {NN.fold(p)} / {NN.fold(q)}{' ⚠' if NN.fold(p) != NN.fold(q) else ''} |")
    TN = float(np.quantile(hc["khac"], 1 - 1 / len(tv)))
    c = Counter()
    for (p, q), (m, _) in tv.items():
        k = ("voxp–voxp" if p.startswith("voxp") and q.startswith("voxp") else "khác", "?" if not (gi[p] and gi[q]) else ("cùng giới" if gi[p] == gi[q] else "KHÁC giới"))
        c[k + ("n",)] += 1; c[k + ("hit",)] += m >= T01
    L += ["", "### Kiểm so sánh bội", "",
          f"- Bonferroni: τN = phân vị cos cặp khác id CV en ở 1 − 1 / {len(tv)} = {TN:.3f} ⇒ **{sum(m >= TN for m, _ in tv.values())} cặp** vượt.",
          "- Tỉ lệ cặp ≥ τ01 theo nhóm (cặp KHÁC giới chắc chắn khác người ⇒ là mức trùng giả):", "",
          "| nhóm | giới | cặp mã | ≥ τ01 | tỉ lệ |", "|---|---|---|---|---|"] + \
         [f"| {s_} | {g_} | {c[(s_, g_, 'n')]} | {c[(s_, g_, 'hit')]} | {c[(s_, g_, 'hit')] / c[(s_, g_, 'n')]:.3%} |" for s_, g_ in sorted({k[:2] for k in c})]
    top = sorted(((m, p, q, c) for (p, q), (m, c) in tv.items() if m < T01), reverse=True)[:5]
    L += ["", "Năm cặp cao nhất dưới τ01 (để thấy khoảng cách tới ngưỡng): " + "; ".join(f"{p}–{q} {m:.3f}" for m, p, q, c in top) + ".", ""]
    # voxp:None: khong co speaker id -> tung tep so voi tam ma KHAC (nhu buoc C q09)
    k = [i for i, m in enumerate(M) if m["person"] == "voxp:None"]
    Cm = np.array([En[P == p].mean(0) / np.linalg.norm(En[P == p].mean(0)) for p in ids]); Sc = En @ Cm.T
    nul = np.concatenate([Sc[i, [j for j, q in enumerate(ids) if q != P[i]]] for i in range(len(P))])
    TC = float(np.quantile(nul, 1 - 0.01 / len(ids)))
    if k:
        s = E[k] @ Cm.T; hit = s.max(1) >= TC; who = Counter(ids[j] for j in s.argmax(1)[hit])
        L += ["## 3. `voxp:None` (29 host không có speaker id, cùng fold " + str(NN.fold("voxp:None")) + ")", "",
              f"Từng tệp so với tâm mọi mã naten; τC = {TC:.3f} = phân vị cos tệp ↔ tâm mã KHÁC ở 1 − 0,01 / {len(ids)}.", "",
              f"{int(hit.sum())} / {len(k)} tệp ≥ τC" + (": " + ", ".join(f"{p} (fold {NN.fold(p)}, {c} tệp)" for p, c in who.most_common()) if hit.any() else "."), ""]
    txt = "\n".join(L) + "\n"
    open(a.out, "w", encoding="utf-8").write(txt); print(txt)
    json.dump([[p, q, m] for m, p, q, c in cap], open(a.out[:-3] + "_cap.json", "w"))


def doan(fs: list, kmax=5, kmin=3, lo=5.0, hi=8.0) -> list:
    """<= kmax tep >= lo s, moi tep mot doan <= hi s giua tep; thieu kmin doan thi chia tep dai thanh nhieu phan (moi phan >= lo s), moi phan mot doan giua."""
    import soundfile as sf
    for f in fs:
        f.setdefault("dur", sf.info(f["wav"]).duration)
    fs = [f for f in fs if f["dur"] >= lo][:kmax] or sorted(fs, key=lambda f: -f["dur"])[:1]
    k = [1] * len(fs)
    while sum(k) < kmin and fs:
        j = max(range(len(fs)), key=lambda j: fs[j]["dur"] / (k[j] + 1))
        if fs[j]["dur"] / (k[j] + 1) < lo:
            break
        k[j] += 1
    out = []
    for f, n in zip(fs, k):
        w = f["dur"] / n
        for i in range(n):
            ln = min(w, hi); a = i * w + (w - ln) / 2; out.append((f, round(a, 2), round(a + ln, 2)))
    return out


def ghi(f: dict, a: float, b: float, out: str) -> None:
    import soundfile as sf
    w, sr = sf.read(f["wav"], dtype="float32", always_2d=True, start=int(a * sf.info(f["wav"]).samplerate), stop=int(b * sf.info(f["wav"]).samplerate))
    w = w.mean(1)
    if sr != NN.SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=NN.SR)
    sf.write(out, w, NN.SR, subtype="PCM_16")


def bo_nghe(a) -> None:
    E, M = NN.lay(a.emb)
    k = np.array([m["bo"] == a.bo for m in M]); E = E[k]; M = [m for m, x in zip(M, k) if x]
    P = np.array([m["person"] for m in M]); ids = sorted(set(P)); src = {p: p.split(":")[0] for p in ids}
    G, gi = goc(a.bo)
    nghi = [tuple(c.split(",")) for c in a.cap]; trong = {p for c in nghi for p in c}
    bo_ra = [c for c in nghi if not all(any(f["that"] for f in G.get(x, [])) for x in c)]   # khong co ban goc that -> khong nghe duoc
    nghi = [c for c in nghi if c not in bo_ra]
    tv = trung_vi(E, P, ids)
    # tau thap = trung vi cos nua-nua (tep chan / le) CUNG ma thap nhat trong bo: cap doi chung thap hon moi ma that khi so voi chinh no
    tlo = min(float(np.median(E[i[::2]] @ E[i[1::2]].T)) for p in ids if p not in BO_QUA and src[p] not in BO_QUA for i in [np.where(P == p)[0]] if len(i) >= 2)
    # doi chung: cung nguon, khong dinh ma nghi, gioi bang nhau neu ca hai biet, trung vi <= tau thap; lay cap cos CAO NHAT duoi tau thap (kho nhat), <= 2 / nguon
    dc, dung, theo = [], set(), Counter()
    for (p, q), (m, c) in sorted(tv.items(), key=lambda x: -x[1][0]):
        if len(dc) == a.ndc:
            break
        if m > tlo or src[p] != src[q] or src[p] in BO_QUA or p in BO_QUA or {p, q} & (trong | dung) or theo[src[p]] >= 2 \
                or (gi.get(p) and gi.get(q) and gi[p] != gi[q]):
            continue
        if all(len({f["wav"] for f, _, _ in doan([f for f in G.get(x, []) if f["that"]])}) >= 3 for x in (p, q)):   # >= 3 tep goc khac nhau
            dc.append((p, q)); dung |= {p, q}; theo[src[p]] += 1
    rd = random.Random(a.seed)
    cs = [(c, "nghi") for c in nghi] + [(c, "đối chứng") for c in dc]; rd.shuffle(cs)
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    kemb = Counter(); [kemb.update([(m["person"], m["kind"])]) for m in M]
    L = [f"# KHOÁ bộ nghe `{os.path.basename(a.out)}` — GỬI RIÊNG, mở sau khi nghe", "",
         f"Bộ: {a.bo}. Cặp nghi trong bộ nghe: {len(nghi)} (bỏ {len(bo_ra)}, xem Ghi chú); đối chứng: {len(dc)}. Xáo trộn seed {a.seed}; trong mỗi cặp x / y cũng tráo ngẫu nhiên.",
         f"Đối chứng = 2 mã KHÁC nhau, cùng nguồn, không dính mã nghi, cùng giới nếu manifest có giới, trung vị cos ≤ τ thấp = {tlo:.3f} "
         f"(= trung vị cos nửa–nửa CÙNG mã thấp nhất trong bộ: chia tệp mỗi mã thành chẵn / lẻ rồi so ⇒ không mã nào tự so với chính nó thấp hơn); "
         "lấy cặp cos cao nhất dưới τ thấp (khó nhất, dễ cùng giới), ≤ 2 cặp / nguồn, mỗi mã ≥ 3 tệp gốc thật khác nhau.",
         "Đoạn nghe: tệp gốc thật (dòng `nguyen_ban`/`goc`, rồi host gốc của các host mà dòng sạch của mã dùng), mỗi tệp một đoạn 5–8 s cắt cố định giữa tệp; "
         "mã thiếu 3 đoạn thì chia tệp dài thành nhiều phần (mỗi phần ≥ 5 s), mỗi phần một đoạn giữa. Không phân tích nội dung âm thanh để chọn đoạn.",
         "Cos: trung vị cos ECAPA mọi cặp tệp và cos tâm, từ embedding: " + ", ".join(f"`{os.path.relpath(x, ROOT)}`" for x in a.emb) + ". fold = crc32(person) % 5.", "",
         "| cặp | loại | id x | id y | nguồn x / y | giới x / y | fold x / y | trung vị cos | cos tâm | số đoạn x / y |", "|---|---|---|---|---|---|---|---|---|---|"]
    chi, ghi_chu = [], []
    for i, ((p, q), loai) in enumerate(cs):
        if rd.random() < 0.5:
            p, q = q, p
        d = os.path.join(a.out, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i]); os.makedirs(d)
        m, c = tv[(p, q)] if (p, q) in tv else tv[(q, p)]
        so = []
        chi += [f"### Cặp {os.path.basename(d)} ({loai}): x = {p}, y = {q}", ""]
        for v, x in (("x", p), ("y", q)):
            fs = [f for f in G.get(x, []) if f["that"]] or G.get(x, [])
            ds = doan([dict(f) for f in fs])
            so.append(len(ds))
            for j, (f, s0, s1) in enumerate(ds, 1):
                ghi(f, s0, s1, os.path.join(d, f"{v}_{j}.wav"))
                chi.append(f"- `{v}_{j}.wav` ← {f['tu']} [{s0:.2f}–{s1:.2f} s / {f['dur']:.1f} s]")
            if not any(f["that"] for f in fs):
                ghi_chu.append(f"- {x}: KHÔNG có tệp gốc thật nào trong {a.bo} lẫn `data/natural_v6/hosts*` ⇒ cặp {os.path.basename(d)} dùng tệp loại "
                               + ", ".join(sorted({f['tu'].split('(')[1].split(',')[0] for f in fs})) + ".")
            elif len(ds) < 3:
                ghi_chu.append(f"- {x}: chỉ có {len({f['wav'] for f, _, _ in ds})} tệp gốc ≥ 5 s ⇒ {len(ds)} đoạn (cặp {os.path.basename(d)}).")
        chi.append("")
        L.append(f"| {os.path.basename(d)} | {loai} | {p} | {q} | {src[p]} / {src[q]} | {gi.get(p) or '?'} / {gi.get(q) or '?'} | {NN.fold(p)} / {NN.fold(q)}{' ⚠' if NN.fold(p) != NN.fold(q) else ''} | {m:.3f} | {c:.3f} | {so[0]} / {so[1]} |")
    q9 = [f"- {p}: " + ", ".join(f"{k} {n}" for (pp, k), n in sorted(kemb.items()) if pp == p) for p in sorted(trong)]
    ghi_chu = [f"- Cặp nghi {p} – {q} (trung vị cos {tv.get((p, q), tv.get((q, p)))[0]:.3f}) KHÔNG có trong bộ nghe: không nghe được vì không có bản gốc "
               f"(chỉ có tệp loại {', '.join(sorted({r['kind'] for r in man(a.bo) if r['meta']['person'] in (p, q)}))}; không có host gốc, không có dòng ghép/xoá để lấy đoạn lời gốc)."
               for p, q in bo_ra] + ghi_chu
    L += ["", "## Ghi chú", ""] + sorted(set(ghi_chu), key=ghi_chu.index) + \
         ["", "Tệp mà embedding (nguồn số cos ở bảng trên) đã dùng cho mỗi mã nghi — `kind` và số tệp (mã thiếu bản gốc thì cos dựa vào tệp đã sửa):", ""] + q9 + \
         ["", "## Tệp ↔ nguồn", ""] + chi
    open(a.khoa, "w", encoding="utf-8").write("\n".join(L) + "\n")
    hang = "\n".join(f"| {chr(65 + i)} | | |" for i in range(len(cs)))
    open(os.path.join(a.out, "README.md"), "w", encoding="utf-8").write(
        f"# Bộ nghe: {len(cs)} cặp giọng\n\nMỗi thư mục là một cặp: các tệp `x_*.wav` là giọng thứ nhất, các tệp `y_*.wav` là giọng thứ hai "
        "(mỗi tệp 5–8 s, wav 16 kHz mono). Số tệp mỗi cặp có thể khác nhau.\n\n"
        "Với mỗi cặp: nghe hết các tệp x rồi các tệp y, rồi ghi một trong ba: **cùng người / khác người / không chắc**. "
        "Nghe xong hết các cặp rồi mới mở bảng khoá (gửi riêng).\n\n| cặp | cùng người / khác người / không chắc | ghi chú |\n|---|---|---|\n" + hang + "\n")
    shutil.make_archive(a.out, "zip", os.path.dirname(a.out), os.path.basename(a.out))
    print("\n".join(L[:len(cs) + 9]))


def main() -> None:
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="c", required=True)
    e = sp.add_parser("emb"); e.add_argument("--out", required=True); e.add_argument("--shard", type=int, default=0); e.add_argument("--n", type=int, default=1)
    p = sp.add_parser("phan_tich"); p.add_argument("--emb", nargs="+", required=True); p.add_argument("--out", required=True)
    b = sp.add_parser("bo_nghe"); b.add_argument("--bo", required=True); b.add_argument("--emb", nargs="+", required=True); b.add_argument("--cap", nargs="+", required=True)
    b.add_argument("--out", required=True); b.add_argument("--khoa", required=True); b.add_argument("--ndc", type=int, default=4); b.add_argument("--seed", type=int, default=1211)
    a = ap.parse_args()
    {"emb": emb, "phan_tich": phan_tich, "bo_nghe": bo_nghe}[a.c](a)


if __name__ == "__main__":
    main()
