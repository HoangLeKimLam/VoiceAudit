# -*- coding: utf-8 -*-
"""06/12 B1E: dung bao cao experts/P4/dem/N1206_B1E.md tu cache/n1206_b1e/{song.pkl, luoi.pkl, kb.json, gia_<tag>.json}. Chi doc cache."""
from __future__ import annotations

import collections
import json
import os
import pickle

import numpy as np

import b1e

CD, KHO = b1e.CD, b1e.KHO
BOUND = (("du", "W6B2M3_DU"), ("mulcqg", "MULCQG_DU"), ("mulcqk", "A3K vi (mulcqk)"), ("mulcqke", "A3K en (mulcqke)"))
SRC = {"vi": ("celeb", "vsasv", "vox"), "en": ("voxp", "edacc", "ami")}
KENH = {0: "ghép", 1: "xoá"}


def main() -> None:
    So, Lu, KB = (pickle.load(open(os.path.join(CD, "song.pkl"), "rb")), pickle.load(open(os.path.join(CD, "luoi.pkl"), "rb")),
                  json.load(open(os.path.join(CD, "kb.json"))))
    T, Z = So["that"], Lu["Z"]; K1, K2 = set(KB["K1"]), set(KB["K2"]); hl = KB["hieu_luc"]; ns = KB["nsrc"]
    L = ["# N1206 B1E — tệp THẬT mang vết cắt vật lý từ nguồn: hồ sơ bằng chứng + định giá GIẢ ĐỊNH", "",
         "Tự sinh (`experts/P4/n1206/b1e/bao_b1e.py`). Tiêu chí đặt trước: `lanes/P4/moi_0612/BAO_B1E.md`. Mã: `experts/P4/n1206/b1e/b1e.py`. "
         "Cache: `experts/P4/cache/n1206_b1e/`. Job: `9f_b1e_*`. Không dùng điểm cột ghép / xoá để chọn tệp.", "",
         "## 1. K2 — gián đoạn dạng sóng: tần suất trên tệp thật (cổng đặc hiệu ≤ 5 % mỗi nguồn)", "",
         "| nguồn | tệp thật | " + " | ".join(f"{k} {b1e.TEN_K[k]}" for k in b1e.KINDS) + " |", "|---|---|" + "---|" * 4]
    for lg in ("vi", "en"):
        for s in SRC[lg]:
            L.append(f"| {s} | {ns[s]} | " + " | ".join(f"{KB['ban'][f'{s}|{k}']} ({KB['ban'][f'{s}|{k}'] / ns[s]:.1%}){'' if hl[f'{s}|{k}'] else ' ✗'}" for k in b1e.KINDS) + " |")
    L += ["", "✗ = vượt 5 % ⇒ KHÔNG đặc hiệu ở nguồn đó, không tính vào K2 (theo luật đặt trước).", "",
          "**Độ nhạy (chỉ báo, không dùng chọn ngưỡng)**, tỉ lệ mối có sự kiện trong ±20 ms. Tự tạo = 1 vết cắt nối thẳng / tệp thật; mối xoá P0 = mối xoá thật của tệp sửa (gồm cả mối có fade / che giấu)."]
    for nm, rows in (("tự tạo", [(r["lg"], r["src"], r["vt"], r["hit"]) for r in So["tutao"].values()]),
                     ("mối xoá P0", [(r["lg"], r["src"], vt, hit) for r in So["xoa"].values() for _, vt, hit in r["moc"]])):
        g = collections.defaultdict(lambda: np.zeros(6))
        for lg, s, vt, hit in rows:
            v = np.array([1] + [k in hit for k in b1e.KINDS] + [any(hl[f"{s}|{k}"] for k in hit)], float)
            g[(lg, vt)] += v; g[(lg, "mọi")] += v
        L += ["", f"| {nm}: lg | vị trí mối | mối | " + " | ".join(b1e.KINDS) + " | K2 (còn hiệu lực) |", "|---|---|---|" + "---|" * 5]
        for (lg, vt), v in sorted(g.items()):
            L.append(f"| {lg} | {vt} | {v[0]:.0f} | " + " | ".join(f"{v[1 + q] / v[0]:.2f}" for q in range(4)) + f" | {v[5] / v[0]:.2f} |")
    L += ["", "## 2. K1 — bước nhảy pha lưới codec", "", f"Cache vi: `{os.path.basename(os.path.dirname(Lu['vi_cache'])) if '/' in Lu['vi_cache'] else Lu['vi_cache']}`; en: `n1206_luoimuke`. "
          "p99 = phân vị 0,99 («higher») của z max mỗi tệp thật của nguồn (gộp cả tệp đang xét). K1 chỉ áp cho cặp (nguồn, giả thuyết) có p99 < 5.", "",
          "| nguồn | giả thuyết | tệp | p99 | max | K1 áp được |", "|---|---|---|---|---|---|"]
    for (s, h), p in sorted(Lu["p99"].items()):
        L.append(f"| {s} | {h} | {Lu['n'][(s, h)]} | {p:.2f} | {Lu['pmax'][(s, h)]:.2f} | {'có' if p < 5 else 'không'} |")
    # bang bang chung
    co = sorted(K1 | K2, key=lambda i: (T[i]["lg"], T[i]["src"], i))
    L += ["", "## 3. Tệp thật có bằng chứng vật lý (K1 ∪ K2)", "",
          f"K1: {len(K1)} tệp; K2: {len(K2)} tệp; hợp: {len(co)} tệp. Thời điểm tính từ đầu tệp (s). «z lưới» = z max dưới giả thuyết tốt nhất của nguồn (kèm p99 của cặp đó).", "",
          "| tệp | lg | nguồn | dài (s) | K1 | z lưới max (giả thuyết, t, p99) | sự kiện dạng sóng còn hiệu lực (loại @ t: độ mạnh, vị trí) |", "|---|---|---|---|---|---|---|"]
    for i in co:
        r = T[i]; z = Z.get(i); zb = max(z["h"], key=lambda q: q[1]) if z else None
        zs = f"{zb[1]:.1f} ({zb[0]}, {zb[2]:.2f} s, p99 {Lu['p99'][(r['src'], zb[0])]:.2f})" if zb else "—"
        ev = [e for e in r["ev"] if hl[f"{r['src']}|{e[0]}"]]
        es = "; ".join(f"{k} @ {t:.3f}: {v:g}{' ms' if k == 'K2d' else ' dB' if k in ('K2a', 'K2b') else ''}, {vt}" for k, t, v, vt in ev[:6]) + (f" (+{len(ev) - 6})" if len(ev) > 6 else "")
        L.append(f"| `{i}` | {r['lg']} | {r['src']} | {r['dur']:.1f} | {'✔' if i in K1 else ''} | {zs} | {es or '—'} |")
    L += ["", "**Tỉ lệ tệp thật có bằng chứng theo nguồn** (ngân sách thước = 0,5 % = tệp hạng 3):", "", "| nguồn | tệp thật | K1 | K2 | K1 ∪ K2 | tỉ lệ |", "|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for s in SRC[lg] + ("TẤT CẢ " + lg,):
            ids = [i for i, r in T.items() if r["lg"] == lg and (r["src"] == s or s.startswith("TẤT"))]
            a, b, c = (sum(i in X for i in ids) for X in (K1, K2, K1 | K2))
            L.append(f"| {s} | {len(ids)} | {a} | {b} | {c} | {c / max(len(ids), 1):.2%} |")
    # doi chieu + gia dinh
    for tag, ten in BOUND:
        p = os.path.join(CD, f"gia_{tag}.json")
        if not os.path.exists(p):
            L += ["", f"## {ten}: CHƯA CÓ (bound / A1R chưa xong lúc dựng báo cáo)"]; continue
        G = json.load(open(p))
        for px in (os.path.join(CD, f"gia_{tag}_{x}.json") for x in ("x", "x0126")):
            if os.path.exists(px):
                X = json.load(open(px))
                for s_ in b1e.S3:
                    G[s_].update({k: v for k, v in X[s_].items() if k.startswith(("K12X|", "X0126|"))})
        L += ["", f"## 4. {ten} — nhóm đặt ngưỡng (top 5 tệp thật các fold khác, mỗi lg / kênh / fold, gộp 3 nền)", "",
              "Kiểm mã (GOC vs `cuoi_A1R` có sẵn): " + ", ".join(f"{s} {G[s].get('lech_ref', float('nan')):.1e}" for s in b1e.S3), ""]
        for lg in ("vi", "en"):
            for c in (0, 1):
                cnt, r3, mx = collections.Counter(), collections.Counter(), {}
                for s in b1e.S3:
                    for k in range(5):
                        top = G[s]["nhom"][f"{lg}|{c}|{k}"]["top"]
                        for rk, (i, v) in enumerate(top):
                            cnt[i] += 1; r3[i] += rk < 3; mx[i] = max(mx.get(i, -1e9), v)
                kh = [i for i in cnt if i not in K1 and i not in K2]
                L += [f"**{lg} — kênh {KENH[c]}**: {len(cnt)} tệp khác nhau trong nhóm (15 ô nền × fold); có K1: {sum(i in K1 for i in cnt)}, có K2: {sum(i in K2 for i in cnt)}, "
                      f"**không bằng chứng vật lý: {len(kh)}** ({sum(r3[i] for i in kh)} / {sum(r3.values())} lượt ở hạng ≤ 3).", "",
                      "| tệp | nguồn | lượt top 5 / 15 | lượt hạng ≤ 3 | điểm max | K1 | K2 |", "|---|---|---|---|---|---|---|"]
                for i, n in sorted(cnt.items(), key=lambda q: (-q[1], -mx[q[0]])):
                    L.append(f"| `{i}` | {T[i]['src'] if i in T else '?'} | {n} | {r3[i]} | {mx[i]:.4f} | {'✔' if i in K1 else ''} | {'✔' if i in K2 else ''} |")
                L.append("")
        L += [f"### {ten} — định giá GIẢ ĐỊNH (KHÔNG phải kết quả, chờ P0 phán): thước cuối A2X + A1R, TB 3 nền", "",
              "K12X, X0126 = độ nhạy KHÔNG đặt trước, không được chọn (K12X: bỏ cổng đặc hiệu K2; X0126: chỉ loại `v6nat_nguyen_ban_0126`).", "", "| lg | kịch bản | tệp thật | 7a | 7b | 10g | 10x | 11g | Req 10 phần P4 | Req 4 | vg / v03 (tổng 3 nền) | tệp loại theo fold (0..4) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for lg in ("vi", "en"):
            for nm in [x for x in ("GOC", "K1", "K12", "K12X", "X0126") if f"{x}|{lg}" in G[b1e.S3[0]]]:
                m = [G[s][f"{nm}|{lg}"] for s in b1e.S3]; f = lambda k: np.mean([x[k] for x in m])  # noqa: E731
                lf = m[0]["loai_fold"]; lfs = "/".join(str(lf.get(str(k), lf.get(k, 0))) for k in range(5))
                L.append(f"| {lg} | {nm} | {m[0]['nt']:.0f} | {f('7a'):.4f} | {f('7b'):.4f} | {f('10g'):.4f} | {f('10x'):.4f} | {f('11g'):.4f} | {f('p0_10P4'):.4f} | "
                         f"{100 * f('4'):.2f} % | {sum(x['vg'] for x in m):.0f} / {sum(x['v03'] for x in m):.0f} | {lfs} |")
        L.append("")
    L += chan_doan(T, Z, K1, K2)
    tt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tom_tat.md")
    if os.path.exists(tt):
        L = L[:3] + [open(tt, encoding="utf-8").read().strip(), ""] + L[3:]
    s = "\n".join(L); open(os.path.join(KHO, "experts", "P4", "dem", "N1206_B1E.md"), "w", encoding="utf-8").write(s + "\n"); print(s)


def chan_doan(T, Z, K1, K2) -> list:
    """Chan doan (KHONG dat truoc, khong dung de chon): tep cua danh sach nghe 24/11 quanh giay da ghi — roi / bat lon nhat giua 2 khoi 2 ms, muc truoc / sau
    so S / N cua tep, max |d2| / RMS cuc bo (+-0,3 s)."""
    import re
    from experts.P4 import common as C
    items = C.items_nat()
    L = ["", "## 5. Chẩn đoán danh sách nghe 24/11 (KHÔNG đặt trước, không dùng để chọn tệp)", "",
         "±0,3 s quanh giây đã ghi: rơi / bật lớn nhất giữa hai khối 2 ms liền nhau; mức khối trước so S (p95 tệp), khối sau so N (p10 tệp); max |d2| / RMS d2 cục bộ (K2c cần ≥ 20).", "",
         "| tệp | nguồn | giây | rơi lớn nhất (dB) @ t (trước − S / sau − N) | bật lớn nhất (dB) @ t | max r | z lưới max (t) | K1 / K2 |", "|---|---|---|---|---|---|---|---|"]
    for ln in open(os.path.join(KHO, "experts", "P4", "dem", "N1124_DANH_SACH_NGHE.md"), encoding="utf-8"):
        c = [x.strip() for x in ln.split("|")]
        if len(c) < 7 or not c[3].startswith("`v6"):
            continue
        i = c[3].strip("`")
        if i not in T:
            L.append(f"| `{i}` | — | {c[5]} | không còn trong tập thật (quyết định 21) | | | | |"); continue
        x = b1e.doc(items[i]["wav"]); n = len(x); r = T[i]; S, N = r["S"], r["N"]; nb = n // 32
        e2 = b1e.db((x[: nb * 32].reshape(nb, 32) ** 2).mean(1)); d = np.diff(e2); d2 = np.zeros(n); d2[1:-1] = x[2:] - 2 * x[1:-1] + x[:-2]
        for t in (float(q) for q in c[5].split(",")):
            a, b = max(int((t - 0.3) * 500), 1), min(int((t + 0.3) * 500), nb - 2); k, k2 = a + int(np.argmin(d[a:b])), a + int(np.argmax(d[a:b]))
            s0, s1 = int((t - 0.3) * 16000), int((t + 0.3) * 16000); j = s0 + int(np.argmax(np.abs(d2[s0:s1]))); sig = np.sqrt(max(np.sum(d2[max(j - 160, 0):j + 161] ** 2) - np.sum(d2[max(j - 8, 0):j + 9] ** 2), 0) / 304) + 1e-9   # nhu K2c: bo +-0,5 ms
            z = Z.get(i); zb = max(z["h"], key=lambda q: q[1]) if z else None
            L.append(f"| `{i}` | {r['src']} | {t:g} | {-d[k]:.0f} @ {(k + 1) * 0.002:.3f} ({e2[k] - S:+.0f} / {e2[k + 1] - N:+.0f}) | {d[k2]:.0f} @ {(k2 + 1) * 0.002:.3f} | "
                     f"{abs(d2[j]) / sig:.1f} | {f'{zb[1]:.1f} ({zb[2]:.2f} s)' if zb else '—'} | {'K1' if i in K1 else ''}{' K2' if i in K2 else ''} |")
    return L


if __name__ == "__main__":
    main()
