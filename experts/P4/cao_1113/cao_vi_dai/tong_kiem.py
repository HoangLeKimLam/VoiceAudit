# -*- coding: utf-8 -*-
"""Gop kiem_may.jsonl (ASR + do tep that) voi kiem_pho_ket_qua.tsv (Claude nhin pho) -> phan xet tung tep + so lieu cho the bo.
Ra data_labels/v6/p4_cao_vi_dai/kiem_tong.tsv va in bang markdown. KHONG phai nghe tay nguoi.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/tong_kiem.py"""
import collections, json, os

import numpy as np

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SET = os.path.join(BASE, "data_labels", "v6", "p4_cao_vi_dai")


def may_that(r) -> list:
    """ly do 'nghi' theo so do may cho tep that (ham thuan)."""
    why = []
    if r["ty_le_nhac"] > 0.05:
        why.append(f"nhac {r['ty_le_nhac']:.2f}")
    if r["vet_cat"] > 0:
        why.append(f"vet cat {r['vet_cat']} ({','.join(r['vet_cat_loai'])})")
    if r["so_nguoi_ecapa"] and r["so_nguoi_ecapa"] >= 2 and (r["cum_chinh"] or 1) < 0.6:
        why.append(f"ECAPA {r['so_nguoi_ecapa']} cum, cum chinh {r['cum_chinh']}")
    return why


def main():
    K = {}
    for l in open(os.path.join(SET, "kiem_may.jsonl"), encoding="utf-8"):
        r = json.loads(l)
        K[r["id"]] = r
    pho = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in open(os.path.join(SET, "kiem_pho_ket_qua.tsv"), encoding="utf-8")}
    pho.pop("id", None)
    sua = [r for r in K.values() if r["loai"] == "sua"]
    that = [r for r in K.values() if r["loai"] == "that"]
    by_op = collections.defaultdict(list)
    for r in sua:
        by_op[r["kind"]].append(r)
    print("## ASR quanh cho sua (tat ca tep sua)\n")
    print("| thao tac | tep | tep truot (>= 2/3 cho) | cho sua | cho truot | WER(obs, du kien) tb | WER(obs, goc) tb | tu xoa (w2v) con thay trong obs |")
    print("|---|---|---|---|---|---|---|---|")
    for k, rs in sorted(by_op.items()):
        ps = [p for r in rs for p in r["cho_sua"]]
        tx = sum(len(p["tu_xoa_w2v"]) for p in ps)
        print(f"| {k} | {len(rs)} | {sum(r['truot'] for r in rs)} | {len(ps)} | {sum(not p['dat'] for p in ps)} | "
              f"{np.mean([p['wer_exp'] for p in ps]):.3f} | {np.mean([p['wer_goc'] for p in ps]):.3f} | "
              f"{sum(len(p['tu_xoa_con_trong_obs']) for p in ps)} / {tx} |" if tx else
              f"| {k} | {len(rs)} | {sum(r['truot'] for r in rs)} | {len(ps)} | {sum(not p['dat'] for p in ps)} | "
              f"{np.mean([p['wer_exp'] for p in ps]):.3f} | {np.mean([p['wer_goc'] for p in ps]):.3f} | — |")
    print("\n## Tep that (tat ca)\n")
    print(f"tep {len(that)}; nhac > 5 %: {sum(r['ty_le_nhac'] > 0.05 for r in that)}; con vet cat: {sum(r['vet_cat'] > 0 for r in that)}; "
          f"ECAPA >= 2 cum va cum chinh < 0,6: {sum(bool(r['so_nguoi_ecapa'] and r['so_nguoi_ecapa'] >= 2 and (r['cum_chinh'] or 1) < 0.6) for r in that)}; "
          f"ty le nhac trung vi {np.median([r['ty_le_nhac'] for r in that]):.4f}; cum chinh trung vi {np.nanmedian([r['cum_chinh'] or np.nan for r in that]):.2f}")
    ls = "yt:UCqaZQy8Eh5vhgMkj9KZRaew"
    print("\n## So do mo ta (Luan Sach so voi trung vi cac kenh khac) — KHONG ket luan giong may\n")
    keys = ("f0_std_ban_cung", "ty_le_khung_co_thanh", "tu_moi_giay_noi", "khoang_lang_tb", "khoang_lang_cv", "cos_tb_voi_tam", "ty_le_loi")
    print("| tep | " + " | ".join(keys) + " |\n|---|" + "---|" * len(keys))
    for r in that:
        if r["person"] == ls:
            print(f"| {r['id']} | " + " | ".join(str(r[k]) for k in keys) + " |")
    oth = [r for r in that if r["person"] != ls]
    print("| trung vi kenh khac (n=%d) | " % len(oth) + " | ".join(f"{np.nanmedian([r[k] if r[k] is not None else np.nan for r in oth]):.3f}" for k in keys) + " |")
    # phan xet gop cho danh sach nhin
    rows = []
    for i, (v, note) in pho.items():
        r = K.get(i)
        if r is None:
            rows.append((i, v, "chua co so do may", v))
            continue
        if r["loai"] == "sua":
            m = f"ASR {r['so_cho_truot']}/3 cho truot, WER tb {r['wer_exp_tb']}"
            ket = "sai" if (r["so_cho_truot"] == 3 and v != "dung") else "nghi" if (v == "nghi" or r["truot"]) else "dung"
        else:
            why = may_that(r)
            m = "; ".join(why) or f"may: sach (nhac {r['ty_le_nhac']}, vet cat 0, ECAPA {r['so_nguoi_ecapa']} cum / chinh {r['cum_chinh']})"
            ket = "nghi" if (v == "nghi" or why) else "dung"
        rows.append((i, v, m, ket))
    with open(os.path.join(SET, "kiem_tong.tsv"), "w", encoding="utf-8") as f:
        f.write("id\tpho\tmay\tket_luan\tghi_chu_pho\n")
        for i, v, m, k in rows:
            f.write(f"{i}\t{v}\t{m}\t{k}\t{pho[i][1]}\n")
    c = collections.Counter(k for *_, k in rows)
    print(f"\n## Phan xet gop {len(rows)} tep (24 tep nghe_tay + Luan Sach): {dict(c)}")


if __name__ == "__main__":
    assert may_that({"ty_le_nhac": 0.1, "vet_cat": 0, "vet_cat_loai": [], "so_nguoi_ecapa": 1, "cum_chinh": 1.0}) == ["nhac 0.10"]
    main()
