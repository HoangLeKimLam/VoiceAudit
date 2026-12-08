# -*- coding: utf-8 -*-
"""Dựng bộ TEST `p1_nen_v1` cho hàng 14 «Nền ≤ 10 %» (kế hoạch lanes/P1/KE_HOACH_HANG14_0712.md mục 3; Huấn duyệt 07/12; NHAT_KY_P1 2.148).

Gọi lại máy dựng dung_bo_v4 / dung_bo_v3 (không sửa chúng), chỉ đổi NGUỒN và DANH SÁCH VIỆC (như dung_bo_v5):
  lời  = p1_tunhien_v1 fold(base) 3–4 (Huấn chọn 07/12: mô hình hàng 14 chỉ học fold 0–1), lọc như k1_axes_p1:
         Brouhaha sạch (dung_bo_v3.goc_that) + nền DFN A ≤ 3 % + K1 nhận, ≥ 8 s, 1 người, băng ≥ 7 kHz, ≥ −35 dBFS, cắt đỉnh < 0,5 %;
         bỏ 24 gốc của k1axes/p1_v2_15 (đã mở cho hàng 15); tối đa 3 tệp / kênh; không dùng FLEURS.
  nền  = nhac_loa: nhạc FSD50K eval mà v5 chưa dùng, qua RIR BUT ReverbDB · ngat_quang («tiếng động»): ồn FSD50K eval v5 chưa dùng ·
         tv: lời FLEURS vi + en chưa dùng ở v3 / v4 / v4b / v5 (lời MUSAN đã dùng hết) + nhạc FSD −10 dB, qua RIR.
Mức nền A (nhãn = tham số trộn, đo lại ở `kiem`): 2 5 8 12 15 20 30 % × 6 kênh / ngôn ngữ + biên 9 10 11 % × 2 kênh / ngôn ngữ (ca_bien).
3 loại × (7 × 12 + 3 × 4) = 288 tệp. Seed 712. Id p1xv1_* (máy dựng lấy đuôi tên bộ; đã kiểm không trùng).

  .venv/Scripts/python.exe experts/P1/build_cond/dung_bo_nen_v1.py kiem_nguon | selftest | build | kiem
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "coverage")]
import dung_bo as D  # noqa: E402
import dung_bo_v3 as V3  # noqa: E402
import dung_bo_v4 as V4  # noqa: E402
import dung_bo_v5 as V5  # noqa: E402
from cham_dieu_kien import NAT, V6, fold, jl  # noqa: E402

BO, SEED = "p1_nen_v1", 712
MUC, BIEN, N_MUC, N_BIEN = (2, 5, 8, 12, 15, 20, 30), (9, 10, 11), 6, 2        # số kênh mỗi ngôn ngữ mỗi ô
LOAI_NEN = ("nhac_loa", "ngat_quang", "tv")
P15 = os.path.join(V6, "k1axes", "p1_v2_15", "goc.json")
_goc_that_cu, _nguon_cu, _expected_cu = V3.goc_that, V3.nguon_chung, D.expected
_DA: set = set()


def da_dung() -> set:
    """Đường dẫn (gốc + nền) đã dùng ở v3 / v4 / v4b / v5."""
    if not _DA:
        for b in (*V5.CU, "p1_dieukien_v5"):
            for p in jl(os.path.join(V6, b, "provenance.jsonl")):
                _DA.add(p["goc"]["path"])
                _DA.update(n["path"] for n in p["nguon_tron"] if isinstance(n, dict) and n.get("path"))
    return _DA


def moi(p) -> bool:
    return D.rel(p if isinstance(p, str) else p["path"]) not in da_dung()


def goc_that_nen(lang: str) -> list[dict]:
    from cham_vang import gop
    from k1_axes_p1 import NAT_K1, NEN_A_MAX, _k1_ok
    mn, k1 = gop(NAT), {r["file"]: r for r in jl(NAT_K1)}
    bo15 = {e["meta"]["file"] for e in json.load(open(P15, encoding="utf-8"))}
    by = collections.defaultdict(list)
    for b in _goc_that_cu(lang):
        f = b["file"]
        if fold(b["kenh"]) >= 3 and f not in bo15 and (mn[f].get("nen_a") is not None and mn[f]["nen_a"] <= NEN_A_MAX) and f in k1 and _k1_ok(k1[f]):
            by[b["kenh"]].append(b)
    rng = random.Random(SEED)
    return [x for ch in sorted(by) for x in rng.sample(sorted(by[ch], key=lambda x: x["file"]), min(3, len(by[ch])))]


def expected_nen(truc: str, v: float) -> tuple:
    m, l, b = _expected_cu(truc, v)
    return m, l, b or (truc == "nen" and 9 <= v <= 11)


def nguon_nen() -> dict:
    P = _nguon_cu()
    tv = [{"path": q, "license": "CC BY 4.0", "src": f"FLEURS/{lg}"} for lg, v in sorted(P["fleurs"].items()) for q in v if moi(q)]
    return {"music": [x for x in V5.fsd_pool("nhac") if moi(x)], "noise": [x for x in V5.fsd_pool("on") if moi(x)],
            "speech": tv, "demand": P["demand"], "rir": V5.but_files("RIR"),           # lời MUSAN đã dùng hết ở v3–v5 → giọng TV = FLEURS chưa dùng
            "phong": V5.but_files("silence"), "fleurs": P["fleurs"]}


def viec(lang: str, that: list, fl: list, rirs: list, rng: random.Random) -> list:
    """Mỗi (loại, mức): k kênh khác nhau của ngôn ngữ này, mỗi kênh một tệp ngẫu nhiên (≥ 5 người / ô khi gộp vi + en)."""
    by = collections.defaultdict(list)
    for b in that:
        by[b["kenh"]].append(b)
    kenh = sorted(by)
    out = []
    for loai in LOAI_NEN:
        for lv, k in [(m, N_MUC) for m in MUC] + [(m, N_BIEN) for m in BIEN]:
            out += [("nen", f"nen_{loai}.{lv}pct", float(lv), loai, rng.choice(by[ch])) for ch in rng.sample(kenh, k)]
    return out


def the_bo(w, bo_stat: dict, limit) -> None:
    by = collections.Counter(c["ca"].split(".")[0] for c in w.cases)
    md = collections.Counter((c["mong_doi"], c["ca_bien"]) for c in w.cases)
    L = [f"# Thẻ bộ `{BO}` (bộ TEST hàng 14 «Nền ≤ 10 %»: chỉ để báo, mở một lần sau khi Huấn duyệt ứng viên)", "",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1); mã do Claude Code (Claude Opus 5.5) viết theo kế hoạch "
         "`lanes/P1/KE_HOACH_HANG14_0712.md` (Huấn duyệt 07/12; NHAT_KY_P1 2.148)",
         f"- **Cách làm:** `experts/P1/build_cond/dung_bo_nen_v1.py` (seed {SEED}), gọi máy dựng `dung_bo_v4.py` / `dung_bo_v3.py`: nền trộn theo "
         "tỉ lệ năng lượng trọng số A đích (`gain_ratio_a`). Nhãn từ tham số trộn, không gán tay, không nghe.",
         "- **Lời:** ghi âm thật `p1_tunhien_v1` fold(base) 3–4 (YouTube CC BY, kênh không chuyên, person = kênh). Lọc như `k1_axes_p1`: Brouhaha sạch, "
         "nền DFN A ≤ 3 %, K1 nhận ≥ 8 s một người. **Đã bỏ 24 gốc của `k1axes/p1_v2_15`** (đã mở cho hàng 15). Tối đa 3 tệp / kênh. "
         "Lưu ý: cùng các kênh này nằm trong phần fold 3–4 của `p1_dieukien_v4`; mô hình hàng 14 chỉ học fold 0–1.",
         "- **Nền:** nhạc FSD50K eval (clip CC0 / CC BY, người tải lên trong provenance) mà v5 chưa dùng, phát qua RIR thật BUT ReverbDB (CC BY 4.0) · "
         "«tiếng động» = ồn ngắt quãng từ 6 clip FSD50K eval v5 chưa dùng · TV = lời FLEURS vi / en (CC BY 4.0) chưa dùng ở v3 / v4 / v4b / v5 (lời MUSAN đã dùng hết), không theo ngôn ngữ tệp, + nhạc FSD −10 dB qua RIR. "
         "Chỉ có 88 clip nhạc mới nên một clip nhạc có thể lặp ở vài tệp (khác đoạn, khác lời).",
         f"- **Gốc bị bỏ (sàn A < {V3.MIN_SAN_A:g} dB):** {bo_stat} · gốc cắt ≤ {V4.MAX_S:g} s",
         f"- **Số tệp:** {len(w.cases)} · theo loại: {dict(sorted(by.items()))} · (đáp án, ca biên): {dict(md)} · "
         f"person: {len({m['meta']['person'] for m in w.manifest})}",
         "- **Ca biên:** nền 9 / 10 / 11 % (`ca_bien`), không chấm.",
         "- **Hạn chế:** ô TV có giọng người khác (hàng 19 / 20 có thể bật); HTDemucs không xác nhận được ô TV (giọng nền vào `vocals`).",
         "- **Đã kiểm:** *(điền sau)* `dung_bo_nen_v1.py kiem` · HTDemucs trên ô nhạc / tiếng động · `kiem_bo --moi` · `kiem_bo --tat-ca` · `lockbox check`"]
    open(os.path.join(D.OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def ap() -> None:
    V3.goc_that, V3.goc_fleurs, V3.nguon_chung, V3.entry = goc_that_nen, (lambda lang, n, rng: []), nguon_nen, V5.entry_v5
    V3.rir_that = lambda: V5.but_files("RIR")
    D.expected = expected_nen
    V4.BO, V4.SEED, V4.DAY, V4.viec, V4.the_bo = BO, SEED, True, viec, the_bo     # DAY: bỏ dựng RIR mô phỏng (không có ca vang)


def kiem_nguon() -> None:
    ap()
    P = V3.nguon_chung()
    print("nguồn nền:", {k: len(v) for k, v in P.items() if k != "fleurs"})
    for lang in ("vi", "en"):
        g = goc_that_nen(lang)
        print(lang, "gốc:", len(g), "kênh:", len({b["kenh"] for b in g}))


def selftest() -> None:
    assert expected_nen("nen", 9) == ("accept", None, True) and expected_nen("nen", 11) == ("04", "nền che tiếng nói", True)
    assert expected_nen("nen", 8) == ("accept", None, False) and expected_nen("nen", 12)[0] == "04" and not expected_nen("nen", 12)[2]
    assert expected_nen("snr", 9.0) == _expected_cu("snr", 9.0)
    bo15 = {e["meta"]["file"] for e in json.load(open(P15, encoding="utf-8"))}
    for lang in ("vi", "en"):
        g = goc_that_nen(lang)
        ch = collections.Counter(b["kenh"] for b in g)
        assert g and not ({b["file"] for b in g} & bo15) and max(ch.values()) <= 3 and all(fold(b["kenh"]) >= 3 for b in g)
        assert len(ch) >= N_MUC, (lang, len(ch))
    print("dung_bo_nen_v1 selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "build":
        ap()
        V4.build(None)
    elif cmd == "kiem":
        V4.BO = BO
        V4.kiem()
    else:
        {"kiem_nguon": kiem_nguon, "selftest": selftest}[cmd]()
