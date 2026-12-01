# -*- coding: utf-8 -*-
"""Dựng bộ TEST hàng vang `p1_vang_v7` (Huấn duyệt 01/12 11:4x; đặc tả chốt trước: NHAT_KY 2.99 C).

Như p1_vang_v6 (2.52 A; máy dựng dung_bo_v4, không sửa), chỉ đổi RIR:
  RIR  = RIR thật BUT ReverbDB v00 (CC BY 4.0) trong data/p1_raw/but_reverbdb_v5, đường dẫn CHƯA dùng ở bộ nào trong data_labels/v6;
         qua dung_bo_v4.rir_ok; nhãn = T20 Schroeder trên RIR; chỉ giữ T20 < 0,9 s hoặc > 1,1 s;
         hai nửa cân bằng, nửa lớn hơn cắt bớt bằng cách chọn xoay vòng theo phòng.
  gốc  = như v6: p1_tunhien_v2 fold(base) 0–2, lọc sạch (v6 chưa từng mở, đã ở _quarantine/).
Mỗi ngôn ngữ: vang 60 · goc 20. Seed 112. Tiền tố id p1xv7.

  .venv/Scripts/python.exe experts/P1/build_cond/dung_bo_v7vang.py selftest | kiem_nguon | build
"""
from __future__ import annotations

import collections
import datetime
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dung_bo as D  # noqa: E402
import dung_bo_v3 as V3  # noqa: E402
import dung_bo_v4 as V4  # noqa: E402
import dung_bo_v5 as V5  # noqa: E402
import dung_bo_v6vang as V6V  # noqa: E402
from cham_dieu_kien import V6, jl  # noqa: E402

BO, SEED = "p1_vang_v7", 112
N_GOC, N_VANG = 20, 60
LO, HI = 0.9, 1.1


def da_dung() -> set:
    """Mọi đường dẫn (gốc + nguồn trộn) trong provenance của MỌI bộ ở data_labels/v6 (trừ _quarantine)."""
    s = set()
    for b in sorted(os.listdir(V6)):
        p = os.path.join(V6, b, "provenance.jsonl")
        if b.startswith("_") or not os.path.exists(p):
            continue
        for r in jl(p):
            g = r.get("goc")
            if isinstance(g, dict) and g.get("path"):
                s.add(g["path"])
            s.update(n["path"] for n in r.get("nguon_tron") or [] if isinstance(n, dict) and n.get("path"))
    return s


def phong(p: str) -> str:
    return os.path.relpath(p, V5.BUT).split(os.sep)[0]


def xoay_vong(ds: list, n: int, rng: random.Random) -> list:
    """Chọn n phần tử, lần lượt mỗi phòng một RIR (thứ tự trong phòng xáo theo rng)."""
    by = collections.defaultdict(list)
    for r in ds:
        by[r["phong"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out, rooms = [], sorted(by)
    while len(out) < n:
        for k in rooms:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def rir_but(rng: random.Random) -> list[dict]:
    used, lo, hi, bo_qua = da_dung(), [], [], collections.Counter()
    for p in V5.but_files("RIR"):
        if D.rel(p) in used:
            bo_qua["da_dung"] += 1
            continue
        ok = V4.rir_ok(D.load(p))
        if not ok:
            bo_qua["rir_ok"] += 1
        elif LO <= ok[0] <= HI:
            bo_qua["sat_nguong"] += 1
        else:
            (lo if ok[0] < LO else hi).append({"path": p, "rt60": ok[0], "rt60_t30": ok[1], "loai_rir": "that_but", "phong": phong(p)})
    n = min(len(lo), len(hi))
    print(f"RIR BUT: < {LO} s {len(lo)} · > {HI} s {len(hi)} · bỏ {dict(bo_qua)} → giữ {n} + {n}", flush=True)
    for ten, v in (("<", lo), (">", hi)):
        print(f"  {ten}: theo phòng {dict(collections.Counter(r['phong'] for r in v))}", flush=True)
    return xoay_vong(lo, n, rng) + xoay_vong(hi, n, rng)


def ap() -> None:
    V3.goc_that, V3.goc_fleurs = V6V.goc_that_v6, (lambda lang, n, rng: [])
    V3.entry = V5.entry_v5                                     # giấy phép đúng cho tệp BUT ReverbDB
    V4.rir_pool = rir_but
    V4.chon = lambda that, fl, rng: rng.choice(that)
    V4.BO, V4.SEED, V4.DAY = BO, SEED, False
    V4.N_GOC, V4.N_SNR, V4.N_NEN, V4.N_VANG = N_GOC, 0, 0, N_VANG
    V4.the_bo = the_bo


def the_bo(w, bo_stat: dict, limit) -> None:
    by = collections.Counter(c["ca"].split(".")[0] for c in w.cases)
    md = collections.Counter(c["mong_doi"] for c in w.cases)
    vg = [p for p in w.prov if p["ca"].startswith("vang.")]
    rt = sorted(p["do_lai"]["rt60_rir_schroeder_s"] for p in vg)
    ph = collections.Counter(phong(os.path.join(D.ROOT, p["nguon_tron"][0]["path"])) for p in vg)
    L = [f"# Thẻ bộ `{BO}` (bộ TEST hàng vang RT60: chỉ để báo, mỗi cấu hình mở một lần)", "",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 01/12; mã do Claude Code (Claude Opus 5.5) viết theo đặc tả NHAT_KY 2.99 C",
         f"- **Cách làm:** `experts/P1/build_cond/dung_bo_v7vang.py` (seed {SEED}{', limit ' + str(limit) if limit else ''}), gọi máy dựng `dung_bo_v4.py` "
         "(`mot_vang`: chập gốc với RIR). Nhãn = T20 Schroeder đo trên RIR (lọc |T30 − T20| ≤ 20 %), không gán tay.",
         f"- **RIR:** BUT ReverbDB v00 (CC BY 4.0), RIR thật, đường dẫn chưa dùng ở bộ nào trong `data_labels/v6`; chỉ T20 < {LO} s hoặc > {HI} s; "
         f"hai nửa cân bằng, chọn xoay vòng theo phòng. Phòng (số tệp vang): {dict(sorted(ph.items()))}. "
         f"T20 min / trung vị / max: {rt[0]:.2f} / {rt[len(rt) // 2]:.2f} / {rt[-1]:.2f} s.",
         "- **Gốc:** ghi âm thật `p1_tunhien_v2` fold(base) 0–2 (YouTube CC BY, kênh không chuyên, person = kênh), lọc sạch Brouhaha như v5; "
         "không FLEURS. Cùng gốc với `p1_vang_v6` (chưa từng mở, đã chuyển `_quarantine/`).",
         f"- **Gốc bị bỏ (sàn A < {V3.MIN_SAN_A:g} dB):** {bo_stat} · gốc cắt ≤ {V4.MAX_S:g} s",
         f"- **Số tệp:** {len(w.cases)} · theo trục: {dict(sorted(by.items()))} · đáp án: {dict(md)} · person: {len({m['meta']['person'] for m in w.manifest})}",
         "- **Hạn chế:** chỉ 9 phòng BUT, trùng phòng với `p1_dieukien_v5` (khác vị trí micro / loa) · không có ca ghép ồn + vang · "
         "bộ đo X2-RT60 không học trên BUT (đo ngoài miền) · gốc dev của `p1_tunhien_v2` đã được dùng ở `p1_loai_v1` / `p1_nguoi_v1` / `p1_chon_matTH_v1` (không học bộ đo vang).",
         "- **Đã kiểm:** *(điền sau)* `kiem_bo --moi` · `kiem_bo --tat-ca` · `lockbox check` · Spearman(RT60, C50 Brouhaha) · phủ ô"]
    open(os.path.join(D.OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def kiem_nguon() -> None:
    ap()
    r = rir_but(random.Random(SEED))
    print("RIR giữ:", len(r), "· T20 > 1,0:", sum(x["rt60"] > 1.0 for x in r))
    for lang in ("vi", "en"):
        g = V6V.goc_that_v6(lang)
        print(lang, "gốc thật sạch:", len(g), "kênh:", len({b["kenh"] for b in g}))


def selftest() -> None:
    assert "p1x" + BO.rsplit("_", 1)[-1] == "p1xv7"
    rs = [{"phong": k, "i": i} for k in "aab" for i in range(3)]
    x = xoay_vong(rs, 4, random.Random(0))
    assert len(x) == 4 and collections.Counter(r["phong"] for r in x) == {"a": 2, "b": 2}, x
    d = da_dung()
    assert any("but_reverbdb_v5" in p for p in d), "phải thấy RIR BUT đã dùng ở v5"
    assert not os.path.exists(os.path.join(V6, BO)), f"đã có {BO}"
    print("dung_bo_v7vang selftest đạt ·", len(d), "đường dẫn đã dùng ·", sum("but_reverbdb_v5" in p for p in d), "tệp BUT đã dùng")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "build":
        ap()
        V4.build(None)
    else:
        {"kiem_nguon": kiem_nguon, "selftest": selftest}[cmd]()
