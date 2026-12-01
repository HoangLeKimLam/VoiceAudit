# -*- coding: utf-8 -*-
"""Hàng 15: đo độc lập M1 ∧ M2 trên tệp T1.x `tinhieu.tiengnoi_*` (luật chốt trước: NHAT_KY_P1 2.108).
Nhãn «20 % / 15 % / 1,4 s» suy từ tham số dựng (`k1_axes_p1._pad_share` / `_mid_speech`); phép đo dùng lại y hệt `do15_doclap_0112`.

  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do15_t1x_0112.py m1   → .tmp_v6/results/do15_t1x_m1_0112.jsonl
  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do15_t1x_0112.py m2   → .tmp_v6/results/do15_t1x_m2_0112.jsonl
  .venv/Scripts/python.exe experts/P1/coverage/do15_t1x_0112.py bang            → .tmp_v6/results/DO15_T1X_0112.md
  .venv/Scripts/python.exe experts/P1/coverage/do15_t1x_0112.py selftest
"""
from __future__ import annotations

import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do15_doclap_0112 as D  # noqa: E402

SRC = os.path.join(D.ROOT, "data_labels", "v6", "k1axes", "p1_v1")
OUT = {k: os.path.join(D.R, f"do15_t1x_{k}_0112.jsonl") for k in ("m1", "m2")}
CAU_HINH = ("k1moi", "SILa_0.3", "SILa_0.5")
H = "Lượng tiếng nói ≥ 2 s và ≥ 30 %"


def t1x(ch: str) -> dict:
    return {r["file"]: r for r in json.load(open(os.path.join(D.R, f"k1_axes_q3011p1set_{ch}.json"), encoding="utf-8"))}


def ds() -> list:
    """[(file, ca)] mọi tệp tinhieu.tiengnoi_* của T1.x P1."""
    return sorted((f, r["ca"]) for f, r in t1x("k1moi").items() if r["ca"].startswith("tinhieu.tiengnoi_"))


def bang() -> None:
    from cong_hd_3011 import cham, vai
    sys.stdout.reconfigure(encoding="utf-8")
    M = {k: {r["file"]: r for r in map(json.loads, open(OUT[k], encoding="utf-8"))} for k in OUT}
    items = ds()
    assert all(f in M["m1"] and f in M["m2"] for f, _ in items), "thiếu số đo"
    xn = {f: D.it_loi(M["m1"][f]) and D.it_loi(M["m2"][f]) for f, _ in items}
    K = {c: t1x(c) for c in CAU_HINH}
    duong = {f for f, _ in items if vai(K["k1moi"][f], H)[0]}
    chua_xn = {f for f in duong if not xn[f]}
    am_nghi = sorted(f for f, _ in items if f not in duong and xn[f])
    theo_ca = collections.defaultdict(lambda: [0, 0])
    for f, ca in items:
        theo_ca[ca][0] += xn[f]
        theo_ca[ca][1] += 1
    L = ["# Hàng 15: M1 ∧ M2 trên tệp T1.x `tinhieu.tiengnoi_*` (luật 2.108; dev)", "",
         "> **Cách đếm (ii) VÔ HIỆU:** M2 (whisper mốc theo từ) kéo dãn mốc qua đoạn lặng −70 dBFS, đếm ~100 % lời ở tệp 15 % / 20 % (NHAT_KY_P1 2.111).",
         "> Không dùng cột (ii) để kết luận.", "",
         "## Nhãn dựng so với đo độc lập", "", "| ca | dựng | M1 ∧ M2 «ít lời» |", "|---|---|---|"]
    for ca, (k, n) in sorted(theo_ca.items()):
        L.append(f"| {ca} | {'dương' if any(f in duong for f, c in items if c == ca) else 'âm'} | {k}/{n} |")
    L += ["", f"- Dương dựng chưa xác nhận: {len(chua_xn)}/{len(duong)}. Âm dựng bị đo là «ít lời» (nhãn âm nghi sai): {len(am_nghi)}.", "",
          "## Cổng HĐ hàng «Lượng tiếng nói», hai cách đếm", "",
          "| cấu hình | (i) nhãn dựng: bắt (Wilson) · ca thấp nhất · cổng | (ii) chỉ dương đã xác nhận: bắt (Wilson) · ca thấp nhất · cổng |", "|---|---|---|"]
    for c in CAU_HINH:
        rows = list(K[c].values())
        a = cham(rows, H)
        b = cham([r for r in rows if r["file"] not in chua_xn], H)
        o = lambda x: (f"{D.wilson(x['k'], x['n'])} · {x['ca_min']} {round(100 * x['ty_min'], 1)} % · chặn oan {x['oan04']}/{x['n04']} · "
                       f"**{'ĐẠT' if x['dat'] else 'TRƯỢT'}**")
        L.append(f"| {c} | {o(a)} | {o(b)} |")
    L += ["", "## Từng tệp dương dựng chưa xác nhận và âm nghi sai", "",
          "| tệp | oracle lời s / dài s | M1 s (%) | M2 s (%) | k1moi / SILa_0.3 / SILa_0.5 |", "|---|---|---|---|---|"]
    for f in sorted(chua_xn) + am_nghi:
        r = K["k1moi"][f]
        q = " / ".join(K[c][f]["decision"] for c in CAU_HINH)
        L.append(f"| `{f}` | {r['oracle']['speech_s']} / {r['oracle']['dur_s']} | {M['m1'][f]['loi_s']} ({M['m1'][f]['loi_pct']}) "
                 f"| {M['m2'][f]['loi_s']} ({M['m2'][f]['loi_pct']}) | {q} |")
    out = os.path.join(D.R, "DO15_T1X_0112.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    items = ds()
    assert len(items) == 144 and all(os.path.exists(os.path.join(SRC, f)) for f, _ in items), len(items)
    print("selftest ok", collections.Counter(c for _, c in items))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1]
    if a in OUT:
        getattr(D, a)(ds(), OUT[a], SRC)
    else:
        {"bang": bang, "selftest": selftest}[a]()
