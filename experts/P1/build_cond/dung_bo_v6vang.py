# -*- coding: utf-8 -*-
"""Dựng bộ TEST hàng vang `p1_vang_v6` (Huấn duyệt 29/11 «simulated_rirs có sẵn»; đặc tả chốt trước: NHAT_KY 2.52 A).

Gọi máy dựng dung_bo_v4 (mot_vang / viec / build; không sửa), chỉ đổi NGUỒN:
  RIR  = RIRS_NOISES/simulated_rirs (OpenSLR 28, Apache 2.0; 600 phòng mô phỏng, chưa bộ nào dùng). Mỗi phòng ≤ 1 RIR qua dung_bo_v4.rir_ok;
         nhãn = T20 Schroeder đo trên RIR; chỉ giữ T20 < 0,9 s hoặc > 1,1 s; hai nửa cân bằng số RIR.
  gốc  = p1_tunhien_v2 fold(base) 0–2 (chưa dùng để học / chọn bộ đo điều kiện), lọc sạch như v5; chỉ ghi âm thật, không FLEURS.
Mỗi ngôn ngữ: vang 60 · goc 20. Seed 2911. Tiền tố id p1xv6.

  .venv/Scripts/python.exe experts/P1/build_cond/dung_bo_v6vang.py kiem_nguon | build | selftest
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dung_bo as D  # noqa: E402
import dung_bo_v3 as V3  # noqa: E402
import dung_bo_v4 as V4  # noqa: E402
import dung_bo_v5 as V5  # noqa: E402
from cham_dieu_kien import V6, fold, jl  # noqa: E402

BO, SEED, NAT2 = "p1_vang_v6", 2911, "p1_tunhien_v2"
N_GOC, N_VANG = 20, 60
SIM = os.path.join(D.RAW, "rirs_noises", "RIRS_NOISES", "simulated_rirs")
CU = ("p1_dieukien_v1", "p1_dieukien_v2", "p1_dieukien_v3", "p1_dieukien_v4", "p1_dieukien_v4b", "p1_dieukien_v5")
LO, HI = 0.9, 1.1


def da_dung() -> set:
    """Mọi đường dẫn (gốc + nguồn trộn) đã dùng ở v1–v5."""
    s = set()
    for b in CU:
        for p in jl(os.path.join(V6, b, "provenance.jsonl")):
            s.add(p["goc"]["path"])
            s.update(n["path"] for n in p.get("nguon_tron") or [] if isinstance(n, dict) and n.get("path"))
    return s


def rir_sim(rng: random.Random) -> list[dict]:
    """Mỗi phòng: thử tối đa 5 RIR ngẫu nhiên, lấy RIR đầu tiên qua rir_ok và nằm ngoài vùng 0,9–1,1 s. Cân bằng hai nửa."""
    used, lo, hi = da_dung(), [], []
    for size in ("smallroom", "mediumroom", "largeroom"):
        for room in sorted(r for r in os.listdir(os.path.join(SIM, size)) if os.path.isdir(os.path.join(SIM, size, r))):   # bỏ rir_list / room_info
            d = os.path.join(SIM, size, room)
            wavs = sorted(f for f in os.listdir(d) if f.endswith(".wav"))
            for f in rng.sample(wavs, min(5, len(wavs))):
                p = os.path.join(d, f)
                assert D.rel(p) not in used, p
                ok = V4.rir_ok(D.load(p))
                if ok and (ok[0] < LO or ok[0] > HI):
                    (lo if ok[0] < LO else hi).append({"path": p, "rt60": ok[0], "rt60_t30": ok[1], "loai_rir": "sim_openslr", "phong": f"{size}/{room}"})
                    break
    n = min(len(lo), len(hi))
    print(f"RIR mô phỏng OpenSLR: < {LO} s {len(lo)} phòng · > {HI} s {len(hi)} phòng → giữ {n} + {n}", flush=True)
    return rng.sample(lo, n) + rng.sample(hi, n)


def goc_that_v6(lang: str) -> list[dict]:
    """Như dung_bo_v5.goc_that_v5 nhưng trên fold 0–2 của p1_tunhien_v2."""
    from cham_tram import cases_of
    from cham_vang import gop
    cn, mn = cases_of(NAT2), gop(NAT2)
    man = {f"{r['meta']['lang']}/{r['id']}.wav": r for r in json.load(open(os.path.join(V6, NAT2, "manifest.json"), encoding="utf-8"))}
    out = []
    for f, c in sorted(cn.items()):
        m = mn.get(f)
        if not f.startswith(lang + "/") or c["mong_doi"] != "accept" or fold(c["base"]) >= 3 or m is None or m["bh"] is None or m.get("snr_nghi") is None:
            continue
        if m["bh"] >= 25 and m["snr_nghi"] >= 25 and m["loi_bh"] >= 0.7 and m["c50"] >= 20:
            out.append({"id": f"p1n2:{f}", "wav": os.path.join(V6, NAT2, f), "source": "yt", "license": man[f]["meta"]["license"],
                        "person": c["base"], "kenh": c["base"], "file": f})
    return out


def ap() -> None:
    V3.goc_that, V3.goc_fleurs = goc_that_v6, (lambda lang, n, rng: [])
    V4.rir_pool = rir_sim
    V4.chon = lambda that, fl, rng: rng.choice(that)
    V4.BO, V4.SEED, V4.DAY = BO, SEED, False
    V4.N_GOC, V4.N_SNR, V4.N_NEN, V4.N_VANG = N_GOC, 0, 0, N_VANG
    V4.the_bo = the_bo


def the_bo(w, bo_stat: dict, limit) -> None:
    by = collections.Counter(c["ca"].split(".")[0] for c in w.cases)
    md = collections.Counter(c["mong_doi"] for c in w.cases)
    rt = [p["do_lai"]["rt60_rir_schroeder_s"] for p in w.prov if p["ca"].startswith("vang.")]
    phong = {os.path.dirname(p["nguon_tron"][0]["path"]) for p in w.prov if p["ca"].startswith("vang.")}     # thư mục = <cỡ>/<Room>

    L = [f"# Thẻ bộ `{BO}` (bộ TEST hàng vang RT60: chỉ để báo, mỗi cấu hình mở một lần)", "",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 29/11; mã do Claude Code (Claude Opus 5.5) viết theo đặc tả NHAT_KY 2.52 A",
         f"- **Cách làm:** `experts/P1/build_cond/dung_bo_v6vang.py` (seed {SEED}{', limit ' + str(limit) if limit else ''}), gọi máy dựng `dung_bo_v4.py` "
         "(`mot_vang`: chập gốc với RIR). Nhãn = T20 Schroeder đo trên RIR (lọc |T30 − T20| ≤ 20 %), không gán tay.",
         f"- **RIR:** RIRS_NOISES `simulated_rirs` (OpenSLR 28, Apache 2.0), phòng mô phỏng chưa dùng ở bộ nào (v1–v5); mỗi phòng ≤ 1 RIR; "
         f"chỉ T20 < {LO} s hoặc > {HI} s (bỏ vùng sát ngưỡng), hai nửa cân bằng. {len(phong)} phòng khác nhau trong bộ; "
         f"T20 min / trung vị / max: {min(rt):.2f} / {sorted(rt)[len(rt) // 2]:.2f} / {max(rt):.2f} s.",
         f"- **Gốc:** ghi âm thật `{NAT2}` fold(base) 0–2 (YouTube CC BY, kênh không chuyên, person = kênh), chưa dùng để học / chọn bộ đo điều kiện; "
         "lọc sạch Brouhaha như v5; không FLEURS.",
         f"- **Gốc bị bỏ (sàn A < {V3.MIN_SAN_A:g} dB):** {bo_stat} · gốc cắt ≤ {V4.MAX_S:g} s",
         f"- **Số tệp:** {len(w.cases)} · theo trục: {dict(sorted(by.items()))} · đáp án: {dict(md)} · person: {len({m['meta']['person'] for m in w.manifest})}",
         "- **Hạn chế:** phòng mô phỏng (mô hình ảnh), không phải phòng thật · khoảng cách nguồn–micro ≤ 5 m theo bộ RIR · không có ca ghép ồn + vang · "
         "gốc dev của `p1_tunhien_v2` đã được Antigravity dùng ở `p1_loai_v1` / `p1_nguoi_v1` (chỉ thử K1, không học bộ đo điều kiện).",
         "- **Đã kiểm:** *(điền sau)* `kiem_bo --moi` · `kiem_bo --tat-ca` · `lockbox check` · Spearman(RT60, C50 Brouhaha) · phủ ô"]
    open(os.path.join(D.OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def kiem_nguon() -> None:
    """Đếm nguồn (không ghi tệp)."""
    ap()
    r = rir_sim(random.Random(SEED))
    print("RIR giữ:", len(r), "· T20 > 1,0:", sum(x["rt60"] > 1.0 for x in r))
    for lang in ("vi", "en"):
        g = goc_that_v6(lang)
        print(lang, "gốc thật sạch:", len(g), "kênh:", len({b["kenh"] for b in g}))


def selftest() -> None:
    assert "p1x" + BO.rsplit("_", 1)[-1] == "p1xv6"                  # tiền tố id riêng (dung_bo.Writer)
    d = da_dung()
    assert d and not any("simulated_rirs" in p for p in d), "simulated_rirs phải chưa dùng"
    g = goc_that_v6("vi")[:5]
    assert all(fold(b["kenh"]) <= 2 and D.rel(b["wav"]) not in d for b in g), g[:1]
    print("dung_bo_v6vang selftest đạt ·", len(d), "đường dẫn đã dùng")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1]
    if cmd == "build":
        ap()
        V4.build(None)
    else:
        {"kiem_nguon": kiem_nguon, "selftest": selftest}[cmd]()
