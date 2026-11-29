# -*- coding: utf-8 -*-
"""Dựng bộ TEST `p1_dieukien_v5` cho hàng ồn / nền / vang (Huấn duyệt 26/11; đặc tả chốt trước: NHAT_KY 2.38).

Gọi lại máy dựng của dung_bo_v4 / dung_bo_v3 (không sửa chúng), chỉ đổi NGUỒN:
  gốc thật  = p1_tunhien_v2 fold(base) 3–4 (người nói chưa từng dùng), lọc sạch như dung_bo_v3.goc_that (không dùng K1);
  FLEURS     = câu chưa có trong v3 / v4 / v4b (gốc lẫn nền);
  nền        = MUSAN / FLEURS / RIRS_NOISES chưa dùng ở v3 / v4 / v4b; DEMAND (đã dùng hết 17 môi trường) giữ, gắn cờ trong README.
Cỡ mỗi ngôn ngữ: goc 40 · snr 6 loại × 60 · nen 50 · vang 60. Seed 2711. Tiền tố id p1xv5.

  .venv/Scripts/python.exe experts/P1/build_cond/dung_bo_v5.py kiem_nguon     (chỉ đếm nguồn, không ghi gì)
  .venv/Scripts/python.exe experts/P1/build_cond/dung_bo_v5.py build | kiem | selftest
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dung_bo as D  # noqa: E402
import dung_bo_v3 as V3  # noqa: E402
import dung_bo_v4 as V4  # noqa: E402
from cham_dieu_kien import V6, fold, jl  # noqa: E402

BO, SEED, NAT2 = "p1_dieukien_v5", 2711, "p1_tunhien_v2"
CU = ("p1_dieukien_v3", "p1_dieukien_v4", "p1_dieukien_v4b")
N_GOC, N_SNR, N_NEN, N_VANG = 40, 60, 50, 60
_DA: set = set()


def da_dung() -> set:
    """Đường dẫn tương đối (gốc + nền) đã dùng ở v3 / v4 / v4b."""
    if not _DA:
        for b in CU:
            for p in jl(os.path.join(V6, b, "provenance.jsonl")):
                _DA.add(p["goc"]["path"])
                _DA.update(n["path"] for n in p["nguon_tron"] if isinstance(n, dict) and n.get("path"))
    return _DA


def moi(p) -> bool:
    return D.rel(p if isinstance(p, str) else p["path"]) not in da_dung()


def goc_that_v5(lang: str) -> list[dict]:
    """Như dung_bo_v3.goc_that nhưng trên p1_tunhien_v2 fold 3–4; bỏ lọc K1 (không mở K1 test) và quét nhạc v1."""
    from cham_tram import cases_of
    from cham_vang import gop
    cn, mn = cases_of(NAT2), gop(NAT2)
    man = {f"{r['meta']['lang']}/{r['id']}.wav": r for r in json.load(open(os.path.join(V6, NAT2, "manifest.json"), encoding="utf-8"))}
    out = []
    for f, c in sorted(cn.items()):
        m = mn.get(f)
        if not f.startswith(lang + "/") or c["mong_doi"] != "accept" or fold(c["base"]) < 3 or m is None or m["bh"] is None:
            continue
        if m.get("snr_nghi") is None:
            continue
        if m["bh"] >= 25 and m["snr_nghi"] >= 25 and m["loi_bh"] >= 0.7 and m["c50"] >= 20:
            out.append({"id": f"p1n2:{f}", "wav": os.path.join(V6, NAT2, f), "source": "yt", "license": man[f]["meta"]["license"],
                        "person": c["base"], "kenh": c["base"], "file": f})
    return out


_goc_fleurs_cu = V3.goc_fleurs


def goc_fleurs_v5(lang: str, n: int, rng) -> list[dict]:
    return [b for b in _goc_fleurs_cu(lang, 4 * n, rng) if moi(b["wav"])][:n]


_nguon_cu = V3.nguon_chung
_entry_cu = V3.entry
FSD, BUT = os.path.join(D.RAW, "fsd50k_v5"), os.path.join(D.RAW, "but_reverbdb_v5")   # 2.38b: nguồn mới thay MUSAN noise / music và RIRS_NOISES (đã dùng hết)


def fsd_pool(nhom: str) -> list[dict]:
    import csv
    ngan = {"publicdomain/zero/1.0": "CC0 1.0", "licenses/by/3.0": "CC BY 3.0", "licenses/by/4.0": "CC BY 4.0"}
    out = []
    for r in csv.DictReader(open(os.path.join(FSD, "chon.csv"), encoding="utf-8")):
        if r["nhom"] == nhom:
            lic = next(v for k, v in ngan.items() if k in r["license"])
            out.append({"path": os.path.join(FSD, "FSD50K.eval_audio", r["fname"] + ".wav"), "license": f"{lic} (Freesound: {r['uploader']})",
                        "src": f"FSD50K/{nhom}", "ann": r["labels"]})
    return out


def but_files(loai: str) -> list[str]:
    ten = "IR_sweep_15s_45Hzto22kHz_FS16kHz.v00.wav" if loai == "RIR" else "silence_16kHz_60sec.v00.wav"
    return sorted(os.path.join(dp, ten) for dp, _, fs in os.walk(BUT) if os.path.basename(dp) == loai and ten in fs)


def entry_v5(path: str, lic: str, src: str, **kw) -> dict:
    """Nhãn cứng «Apache 2.0 (RIRS_NOISES)» trong v3 / v4 → nhãn đúng khi tệp thuộc BUT ReverbDB."""
    if os.path.abspath(path).startswith(BUT):
        lic, src = "CC BY 4.0 (BUT ReverbDB)", "BUT_ReverbDB/" + os.path.relpath(path, BUT).split(os.sep)[0]
    return _entry_cu(path, lic, src, **kw)


def nguon_v5() -> dict:
    P = _nguon_cu()
    return {"music": fsd_pool("nhac"), "noise": fsd_pool("on"), "speech": [x for x in P["speech"] if moi(x)], "demand": P["demand"],
            "rir": but_files("RIR"), "phong": but_files("silence"), "fleurs": {lg: [q for q in v if moi(q)] for lg, v in P["fleurs"].items()}}


def ap() -> None:
    """Gắn nguồn v5 vào máy dựng v4."""
    V3.goc_that, V3.goc_fleurs, V3.nguon_chung = goc_that_v5, goc_fleurs_v5, nguon_v5
    V3.rir_that, V3.entry = (lambda: but_files("RIR")), entry_v5
    V4.chon = lambda that, fl, rng: rng.choice(that + fl)     # 2.38b: vi chỉ còn 1 câu FLEURS mới → chọn đều mọi gốc, không 50/50 thật / FLEURS
    V4.BO, V4.SEED, V4.DAY = BO, SEED, False
    V4.N_GOC, V4.N_SNR, V4.N_NEN, V4.N_VANG = N_GOC, N_SNR, N_NEN, N_VANG
    V4.the_bo = the_bo


def kiem_nguon() -> None:
    """Đếm nguồn còn dùng được (không ghi tệp)."""
    import random
    ap()
    P = V3.nguon_chung()
    print({k: len(v) for k, v in P.items() if k != "fleurs"}, {lg: len(v) for lg, v in P["fleurs"].items()})
    for lang in ("vi", "en"):
        that = goc_that_v5(lang)
        print(lang, "gốc thật sạch:", len(that), "kênh:", len({b["kenh"] for b in that}),
              "· FLEURS mới:", len(goc_fleurs_v5(lang, 40, random.Random(SEED))))


def the_bo(w, bo_stat: dict, limit) -> None:
    by = collections.Counter(c["ca"].split(".")[0] for c in w.cases)
    md = collections.Counter(c["mong_doi"] for c in w.cases)
    ng = collections.Counter(m["meta"]["source"] for m in w.manifest)
    dm = sum(any("DEMAND" in str(n.get("nguon", "")) for n in p["nguon_tron"] if isinstance(n, dict)) for p in w.prov)
    L = [f"# Thẻ bộ `{BO}` (bộ TEST hàng ồn / nền / vang: chỉ để báo, mỗi cấu hình mở một lần)", "",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1); mã do Claude Code (Claude Opus 5.5) viết theo đặc tả NHAT_KY 2.38",
         f"- **Cách làm:** `experts/P1/build_cond/dung_bo_v5.py` (seed {SEED}{', limit ' + str(limit) if limit else ''}), gọi máy dựng `dung_bo_v4.py` / `dung_bo_v3.py` "
         "(SNR / nền trọng số A theo mức đích; vang bằng RIR có RT60 đo trên RIR). Nhãn từ tham số trộn, không gán tay.",
         f"- **Gốc:** ghi âm thật `{NAT2}` fold(base) 3–4 (YouTube CC BY, kênh không chuyên, person = kênh; chưa dùng ở bộ nào), lọc sạch Brouhaha như v3 "
         "(không lọc theo K1) · FLEURS vi_vn / en_us (CC BY 4.0) câu chưa dùng ở v3 / v4 / v4b.",
         "- **Nền (nguồn mới, NHAT_KY 2.38b):** FSD50K eval (bộ CC BY 4.0; từng clip CC0 / CC BY, ghi người tải lên trong provenance; bỏ clip có nhãn giọng người / TV / radio) "
         "cho ồn (≥ 1 s) và nhạc không lời (≥ 10 s) · BUT ReverbDB (CC BY 4.0): RIR thật + ồn phòng 9 phòng · giọng nền tv: MUSAN speech chưa dùng · "
         f"FLEURS chưa dùng · RIR mô phỏng pyroomacoustics sinh mới · **DEMAND (CC BY 4.0): đã dùng ở bộ học → cờ «nền đã thấy»**: {dm} tệp có nền DEMAND, báo kết quả cả khi bỏ chúng. "
         "Nhãn FSD50K có thể sót giọng người: nhóm `nhac_loa` / `tv` chỉ chấm hàng ồn / nền.",
         f"- **Gốc bị bỏ (sàn A < {V3.MIN_SAN_A:g} dB):** {bo_stat} · gốc cắt ≤ {V4.MAX_S:g} s",
         f"- **Số tệp:** {len(w.cases)} · theo trục: {dict(sorted(by.items()))} · đáp án: {dict(md)} · nguồn gốc: {dict(ng)} · "
         f"person: {len({m['meta']['person'] for m in w.manifest})}",
         "- **Hạn chế:** FLEURS không có mã người nói (person = từng tệp) · loại `nguoi_noi_1`, `quan`, `tv` có giọng người khác · không có ca ghép ồn + vang.",
         "- **Đã kiểm:** *(điền sau)* `dung_bo_v5.py kiem` · `kiem_bo --moi` · `kiem_bo --tat-ca` · `lockbox check` · Spearman(RT60, C50 Brouhaha)"]
    open(os.path.join(D.OUT, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def selftest() -> None:
    assert moi("data/p1_raw/khong_co_tep_nay.wav")
    d = da_dung()
    assert d and any("fleurs" in p for p in d), len(d)
    assert not moi(next(iter(d)).replace("/", os.sep) if os.path.isabs(next(iter(d))) else os.path.join(D.ROOT, next(iter(d))))
    if os.path.isdir(BUT) and os.path.exists(os.path.join(FSD, "chon.csv")):
        r, ph, on, nh = but_files("RIR"), but_files("silence"), fsd_pool("on"), fsd_pool("nhac")
        assert r and ph and on and nh, (len(r), len(ph), len(on), len(nh))
        e = entry_v5(r[0], "Apache 2.0 (RIRS_NOISES)", "RIRS_NOISES/real_rir")
        assert e["giay_phep"] == "CC BY 4.0 (BUT ReverbDB)" and e["nguon"].startswith("BUT_ReverbDB/"), e
        assert all(moi(p) for p in r[:20]) and all(not any(t in x["license"] for t in ("NC", "Sampling")) for x in on + nh)
        print(f"nguồn mới: RIR {len(r)} · ồn phòng {len(ph)} · ồn FSD {len(on)} · nhạc FSD {len(nh)}")
    print("dung_bo_v5 selftest đạt", len(d), "đường dẫn đã dùng")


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
