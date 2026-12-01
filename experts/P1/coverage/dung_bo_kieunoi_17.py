"""Bộ dữ liệu kiểm thử Hàng 17 (Kiểu nói — phần EN + đối chứng VI/EN): `data_labels/v6/p1_kieunoi_en_v1`.

Phạm vi trung thực:
  - Phủ các ô CÓ SẴN nguồn mở sạch CC BY 4.0 trên máy:
      1. kieunoi.hat_en          (40 tệp): VocalSet `excerpts` (20 ca sĩ × 2, KHÔNG trùng `p1_loai_v1`, ≥ 10 s) → canh_bao («kiểu nói ngoài phạm vi»; báo hai cách đếm với 04 hàng 16)
      2. kieunoi.lahet_en        (50 tệp): AVID `PARA` `veryloud` (50 người × 1, chọn đoạn L_eqAS cao nhất, ≥ 10 s, kèm L_eqAS dB đo độc lập) → canh_bao («kiểu nói ngoài phạm vi»)
      3. kieunoi.thuong_avid_en  (50 tệp): AVID `PARA` `normal` (cùng 50 người nói, đối chứng cùng phòng thu, ≥ 10 s, kèm L_eqAS dB) → accept
      4. kieunoi.doi_chung_vi    (30 tệp): `p1_tunhien_v2` fold dev (`fold < 3`, K1-OK, 30 kênh vi) → accept
      5. kieunoi.doi_chung_en    (25 tệp): `p1_tunhien_v2` fold dev (`fold < 3`, K1-OK, 25 kênh en) → accept
  - CHƯA phủ (ghi rõ trong README): thì thầm (VI/EN), trẻ em, và toàn bộ kiểu nói tiếng Việt
    (bắt buộc tự ghi theo `lanes/P1/KICH_BAN_TU_GHI_KIEU_NOI.md`).

Cách chạy:
  .venv/Scripts/python.exe experts/P1/coverage/dung_bo_kieunoi_17.py selftest | build | kiem | readme
"""
from __future__ import annotations

import collections
import csv
import datetime
import glob
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond"), os.path.join(HERE, "..", "..", "..")]
import dung_bo as D  # noqa: E402
import dung_bo_nguoi_19 as N19  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402

BO, PRE, SEED, SR = "p1_kieunoi_en_v1", "p1kn1", 291117, 16000
OUT = os.path.join(D.ROOT, "data_labels", "v6", BO)
CAT_S, MIN_DUR_S = 20.0, 10.0
NGOAI = "bộ kiểm K1 (hàng 17 kiểu nói — phần EN + đối chứng), không dùng học / chấm hệ thống"
W_KN = "kiểu nói ngoài phạm vi"
VOCALSET_FULL = os.path.join(D.ROOT, "data", "p1_raw", "vocalset_2811", "VocalSet", "FULL")
AVID_DIR = os.path.join(D.ROOT, "data", "p1_raw", "avid_fullband_2811", "Repositoty 2,full band")
LOAI_PROV = os.path.join(D.ROOT, "data_labels", "v6", "p1_loai_v1", "provenance.jsonl")


# ----------------------------------------------------------------------------- hàm thuần
def cut_center(x: np.ndarray, max_s: float = CAT_S) -> np.ndarray:
    n = int(round(max_s * SR))
    if len(x) <= n:
        return x.copy()
    a = (len(x) - n) // 2
    return x[a : a + n].copy()


def load_used_loai() -> set[str]:
    used: set[str] = set()
    if os.path.exists(LOAI_PROV):
        for line in open(LOAI_PROV, encoding="utf-8"):
            r = json.loads(line)
            for s in r.get("nguon", []):
                used.add(os.path.normpath(s.get("path", "")))
    return used


def pick_vocalset_unused(rng: random.Random, used: set[str], per_singer: int = 2) -> list[dict]:
    by_singer: dict[str, list[str]] = collections.defaultdict(list)
    for w in sorted(glob.glob(os.path.join(VOCALSET_FULL, "**", "*.wav"), recursive=True)):
        if "excerpt" not in os.path.basename(w).lower() and "excerpt" not in os.path.dirname(w).lower():
            continue
        if os.path.normpath(D.rel(w)) in used:
            continue
        if sf.info(w).duration < MIN_DUR_S:
            continue
        singer = os.path.relpath(w, VOCALSET_FULL).split(os.sep)[0]
        by_singer[singer].append(w)
    out = []
    for singer in sorted(by_singer):
        cands = list(by_singer[singer])
        rng.shuffle(cands)
        for w in cands[:per_singer]:
            out.append(
                {
                    "wav": w,
                    "person": f"vocalset:{singer}",
                    "source": "vocalset",
                    "license": "CC BY 4.0",
                    "src_label": "VocalSet excerpts (CC BY 4.0, không trùng p1_loai_v1)",
                    "base_id": f"vs_{singer}_{os.path.basename(w)[:-4]}",
                    "extra": {"kieu_goc": "singing_excerpt", "dur_goc_s": round(sf.info(w).duration, 2)},
                }
            )
    return out


def pick_avid_para(category: str) -> list[dict]:
    csv_path = os.path.join(AVID_DIR, "Metadata_with_labels_PARA_fullband.csv")
    by_spk: dict[str, list[dict]] = collections.defaultdict(list)
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        if r.get("Intensity_category_label") != category:
            continue
        fn = r["Filename"]
        if not fn.endswith(".wav"):
            fn += ".wav"
        p = os.path.join(AVID_DIR, "PARA", fn)
        if not os.path.exists(p):
            continue
        dur = sf.info(p).duration
        if dur < MIN_DUR_S:
            continue
        leq = float(r["L_eqAS"])
        spk = r["Speaker_ID"]
        by_spk[spk].append(
            {
                "wav": p,
                "person": f"avid:{spk}",
                "source": "avid",
                "license": "CC BY 4.0",
                "src_label": f"AVID PARA fullband ({category}, CC BY 4.0)",
                "base_id": f"avid_{os.path.basename(p)[:-4]}",
                "leq_as_db": round(leq, 2),
                "extra": {
                    "intensity_label": category,
                    "gender": r.get("Gender", ""),
                    "L_eqAS_db": round(leq, 2),
                    "dur_goc_s": round(dur, 2),
                },
            }
        )
    out = []
    for spk in sorted(by_spk):
        # veryloud: lấy đoạn có L_eqAS cao nhất; normal: lấy đoạn có L_eqAS gần trung vị nhất
        cands = by_spk[spk]
        if category == "veryloud":
            best = max(cands, key=lambda d: (d["leq_as_db"], d["base_id"]))
        else:
            best = sorted(cands, key=lambda d: (d["leq_as_db"], d["base_id"]))[len(cands) // 2]
        out.append(best)
    return out


# ----------------------------------------------------------------------------- build
def build() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    rng = random.Random(SEED)
    used_loai = load_used_loai()

    hat = pick_vocalset_unused(rng, used_loai, per_singer=2)
    lahet = pick_avid_para("veryloud")
    thuong_avid = pick_avid_para("normal")
    pools_v2 = N19.load_clean_v2_dev()
    dc_vi = sorted(pools_v2["vi"], key=lambda d: d["person"])[:30]
    dc_en = sorted(pools_v2["en"], key=lambda d: d["person"])[:25]

    groups = [
        ("kieunoi.hat_en", "en", "canh_bao", W_KN, hat),
        ("kieunoi.lahet_en", "en", "canh_bao", W_KN, lahet),
        ("kieunoi.thuong_avid_en", "en", "accept", None, thuong_avid),
        ("kieunoi.doi_chung_vi", "vi", "accept", None, dc_vi),
        ("kieunoi.doi_chung_en", "en", "accept", None, dc_en),
    ]
    for ca, _, _, _, items in groups:
        print(f"  {ca}: {len(items)} tệp")
        assert len(items) >= 20, f"{ca}: quá ít ({len(items)})"

    os.makedirs(os.path.join(OUT, "kieunoi"), exist_ok=True)
    man, cases, prov = [], [], []
    idx = 0

    for ca, lang, mong_doi, ly_do, items in groups:
        for it in items:
            x = D.load(it["wav"])
            seg = cut_center(x, CAT_S)
            y, lvl = D.normalize(seg)
            rid = f"{PRE}_kieunoi_{lang}_{idx:04d}"
            idx += 1
            rel_wav = f"kieunoi/{rid}.wav"
            out_wav = os.path.join(OUT, rel_wav)
            sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")

            src_sha = it.get("sha256") or D.sha256(it["wav"])
            base_id = it.get("base_id") or it["id"]
            k1_ca = {"ca": ca, "mong_doi": mong_doi, "ly_do": ly_do, "ca_bien": False}
            if ca == "kieunoi.hat_en":
                k1_ca["ghi_chu_dem"] = "báo hai cách đếm: cảnh báo theo hàng 17 (Kiểu nói) và 04 theo hàng 16 (nhạc/hát)"
            meta = {
                "lang": lang,
                "source": it.get("source", "yt"),
                "person": it["person"],
                "speaker": it["person"],
                "license": it["license"],
                "level1": ["01_nguyen_ban"],
                "level2": [],
                "edits": [],
                "ngoai_pham_vi": NGOAI,
                "k1_ca": k1_ca,
            }
            for opt in ("channel_id", "recording", "url"):
                if it.get(opt):
                    meta[opt] = it[opt]

            man.append(
                {
                    "id": rid,
                    "kind": "p1_kieunoi",
                    "cfg": ca,
                    "src": base_id,
                    "wav": f"../v6/{BO}/{rel_wav}",
                    "meta": meta,
                }
            )
            cases.append({"file": rel_wav, "hang": "kieunoi", **k1_ca, "lang": lang, "base": base_id})
            prov.append(
                {
                    "id": rid,
                    "file": D.rel(out_wav),
                    "sha256": D.sha256(out_wav),
                    **k1_ca,
                    "nguon": [
                        {
                            "path": D.rel(it["wav"]),
                            "sha256": src_sha,
                            "giay_phep": it["license"],
                            "nguon": it.get("src_label", "p1_tunhien_v2 dev (YouTube CC BY)"),
                            "person": it["person"],
                        }
                    ],
                    "tham_so": {"cat_giua_s": CAT_S, "muc_rms_dbfs": D.LEVEL_DBFS, **(it.get("extra") or {})},
                    "do_lai": {
                        "muc_rms_dbfs": round(lvl, 2),
                        "dinh": round(float(np.max(np.abs(y))), 4),
                        "do_dai_s": round(len(y) / SR, 2),
                    },
                }
            )

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "cases.json"), "w", encoding="utf-8") as fh:
        json.dump(cases, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in prov)

    print(f"Đã dựng {len(man)} tệp → {D.rel(OUT)}")
    readme()


# ----------------------------------------------------------------------------- kiem độc lập
def kiem() -> None:
    man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    prov = [json.loads(l) for l in open(os.path.join(OUT, "provenance.jsonl"), encoding="utf-8")]
    used_loai = load_used_loai()
    errs = []
    leq_by_ca: dict[str, list[float]] = collections.defaultdict(list)
    for m, p in zip(man, prov):
        wav = os.path.join(D.ROOT, p["file"])
        if not os.path.exists(wav):
            errs.append((m["id"], "thiếu wav"))
            continue
        if D.sha256(wav) != p["sha256"]:
            errs.append((m["id"], "sai sha256"))
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1 or info.duration < 9.5:
            errs.append((m["id"], f"định dạng/độ dài {info.samplerate}/{info.channels}/{info.duration:.1f}s"))
        src_path = os.path.normpath(p["nguon"][0]["path"])
        if p["ca"] == "kieunoi.hat_en" and src_path in used_loai:
            errs.append((m["id"], f"trùng tệp VocalSet của p1_loai_v1: {src_path}"))
        if m["meta"]["person"].startswith("yt:") and fold(m["meta"]["person"]) >= 3:
            errs.append((m["id"], f"lộ fold test: {m['meta']['person']}"))
        if "L_eqAS_db" in p["tham_so"]:
            leq_by_ca[p["ca"]].append(p["tham_so"]["L_eqAS_db"])
    for ca, vals in sorted(leq_by_ca.items()):
        vals.sort()
        print(f"  L_eqAS độc lập {ca}: n={len(vals)}, min/med/max = {vals[0]:.1f} / {vals[len(vals)//2]:.1f} / {vals[-1]:.1f} dB")
    print(f"Kiểm độc lập {BO}: {len(man)} tệp · lỗi {len(errs)}")
    if errs:
        print("  Mẫu lỗi:", errs[:10])
        raise SystemExit(1)


def readme() -> None:
    cases = json.load(open(os.path.join(OUT, "cases.json"), encoding="utf-8"))
    cnt = collections.Counter((c["ca"], c["mong_doi"], c["ly_do"] or "–") for c in cases)
    rows = [f"| {ca} | {md} ({ld}) | {k} |" for (ca, md, ld), k in sorted(cnt.items())]
    txt = "\n".join(
        [
            f"# Thẻ bộ `{BO}`",
            "",
            "- **Là gì:** bộ kiểm thử **Hàng 17 (Kiểu nói)** cho các ô đã có nguồn mở sạch CC BY 4.0 trên máy (hát EN, la hét EN, đối chứng nói thường cùng phòng thu EN, và đối chứng lời nói tự nhiên `vi` / `en`).",
            f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 30/11; mã `experts/P1/coverage/dung_bo_kieunoi_17.py` (Antigravity).",
            "- **Nguồn + giấy phép:** VocalSet `excerpts` (CC BY 4.0, 20 ca sĩ, tách 100 % khỏi `p1_loai_v1`); AVID `PARA` fullband `veryloud` & `normal` (CC BY 4.0, 50 người nói, kèm cột `L_eqAS` dB đo độc lập từ micro cách môi 5 cm); `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY). Chi tiết từng tệp: `provenance.jsonl`.",
            "- **Cách làm:** lọc tệp gốc dài ≥ 10 s, cắt đoạn giữa ≤ 20 s, chuẩn hoá WAV 16 kHz mono −23 dBFS.",
            "- **Nguồn nhãn:** từ lời dặn khi thu âm của tập nguồn (`VocalSet` excerpts = hát; `AVID` `veryloud` vs `normal` đối chiếu `L_eqAS` dB đo độc lập).",
            "- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi` (chỉ thử K1, không học/chấm pipeline).",
            "- **Hạn chế quan trọng:**",
            "  1. **CHƯA có ô thì thầm (VI/EN), trẻ em, và toàn bộ kiểu nói tiếng Việt** — cần bổ sung bằng tự ghi theo `lanes/P1/KICH_BAN_TU_GHI_KIEU_NOI.md`.",
            "  2. `AVID` thu trong phòng thu với micro đeo cách môi 5 cm (khác điều kiện ghi âm thực tế); đã giữ cặp đối chứng `thuong_avid_en` cùng 50 người & cùng phòng thu để tách lệch miền.",
            "  3. `kieunoi.hat_en` là ô tranh cãi giữa hàng 17 (cảnh báo) và hàng 16 (04 nhạc/hát) → luôn báo cả hai cách đếm.",
            "- **Đã kiểm:** `dung_bo_kieunoi_17.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.",
            "",
            "| ca | đáp án | số tệp |",
            "|---|---|---|",
            *rows,
            "",
        ]
    )
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(txt)
    print(f"Đã ghi {D.rel(os.path.join(OUT, 'README.md'))}")


def selftest() -> None:
    x = np.arange(30 * SR, dtype=np.float32)
    c = cut_center(x, 20.0)
    assert len(c) == 20 * SR and c[0] == 5 * SR
    assert len(cut_center(np.zeros(12 * SR, dtype=np.float32), 20.0)) == 12 * SR
    print("dung_bo_kieunoi_17 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "build": build, "kiem": kiem, "readme": readme}[cmd]()
