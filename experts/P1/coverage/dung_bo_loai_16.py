"""Bộ chọn dữ liệu mới cho Hàng 16 (Loại âm thanh): `data_labels/v6/p1_loai_v1`.

Mục đích:
  Cung cấp bộ dữ liệu sạch 100 % nhãn từ nguồn (KHÔNG dùng `loai_tay`), tách hoàn toàn khỏi
  `p1_k1bosung_v1`, `p1_tunhien_v1` và fold test 3–4 để thiết kế / chọn L1 (hát) và AT-MLP
  (nhạc có hát, sách nói, phát thanh vs lời nói tự nhiên vi/en).

Các nhóm (seed 291116, tất cả chuẩn hoá WAV 16 kHz mono −23 dBFS, đoạn giữa ≤ 20 s):
  1. loai.hat_khong_nhac  (40 tệp): VocalSet `excerpts` (CC BY 4.0, 20 ca sĩ × 2 đoạn có lời) → 04
  2. loai.nhac_co_hat     (40 tệp): MUSAN `music` (vocals=Y, giấy phép mở, chưa dùng ở kb1)    → 04
  3. loai.nhac_khong_loi  (30 tệp): MUSAN `music` (vocals=N, giấy phép mở, chưa dùng ở kb1)    → 04
  4. loai.sach_noi_en     (30 tệp): MUSAN `speech/librivox` (english, PD, chưa dùng ở kb1)     → 04
  5. loai.phat_thanh_en   (30 tệp): MUSAN `speech/us-gov` (Public Domain)                      → 04
  6. loai.doi_chung_vi    (30 tệp): `p1_tunhien_v2` fold dev (fold < 3, K1-OK, 30 kênh vi)     → accept
  7. loai.doi_chung_en    (28 tệp): `p1_tunhien_v2` fold dev (fold < 3, K1-OK, 28 kênh en)     → accept

Cách chạy:
  .venv/Scripts/python.exe experts/P1/coverage/dung_bo_loai_16.py selftest | build | kiem | readme
"""
from __future__ import annotations

import collections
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

BO, PRE, SEED, SR = "p1_loai_v1", "p1lo1", 291116, 16000
OUT = os.path.join(D.ROOT, "data_labels", "v6", BO)
CAT_S = 20.0
MIN_DUR_S = 8.0
NGOAI = "bộ chọn K1 (hàng 16 loại âm thanh), không dùng học / chấm hệ thống"
LY_DO_04 = "không phải ghi âm lời nói"
VOCALSET_FULL = os.path.join(D.ROOT, "data", "p1_raw", "vocalset_2811", "VocalSet", "FULL")
KB1_PROV = os.path.join(D.ROOT, "data_labels", "v6", "p1_k1bosung_v1", "provenance.jsonl")


# ----------------------------------------------------------------------------- hàm thuần
def cut_center(x: np.ndarray, max_s: float = CAT_S) -> np.ndarray:
    n = int(round(max_s * SR))
    if len(x) <= n:
        return x.copy()
    a = (len(x) - n) // 2
    return x[a : a + n].copy()


def load_used_kb1() -> set[str]:
    used: set[str] = set()
    if os.path.exists(KB1_PROV):
        for line in open(KB1_PROV, encoding="utf-8"):
            r = json.loads(line)
            for s in r.get("nguon", []):
                used.add(os.path.normpath(s.get("path", "")))
    return used


def pick_vocalset_excerpts(rng: random.Random, per_singer: int = 2) -> list[dict]:
    by_singer: dict[str, list[str]] = collections.defaultdict(list)
    for w in sorted(glob.glob(os.path.join(VOCALSET_FULL, "**", "*.wav"), recursive=True)):
        if "excerpt" not in os.path.basename(w).lower() and "excerpt" not in os.path.dirname(w).lower():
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
                    "src_label": "VocalSet excerpts (CC BY 4.0)",
                    "base_id": f"vs_{singer}_{os.path.basename(w)[:-4]}",
                }
            )
    return out


def pick_musan_music(rng: random.Random, vocals: str, n: int, used: set[str]) -> list[dict]:
    mm = D.musan_meta("music")
    cands = [
        (p, m)
        for p, m in sorted(mm.items())
        if D.license_text_ok(m["license"])
        and m.get("vocals") == vocals
        and os.path.normpath(D.rel(p)) not in used
        and sf.info(p).duration >= CAT_S + 2.0
    ]
    rng.shuffle(cands)
    out = []
    for p, m in cands[:n]:
        ten = os.path.basename(p)[:-4]
        out.append(
            {
                "wav": p,
                "person": f"musan_music:{ten}",
                "source": "musan",
                "license": m["license"],
                "src_label": f"MUSAN music (vocals={vocals})",
                "base_id": ten,
            }
        )
    return out


def pick_musan_speech(rng: random.Random, subdir: str, n: int, used: set[str], vocals_filter: str | None = None) -> list[dict]:
    sp = D.musan_meta("speech")
    cands = [
        (p, m)
        for p, m in sorted(sp.items())
        if (os.sep + subdir + os.sep) in p
        and D.license_text_ok(m["license"])
        and (vocals_filter is None or m.get("vocals") == vocals_filter)
        and os.path.normpath(D.rel(p)) not in used
        and sf.info(p).duration >= CAT_S + 2.0
    ]
    rng.shuffle(cands)
    out = []
    for p, m in cands[:n]:
        ten = os.path.basename(p)[:-4]
        out.append(
            {
                "wav": p,
                "person": f"musan_{subdir}:{ten}",
                "source": "musan",
                "license": m["license"],
                "src_label": f"MUSAN speech/{subdir}",
                "base_id": ten,
            }
        )
    return out


# ----------------------------------------------------------------------------- build
def build() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    rng = random.Random(SEED)
    used_kb1 = load_used_kb1()

    vs_items = pick_vocalset_excerpts(rng, per_singer=2)
    mus_voc = pick_musan_music(rng, "Y", 40, used_kb1)
    mus_ins = pick_musan_music(rng, "N", 30, used_kb1)
    libri = pick_musan_speech(rng, "librivox", 30, used_kb1, vocals_filter="english")
    usgov = pick_musan_speech(rng, "us-gov", 30, used_kb1, vocals_filter=None)

    pools_v2 = N19.load_clean_v2_dev()
    dc_vi = sorted(pools_v2["vi"], key=lambda d: d["person"])[:30]
    dc_en = sorted(pools_v2["en"], key=lambda d: d["person"])[:28]

    groups = [
        ("loai.hat_khong_nhac", "en", "04", LY_DO_04, vs_items),
        ("loai.nhac_co_hat", "en", "04", LY_DO_04, mus_voc),
        ("loai.nhac_khong_loi", "en", "04", LY_DO_04, mus_ins),
        ("loai.sach_noi_en", "en", "04", LY_DO_04, libri),
        ("loai.phat_thanh_en", "en", "04", LY_DO_04, usgov),
        ("loai.doi_chung_vi", "vi", "accept", None, dc_vi),
        ("loai.doi_chung_en", "en", "accept", None, dc_en),
    ]
    for ca, _, _, _, items in groups:
        print(f"  {ca}: {len(items)} tệp")
        assert len(items) >= 20, f"{ca}: quá ít ({len(items)})"

    os.makedirs(os.path.join(OUT, "loai"), exist_ok=True)
    man, cases, prov = [], [], []
    idx = 0

    for ca, lang, mong_doi, ly_do, items in groups:
        for it in items:
            x = D.load(it["wav"])
            seg = cut_center(x, CAT_S)
            y, lvl = D.normalize(seg)
            rid = f"{PRE}_loai_{lang}_{idx:04d}"
            idx += 1
            rel_wav = f"loai/{rid}.wav"
            out_wav = os.path.join(OUT, rel_wav)
            sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")

            src_sha = it.get("sha256") or D.sha256(it["wav"])
            base_id = it.get("base_id") or it["id"]
            k1_ca = {"ca": ca, "mong_doi": mong_doi, "ly_do": ly_do, "ca_bien": False}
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
                    "kind": "p1_loai",
                    "cfg": ca,
                    "src": base_id,
                    "wav": f"../v6/{BO}/{rel_wav}",
                    "meta": meta,
                }
            )
            cases.append({"file": rel_wav, "hang": "loai", **k1_ca, "lang": lang, "base": base_id})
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
                    "tham_so": {"cat_giua_s": CAT_S, "muc_rms_dbfs": D.LEVEL_DBFS},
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
    used_kb1 = load_used_kb1()
    errs = []
    for m, p in zip(man, prov):
        wav = os.path.join(D.ROOT, p["file"])
        if not os.path.exists(wav):
            errs.append((m["id"], "thiếu wav"))
            continue
        if D.sha256(wav) != p["sha256"]:
            errs.append((m["id"], "sai sha256"))
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1 or info.duration < 7.5:
            errs.append((m["id"], f"định dạng/độ dài {info.samplerate}/{info.channels}/{info.duration:.1f}s"))
        src_path = os.path.normpath(p["nguon"][0]["path"])
        if src_path in used_kb1:
            errs.append((m["id"], f"trùng tệp kb1: {src_path}"))
        if m["meta"]["person"].startswith("yt:") and fold(m["meta"]["person"]) >= 3:
            errs.append((m["id"], f"lộ fold test: {m['meta']['person']}"))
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
            "- **Là gì:** bộ chọn dữ liệu sạch (100 % nhãn từ nguồn, KHÔNG dùng `loai_tay`) cho **Hàng 16 (Loại âm thanh)** — phủ nhạc có hát, hát không nhạc đệm, nhạc không lời, sách nói, phát thanh/phát biểu và đối chứng lời nói tự nhiên `vi` / `en`.",
            f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 29/11; mã `experts/P1/coverage/dung_bo_loai_16.py` (Antigravity).",
            "- **Nguồn + giấy phép:** VocalSet `excerpts` (CC BY 4.0, 20 ca sĩ); MUSAN `music` / `speech/librivox` / `speech/us-gov` (CC BY / Public Domain, tách hoàn toàn khỏi `p1_k1bosung_v1`); `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, tách khỏi `p1_tunhien_v1`). Chi tiết từng tệp: `provenance.jsonl`.",
            "- **Cách làm:** cắt đoạn giữa tối đa 20 s, chuẩn hoá WAV 16 kHz mono −23 dBFS.",
            "- **Nguồn nhãn:** từ siêu dữ liệu nguồn gốc (`VocalSet` excerpts = hát; `MUSAN ANNOTATIONS` vocals Y/N; `librivox` = sách nói PD; `us-gov` = phát thanh/phát biểu PD; `p1_tunhien_v2` dev K1-OK = lời nói tự nhiên).",
            "- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi` (chỉ thử K1, không học/chấm pipeline).",
            "- **Hạn chế:** chưa có podcast / sách nói **tiếng Việt** sạch giấy phép (chỉ có tiếng Anh từ MUSAN/VocalSet; muốn mở rộng tiếng Việt cần duyệt tải `VietAI/Bud500` Apache-2.0 hoặc nguồn CC BY riêng). Ô `sach_noi_en` / `phat_thanh_en` hiện AST bỏ sót gần như 100 % — dùng để thử L1 / AT-MLP.",
            "- **Đã kiểm:** chạy `dung_bo_loai_16.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.",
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
    short = np.arange(10 * SR, dtype=np.float32)
    assert len(cut_center(short, 20.0)) == 10 * SR
    print("dung_bo_loai_16 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "build": build, "kiem": kiem, "readme": readme}[cmd]()
