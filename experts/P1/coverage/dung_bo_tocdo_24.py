"""Bộ dữ liệu đo hệ quả Hàng 24 (Tốc độ phát lệch ± 5 %): `data_labels/v6/p1_tocdo_v1`.

Mục đích:
  Theo hợp đồng `VoiceAudit_6Muc.html`, Hàng 24 là «không tự kiểm được» (tuyên bố giới hạn).
  Bộ này dùng để **đo hệ quả thực tế lên pipeline `Product`** (tỉ lệ báo nhầm «đổi giọng cả file» /
  đổi nhãn 01 → 02/03) tại các mốc ± 3 / 5 / 8 / 12 / 15 % ở cả 2 chế độ:
    - `giu_cao_do` (`ffmpeg atempo`, như người dùng tua trên app nghe/video)
    - `doi_cao_do` (`ffmpeg asetrate + aresample`, như lệch tốc độ xung nhịp / băng đĩa)
  nhằm đổi mốc 5–12 % / > 12 % từ «suy ra từ thiết kế» thành «đã đo».

Nguồn gốc sạch:
  12 kênh sạch (6 `vi` + 6 `en`) từ `p1_tunhien_v2` fold dev (`fold < 3`, K1-OK, tách 100 % khỏi
  `p1_tunhien_v1` và fold test 3–4), đoạn giữa 12 s (sau đổi tốc độ ± 15 % vẫn dài ~10,4–14,1 s).

Tổng: 12 gốc × (1 đối chứng 0 % + 10 mức × 2 chế độ) = 252 tệp (12 tệp / ô, 6 vi + 6 en).

Cách chạy:
  .venv/Scripts/python.exe experts/P1/coverage/dung_bo_tocdo_24.py selftest | build | kiem | readme
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond"), os.path.join(HERE, "..", "..", "..")]
import dung_bo as D  # noqa: E402
import dung_bo_nguoi_19 as N19  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402

BO, PRE, SEED, SR = "p1_tocdo_v1", "p1td1", 291124, 16000
OUT = os.path.join(D.ROOT, "data_labels", "v6", BO)
CUT_S = 12.0
N_PER_LANG = 6
NGOAI = "bộ đo hệ quả (hàng 24 tốc độ phát), không dùng học / chấm hệ thống"
PCTS = (-15, -12, -8, -5, -3, 3, 5, 8, 12, 15)
FFMPEG_FALLBACK = (
    r"C:\Users\phand\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe"
)


def find_ffmpeg() -> str:
    p = shutil.which("ffmpeg")
    if p:
        return p
    if os.path.exists(FFMPEG_FALLBACK):
        return FFMPEG_FALLBACK
    raise FileNotFoundError("Không tìm thấy ffmpeg trong PATH hoặc WinGet")


def cut_center(x: np.ndarray, dur_s: float = CUT_S) -> np.ndarray:
    n = int(round(dur_s * SR))
    if len(x) <= n:
        return x.copy()
    a = (len(x) - n) // 2
    return x[a : a + n].copy()


def tag_pct(pct: int) -> str:
    return f"p{pct:02d}" if pct > 0 else f"m{abs(pct):02d}"


def apply_speed(in_wav: str, out_wav: str, pct: int, mode: str, ffmpeg: str) -> None:
    """Biến đổi tốc độ phát `1 + pct/100` bằng ffmpeg: `giu_cao_do` (atempo) hoặc `doi_cao_do` (asetrate+aresample)."""
    factor = 1.0 + pct / 100.0
    assert 0.5 <= factor <= 2.0, factor
    if mode == "giu_cao_do":
        af = f"atempo={factor:.6f}"
    elif mode == "doi_cao_do":
        af = f"asetrate={SR * factor:.4f},aresample={SR}:resampler=soxr"
    else:
        raise ValueError(mode)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", in_wav, "-af", af, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", out_wav]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 and mode == "doi_cao_do":
        # Fallback nếu bản ffmpeg không có libsoxr
        af2 = f"asetrate={SR * factor:.4f},aresample={SR}"
        cmd[cmd.index(af)] = af2
        r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi ({r.returncode}): {r.stderr}")


def pick_bases() -> list[dict]:
    pools = N19.load_clean_v2_dev()
    out = []
    for lang in ("vi", "en"):
        cands = [b for b in pools[lang] if b["dur_s"] >= CUT_S + 2.0 and b["active_s"] >= 7.0]
        cands = sorted(cands, key=lambda d: (-d["dur_s"], d["person"]))[:N_PER_LANG]
        assert len(cands) == N_PER_LANG, f"{lang}: chỉ có {len(cands)} gốc đủ dài"
        out.extend(cands)
    return out


# ----------------------------------------------------------------------------- build
def build() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    ffmpeg = find_ffmpeg()
    bases = pick_bases()
    print(f"Đã chọn {len(bases)} gốc sạch v2 dev (6 vi + 6 en); ffmpeg={ffmpeg}")

    os.makedirs(os.path.join(OUT, "_nguon"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "tocdo"), exist_ok=True)

    man, cases, prov = [], [], []
    idx = 0

    with tempfile.TemporaryDirectory() as tmpd:
        for b in bases:
            x = D.load(b["wav"])
            seg = cut_center(x, CUT_S)
            seg_n, _ = D.normalize(seg)
            base_wav = os.path.join(OUT, "_nguon", f"{b['id']}.wav")
            sf.write(base_wav, seg_n.astype(np.float32), SR, subtype="PCM_16")
            base_dur = len(seg_n) / SR

            specs = [("tocdo.goc_0pct", 0, "goc")]
            for mode in ("giu_cao_do", "doi_cao_do"):
                for pct in PCTS:
                    specs.append((f"tocdo.{mode}_{tag_pct(pct)}", pct, mode))

            for ca, pct, mode in specs:
                rid = f"{PRE}_tocdo_{b['lang']}_{idx:04d}"
                idx += 1
                rel_wav = f"tocdo/{rid}.wav"
                out_wav = os.path.join(OUT, rel_wav)

                if pct == 0:
                    y, lvl = D.normalize(seg_n)
                    sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")
                else:
                    tmp_out = os.path.join(tmpd, f"{rid}.wav")
                    apply_speed(base_wav, tmp_out, pct, mode, ffmpeg)
                    y_raw = D.load(tmp_out)
                    y, lvl = D.normalize(y_raw)
                    sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")

                dur_out = len(y) / SR
                factor = 1.0 + pct / 100.0
                k1_ca = {
                    "ca": ca,
                    "pct": pct,
                    "che_do": mode,
                    "mong_doi": "do_he_qua",
                    "ly_do": None,
                    "ca_bien": False,
                }
                meta = {
                    "lang": b["lang"],
                    "source": "yt",
                    "person": b["person"],
                    "speaker": b["person"],
                    "channel_id": b["channel_id"],
                    "recording": b["recording"],
                    "url": b["url"],
                    "license": b["license"],
                    "level1": ["01_nguyen_ban"],
                    "level2": [],
                    "edits": [],
                    "nhan_chac": "01_co_kha_nang",
                    "ngoai_pham_vi": NGOAI,
                    "k1_ca": k1_ca,
                }
                man.append(
                    {
                        "id": rid,
                        "kind": "p1_tocdo",
                        "cfg": ca,
                        "src": b["id"],
                        "wav": f"../v6/{BO}/{rel_wav}",
                        "meta": meta,
                    }
                )
                cases.append({"file": rel_wav, "hang": "tocdo", **k1_ca, "lang": b["lang"], "base": b["id"]})
                prov.append(
                    {
                        "id": rid,
                        "file": D.rel(out_wav),
                        "sha256": D.sha256(out_wav),
                        **k1_ca,
                        "nguon": [
                            {
                                "path": D.rel(b["wav"]),
                                "sha256": b["sha256"],
                                "giay_phep": b["license"],
                                "nguon": "p1_tunhien_v2 dev (YouTube CC BY)",
                                "person": b["person"],
                            }
                        ],
                        "tham_so": {"cat_giua_s": CUT_S, "speed_factor": round(factor, 4), "pct": pct, "che_do": mode},
                        "do_lai": {
                            "do_dai_goc_s": round(base_dur, 3),
                            "do_dai_s": round(dur_out, 3),
                            "ti_le_thoi_gian_do": round(dur_out / base_dur, 4),
                            "ti_le_ky_vong": round(1.0 / factor, 4),
                            "muc_rms_dbfs": round(lvl, 2),
                            "dinh": round(float(np.max(np.abs(y))), 4),
                        },
                    }
                )

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "cases.json"), "w", encoding="utf-8") as fh:
        json.dump(cases, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "goc.json"), "w", encoding="utf-8") as fh:
        json.dump(bases, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in prov)

    print(f"Đã dựng {len(man)} tệp → {D.rel(OUT)}")
    readme()


# ----------------------------------------------------------------------------- kiem độc lập
def kiem() -> None:
    man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    prov = [json.loads(l) for l in open(os.path.join(OUT, "provenance.jsonl"), encoding="utf-8")]
    errs = []
    max_ratio_err = 0.0
    for m, p in zip(man, prov):
        wav = os.path.join(D.ROOT, p["file"])
        if not os.path.exists(wav):
            errs.append((m["id"], "thiếu wav"))
            continue
        if D.sha256(wav) != p["sha256"]:
            errs.append((m["id"], "sai sha256"))
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1:
            errs.append((m["id"], f"định dạng {info.samplerate}/{info.channels}"))
        if fold(m["meta"]["person"]) >= 3:
            errs.append((m["id"], f"lộ fold test: {m['meta']['person']}"))
        err = abs(p["do_lai"]["ti_le_thoi_gian_do"] - p["do_lai"]["ti_le_ky_vong"])
        max_ratio_err = max(max_ratio_err, err)
        if err > 0.02:
            errs.append((m["id"], f"lệch tỉ lệ thời gian {err:.4f}"))
    print(f"Kiểm độc lập {BO}: {len(man)} tệp · lỗi {len(errs)} · max_ratio_err={max_ratio_err:.4f}")
    if errs:
        print("  Mẫu lỗi:", errs[:10])
        raise SystemExit(1)


def readme() -> None:
    cases = json.load(open(os.path.join(OUT, "cases.json"), encoding="utf-8"))
    cnt = collections.Counter(c["ca"] for c in cases)
    rows = [f"| {ca} | đo hệ quả pipeline (01 vs 02/03) | {k} |" for ca, k in sorted(cnt.items())]
    txt = "\n".join(
        [
            f"# Thẻ bộ `{BO}`",
            "",
            "- **Là gì:** bộ dữ liệu đo hệ quả cho **Hàng 24 (Tốc độ phát ± 5 %)** — không phải bộ chặn K1, dùng để chạy qua `Product` đo tỉ lệ báo nhầm «đổi giọng cả file» / đổi nhãn ở các mốc ± 3 / 5 / 8 / 12 / 15 %.",
            f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 30/11; mã `experts/P1/coverage/dung_bo_tocdo_24.py` (Antigravity).",
            "- **Nguồn + giấy phép:** 12 gốc sạch (6 `vi` + 6 `en`) từ `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, tách 100 % khỏi `p1_tunhien_v1` và fold test 3–4). Chi tiết từng tệp: `provenance.jsonl`.",
            "- **Cách làm:** cắt đoạn giữa 12 s (`_nguon/`), biến đổi tốc độ bằng `ffmpeg` ở 2 chế độ: `giu_cao_do` (`atempo`) và `doi_cao_do` (`asetrate + aresample`), chuẩn hoá −23 dBFS WAV 16 kHz mono.",
            "- **Nguồn nhãn:** tham số biến đổi tất định; kiểm độc lập bằng tỉ số độ dài thực tế `do_dai_s / do_dai_goc_s` so với `1 / speed_factor`.",
            "- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi`.",
            "- **Lưu ý khi chạy `Product`:** do lỗi không tất định `oneDNN int8` (`BAO_LOI_SAN_PHAM_KHONG_TAT_DINH_2911.md`), cần so trong cùng 1 tiến trình hoặc cùng chế độ X/Y.",
            "- **Đã kiểm:** `dung_bo_tocdo_24.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.",
            "",
            "| ca | mục đích | số tệp |",
            "|---|---|---|",
            *rows,
            "",
        ]
    )
    open(os.path.join(OUT, "README.md"), "w", encoding="utf-8").write(txt)
    print(f"Đã ghi {D.rel(os.path.join(OUT, 'README.md'))}")


def selftest() -> None:
    assert tag_pct(-15) == "m15" and tag_pct(5) == "p05"
    ff = find_ffmpeg()
    with tempfile.TemporaryDirectory() as d:
        t = np.arange(4 * SR) / SR
        x = (0.2 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        p_in = os.path.join(d, "in.wav")
        sf.write(p_in, x, SR, subtype="PCM_16")
        for mode in ("giu_cao_do", "doi_cao_do"):
            p_out = os.path.join(d, f"out_{mode}.wav")
            apply_speed(p_in, p_out, 15, mode, ff)
            dur = sf.info(p_out).duration
            assert abs(dur / 4.0 - 1.0 / 1.15) < 0.02, (mode, dur)
    print("dung_bo_tocdo_24 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "build": build, "kiem": kiem, "readme": readme}[cmd]()
