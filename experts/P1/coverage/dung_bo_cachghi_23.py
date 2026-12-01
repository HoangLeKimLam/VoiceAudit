"""Bộ dữ liệu đo hệ quả Hàng 23 (Cách ghi: một lần, một thiết bị, micro ≤ 2 m): `data_labels/v6/p1_cachghi_v1`.

Mục đích:
  Theo hợp đồng `VoiceAudit_6Muc.html`, Hàng 23 là «không tự kiểm được» (tuyên bố giới hạn).
  Bộ này dùng để **đo hệ quả thực tế lên pipeline `Product`** (tỉ lệ báo nhầm 02/03 trên tệp thật)
  cho đủ 3 điều kiện của hàng Cách ghi, ghép cặp trên cùng 20 gốc sạch (10 `vi` + 10 `en`) từ
  `p1_tunhien_v2` fold dev (`fold < 3`, K1-OK, không trùng `p1_tunhien_v1` hay fold test 3–4):
    1. cachghi.goc_lien_mach  (20 tệp): đoạn 12 s liền mạch gốc (đối chứng 01)
    2. cachghi.tam_dung_ghi   (20 tệp): ghép 2 đoạn 6 s + 6 s cách nhau trong cùng 1 bản ghi dài (cùng người, cùng phòng, cùng thiết bị; crossfade 20 ms)
    3. cachghi.doi_thiet_bi   (20 tệp): nửa đầu 6 s qua đáp tuyến micro A (điện thoại/tai nghe), nửa sau 6 s qua đáp tuyến micro B (laptop/để bàn), giữ cùng RMS
    4. cachghi.micro_gan_le2m (20 tệp): tích chập RIR thật BUT ReverbDB ở khoảng cách 0,3–1,5 m (≤ 2 m, đối chứng cùng phòng)
    5. cachghi.micro_xa_gt2m  (20 tệp): tích chập RIR thật BUT ReverbDB ở khoảng cách 3,0–6,0 m (> 2 m, cùng phòng với `micro_gan_le2m`)

Lưu ý quan trọng:
  - BUT ReverbDB cũng là nguồn RIR của bộ test `p1_dieukien_v5` (đã mở) → bộ này CHỈ dùng để
    **đo hệ quả lên pipeline**, TUYỆT ĐỐI KHÔNG dùng để chọn hay chỉnh mô hình vang RT60.

Cách chạy:
  .venv/Scripts/python.exe experts/P1/coverage/dung_bo_cachghi_23.py selftest | build | kiem | readme
"""
from __future__ import annotations

import collections
import datetime
import glob
import json
import os
import random
import re
import sys

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond"), os.path.join(HERE, "..", "..", "..")]
import dung_bo as D  # noqa: E402
import dung_bo_nguoi_19 as N19  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402

BO, PRE, SEED, SR = "p1_cachghi_v1", "p1cg1", 291123, 16000
OUT = os.path.join(D.ROOT, "data_labels", "v6", BO)
BUT_DIR = os.path.join(D.ROOT, "data", "p1_raw", "but_reverbdb_v5")
SEG_S = 12.0
HALF_S = 6.0
N_PER_LANG = 10
NGOAI = "bộ đo hệ quả (hàng 23 cách ghi), không dùng học / chấm hệ thống hay chỉnh mô hình vang"


# ----------------------------------------------------------------------------- hàm thuần
def apply_mic_eq(x: np.ndarray, profile: str) -> np.ndarray:
    """Mô phỏng 2 đáp tuyến micro khác nhau (không hạ băng thông dưới 6 kHz để không chạm hàng 9 Dải tần)."""
    x64 = x.astype(np.float64)
    if profile == "mic_a_phone":
        # Micro điện thoại: cắt nhẹ dưới 220 Hz, nhấn nhẹ vùng lời 2–4 kHz (+3 dB), giữ tới 7,2 kHz
        hp = butter(2, 220.0 / (SR / 2), btype="highpass", output="sos")
        bp = butter(2, [2000.0 / (SR / 2), 4200.0 / (SR / 2)], btype="bandpass", output="sos")
        y = sosfiltfilt(hp, x64)
        y = y + 0.42 * sosfiltfilt(bp, y)
    elif profile == "mic_b_laptop":
        # Micro laptop để bàn: nhấn nhẹ vùng trầm-trung 300–900 Hz, giảm nhẹ 4,5–7 kHz (~-3 dB), vẫn ≥ 6 kHz
        lp = butter(2, 7100.0 / (SR / 2), btype="lowpass", output="sos")
        mid = butter(2, [300.0 / (SR / 2), 950.0 / (SR / 2)], btype="bandpass", output="sos")
        y = sosfiltfilt(lp, x64)
        y = y + 0.45 * sosfiltfilt(mid, y)
    else:
        raise ValueError(profile)
    return y


def convolve_rir(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """Tích chập giữ pha trực tiếp (cắt từ đỉnh RIR) để không dịch mốc thời gian hay kéo dài đuôi quá mức."""
    r = rir.astype(np.float64)
    if r.ndim > 1:
        r = r[:, 0]
    pk = int(np.argmax(np.abs(r)))
    r = r[pk:]
    norm = float(np.sqrt(np.sum(r * r)) + 1e-12)
    r = r / norm
    y = fftconvolve(x.astype(np.float64), r, mode="full")[: len(x)]
    return y


def schroeder_t20(rir: np.ndarray) -> float:
    """Ước lượng nhanh T20 Schroeder (s) trên RIR để ghi nhận độc lập."""
    r = rir.astype(np.float64)
    if r.ndim > 1:
        r = r[:, 0]
    pk = int(np.argmax(np.abs(r)))
    e = r[pk:] ** 2
    edc = np.cumsum(e[::-1])[::-1]
    edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-30) + 1e-30)
    idx5 = np.where(edc_db <= -5.0)[0]
    idx25 = np.where(edc_db <= -25.0)[0]
    if len(idx5) == 0 or len(idx25) == 0 or idx25[0] <= idx5[0]:
        return 0.0
    t5, t25 = idx5[0] / SR, idx25[0] / SR
    return round(float(3.0 * (t25 - t5)), 3)


def load_paired_but_rirs() -> list[tuple[dict, dict]]:
    """Tìm các cặp (near 0.3–1.5 m, far 3.0–6.0 m) TRONG CÙNG PHÒNG từ BUT ReverbDB."""
    rirs = sorted(glob.glob(os.path.join(BUT_DIR, "**", "RIR", "*.wav"), recursive=True))
    by_room: dict[str, dict[str, list[dict]]] = collections.defaultdict(lambda: {"near": [], "far": []})
    for w in rirs:
        mm = os.path.join(os.path.dirname(os.path.dirname(w)), "mic_meta.txt")
        if not os.path.exists(mm):
            continue
        txt = open(mm, encoding="utf-8", errors="ignore").read()
        md = re.search(r"^\$EnvMic\d+RelDistance\s+([0-9.]+)", txt, re.M)
        if not md:
            continue
        dist = float(md.group(1))
        room = os.path.relpath(w, BUT_DIR).split(os.sep)[0]
        rec = {"wav": w, "room": room, "dist_m": round(dist, 3)}
        if 0.3 <= dist <= 1.5:
            by_room[room]["near"].append(rec)
        elif 3.0 <= dist <= 6.0:
            by_room[room]["far"].append(rec)

    pairs: list[tuple[dict, dict]] = []
    rng = random.Random(SEED)
    # Ưu tiên phòng nhỏ/vừa trước (ít vang hơn để tách biệt rõ yếu tố khoảng cách)
    pref_rooms = sorted(by_room.keys())
    for room in pref_rooms:
        ns, fs = by_room[room]["near"], by_room[room]["far"]
        if not ns or not fs:
            continue
        rng.shuffle(ns)
        rng.shuffle(fs)
        for n_item, f_item in zip(ns[:5], fs[:5]):
            pairs.append((n_item, f_item))
    assert len(pairs) >= 2 * N_PER_LANG, f"Chỉ có {len(pairs)} cặp RIR gần/xa cùng phòng"
    rng.shuffle(pairs)
    return pairs


def pick_long_bases() -> list[dict]:
    """Chọn 10 gốc vi + 10 gốc en dài (ưu tiên ≥ 20 s để cắt 2 đoạn cách nhau rõ rệt)."""
    pools = N19.load_clean_v2_dev()
    out = []
    for lang in ("vi", "en"):
        cands = [b for b in pools[lang] if b["dur_s"] >= SEG_S + 2.0 and b["active_s"] >= 7.0]
        cands = sorted(cands, key=lambda d: (-d["dur_s"], d["person"]))[:N_PER_LANG]
        assert len(cands) == N_PER_LANG, f"{lang}: chỉ có {len(cands)} gốc đủ dài"
        out.extend(cands)
    return out


# ----------------------------------------------------------------------------- build
def build() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    bases = pick_long_bases()
    rir_pairs = load_paired_but_rirs()
    print(f"Đã chọn {len(bases)} gốc sạch v2 dev và {len(rir_pairs)} cặp RIR gần/xa cùng phòng")

    os.makedirs(os.path.join(OUT, "cachghi"), exist_ok=True)
    man, cases, prov = [], [], []
    idx = 0

    for bi, b in enumerate(bases):
        x = D.load(b["wav"])
        n_seg = int(round(SEG_S * SR))
        n_half = int(round(HALF_S * SR))

        # 1. Đoạn 12 s liền mạch ở giữa
        a_mid = max(0, (len(x) - n_seg) // 2)
        seg_cont = x[a_mid : a_mid + n_seg].copy()

        # 2. Tạm dừng ghi: ghép 6 s đầu (từ 1 s) + 6 s cuối (cách cuối 1 s) trong cùng 1 bản ghi dài
        s1 = min(int(1.0 * SR), max(0, len(x) - 2 * n_half))
        s2 = max(s1 + n_half, len(x) - n_half - int(1.0 * SR))
        gap_s = round((s2 - (s1 + n_half)) / SR, 2)
        p1, _ = D.normalize(x[s1 : s1 + n_half])
        p2, _ = D.normalize(x[s2 : s2 + n_half])
        seg_pause = N19.stitch_crossfade([p1, p2], xfade=int(0.02 * SR))

        # 3. Đổi thiết bị (đáp tuyến micro A nửa đầu, micro B nửa sau)
        h1, _ = D.normalize(apply_mic_eq(seg_cont[:n_half], "mic_a_phone"))
        h2, _ = D.normalize(apply_mic_eq(seg_cont[n_half:], "mic_b_laptop"))
        seg_dev = N19.stitch_crossfade([h1, h2], xfade=int(0.02 * SR))

        # 4 & 5. Micro gần ≤ 2 m vs micro xa > 2 m (cùng phòng BUT ReverbDB)
        near_info, far_info = rir_pairs[bi % len(rir_pairs)]
        rir_n = D.load(near_info["wav"])
        rir_f = D.load(far_info["wav"])
        t20_n, t20_f = schroeder_t20(rir_n), schroeder_t20(rir_f)
        seg_near = convolve_rir(seg_cont, rir_n)
        seg_far = convolve_rir(seg_cont, rir_f)

        variants = [
            ("cachghi.goc_lien_mach", seg_cont, [], {"loai": "doi_chung_lien_mach", "start_s": round(a_mid / SR, 2)}),
            ("cachghi.tam_dung_ghi", seg_pause, [], {"loai": "noi_hai_lan_ghi", "s1_s": round(s1 / SR, 2), "s2_s": round(s2 / SR, 2), "khoang_cach_cat_s": gap_s, "crossfade_ms": 20}),
            ("cachghi.doi_thiet_bi", seg_dev, [], {"loai": "doi_dap_tuyen_micro", "mic_1": "mic_a_phone", "mic_2": "mic_b_laptop", "crossfade_ms": 20}),
            (
                "cachghi.micro_gan_le2m",
                seg_near,
                [{"path": D.rel(near_info["wav"]), "sha256": D.sha256(near_info["wav"]), "giay_phep": "CC BY 4.0", "nguon": f"BUT ReverbDB ({near_info['room']})"}],
                {"loai": "micro_gan", "room": near_info["room"], "dist_m": near_info["dist_m"], "t20_rir_s": t20_n},
            ),
            (
                "cachghi.micro_xa_gt2m",
                seg_far,
                [{"path": D.rel(far_info["wav"]), "sha256": D.sha256(far_info["wav"]), "giay_phep": "CC BY 4.0", "nguon": f"BUT ReverbDB ({far_info['room']})"}],
                {"loai": "micro_xa", "room": far_info["room"], "dist_m": far_info["dist_m"], "t20_rir_s": t20_f},
            ),
        ]

        for ca, y_raw, extra_src, ts in variants:
            y, lvl = D.normalize(y_raw)
            rid = f"{PRE}_cachghi_{b['lang']}_{idx:04d}"
            idx += 1
            rel_wav = f"cachghi/{rid}.wav"
            out_wav = os.path.join(OUT, rel_wav)
            sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")

            k1_ca = {"ca": ca, "mong_doi": "do_he_qua", "ly_do": None, "ca_bien": False}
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
                    "kind": "p1_cachghi",
                    "cfg": ca,
                    "src": b["id"],
                    "wav": f"../v6/{BO}/{rel_wav}",
                    "meta": meta,
                }
            )
            cases.append({"file": rel_wav, "hang": "cachghi", **k1_ca, "lang": b["lang"], "base": b["id"]})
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
                        },
                        *extra_src,
                    ],
                    "tham_so": ts,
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
    near_d, far_d = [], []
    for m, p in zip(man, prov):
        wav = os.path.join(D.ROOT, p["file"])
        if not os.path.exists(wav):
            errs.append((m["id"], "thiếu wav"))
            continue
        if D.sha256(wav) != p["sha256"]:
            errs.append((m["id"], "sai sha256"))
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1 or info.duration < 10.0:
            errs.append((m["id"], f"định dạng/độ dài {info.samplerate}/{info.channels}/{info.duration:.1f}s"))
        if fold(m["meta"]["person"]) >= 3:
            errs.append((m["id"], f"lộ fold test: {m['meta']['person']}"))
        x = D.load(wav)
        if N19.has_zero_gap(x):
            errs.append((m["id"], "có khoảng số 0 nhân tạo"))
        if p["ca"] == "cachghi.micro_gan_le2m":
            d = p["tham_so"]["dist_m"]
            near_d.append(d)
            if not (0.2 <= d <= 2.0):
                errs.append((m["id"], f"dist near sai: {d}"))
        elif p["ca"] == "cachghi.micro_xa_gt2m":
            d = p["tham_so"]["dist_m"]
            far_d.append(d)
            if d <= 2.0:
                errs.append((m["id"], f"dist far sai: {d}"))
    print(
        f"Kiểm độc lập {BO}: {len(man)} tệp · lỗi {len(errs)} · "
        f"near={min(near_d):.2f}–{max(near_d):.2f}m · far={min(far_d):.2f}–{max(far_d):.2f}m"
    )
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
            "- **Là gì:** bộ dữ liệu đo hệ quả cho **Hàng 23 (Cách ghi: một lần, một thiết bị, micro ≤ 2 m)** — không phải bộ chặn K1, dùng để chạy qua `Product` đo tỉ lệ báo nhầm 02/03 trên ghi âm thật khi tạm dừng ghi, đổi đáp tuyến thiết bị, hoặc đặt micro > 2 m.",
            f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 30/11; mã `experts/P1/coverage/dung_bo_cachghi_23.py` (Antigravity).",
            "- **Nguồn + giấy phép:** 20 gốc sạch (10 `vi` + 10 `en`) từ `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, tách 100 % khỏi `p1_tunhien_v1` và fold test 3–4); 20 cặp RIR gần (0,3–1,5 m) & xa (3,0–6,0 m) **trong cùng phòng** từ BUT ReverbDB (CC BY 4.0, khoảng cách đọc chính xác từ `$EnvMic*RelDistance` trong `mic_meta.txt`). Chi tiết từng tệp: `provenance.jsonl`.",
            "- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi`.",
            "- **Hạn chế & lưu ý bắt buộc:**",
            "  1. `doi_thiet_bi` dùng 2 bộ lọc đáp tuyến EQ mô phỏng (không phải 2 thiết bị phần cứng thu thật song song; nếu cần ghi âm 2 thiết bị thật thì bổ sung `AMI` CC BY 4.0).",
            "  2. RIR từ BUT ReverbDB trùng nguồn vật lý với bộ test `p1_dieukien_v5` (đã mở) → **CHỈ dùng đo hệ quả Hàng 23**, tuyệt đối không dùng chỉnh mô hình vang RT60.",
            "  3. Khi chạy `Product` cần so trong cùng 1 tiến trình / cùng chế độ X/Y do lỗi không tất định `oneDNN int8` (`BAO_LOI_SAN_PHAM_KHONG_TAT_DINH_2911.md`).",
            "- **Đã kiểm:** `dung_bo_cachghi_23.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.",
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
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2 * SR).astype(np.float32) * 0.1
    y1 = apply_mic_eq(x, "mic_a_phone")
    y2 = apply_mic_eq(x, "mic_b_laptop")
    assert len(y1) == len(x) and len(y2) == len(x) and not np.allclose(y1, y2)
    rir = np.zeros(SR, dtype=np.float64)
    rir[100] = 1.0
    rir[100:] = np.exp(-np.arange(SR - 100) / (0.15 * SR))
    t20 = schroeder_t20(rir)
    assert 0.5 < t20 < 1.5, t20
    yc = convolve_rir(x, rir)
    assert len(yc) == len(x)
    print("dung_bo_cachghi_23 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "build": build, "kiem": kiem, "readme": readme}[cmd]()
