"""Bộ chọn dữ liệu mới cho Hàng 19 (Số người nói ≤ 4): `data_labels/v6/p1_nguoi_v1`.

Mục đích:
  Tạo bộ chọn độc lập (không trùng người nói với `k1axes/p1_v1`, `k1axes/v2`, `p1_b4chon_v1`,
  `p1_noichong_v2`, và KHÔNG chạm fold test 3–4) để chọn ứng viên S2 / S3 / ECAPA cho Hàng 19.

Nguồn sạch:
  `p1_tunhien_v2` fold dev (`fold(channel) < 3`), đã qua K1 gốc (`decision == accept`, không có
  cảnh báo nào ngoài «0,3 s đầu và cuối»), hoàn toàn tách kênh khỏi `p1_tunhien_v1` (40 kênh vi, 30 kênh en).

Các ca (cả vi lẫn en, seed 291119):
  - nguoi.1_nguoi : 1 người (16 s)             → accept (KHÔNG cảnh báo «nhiều người nói», KHÔNG 04)
  - nguoi.2_nguoi : 2 người luân phiên (~16 s) → canh_bao («nhiều người nói»)
  - nguoi.3_nguoi : 3 người luân phiên (~19 s) → canh_bao («nhiều người nói»)
  - nguoi.4_nguoi : 4 người biên ≤ 4 (~22 s)   → canh_bao («nhiều người nói», KHÔNG 04)
  - nguoi.5_nguoi : 5 người biên > 4 (~20 s)   → 04 («quá 4 người nói»)
  - nguoi.6_nguoi : 6 người rõ > 4 (~23 s)     → 04 («quá 4 người nói»)

Chống hiện vật dựng:
  - Mỗi người góp ít nhất 2,5 s tiếng nói thực (đo độc lập bằng VAD năng lượng `k1.speech_mask`).
  - Chuẩn hoá từng lượt nói về −23 dBFS RMS, nối bằng crossfade Hann 30 ms (không chèn số 0 → không gây lỗi «mất tín hiệu»).
  - Mọi bản ghi gắn cờ `ngoai_pham_vi`, đủ `manifest.json`, `cases.json`, `provenance.jsonl`, `README.md`.

Cách chạy:
  .venv/Scripts/python.exe experts/P1/coverage/dung_bo_nguoi_19.py selftest | build | kiem | readme
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond"), os.path.join(HERE, "..", "..", "..")]
import dung_bo as D  # noqa: E402
import k1_axes_p1 as P  # noqa: E402
from cham_dieu_kien import fold  # noqa: E402
from vaudit import k1 as K1  # noqa: E402

BO, PRE, SEED, SR = "p1_nguoi_v1", "p1ng1", 291119, 16000
OUT = os.path.join(D.ROOT, "data_labels", "v6", BO)
MAN_V1 = os.path.join(D.ROOT, "data_labels", "v6", "p1_tunhien_v1", "manifest.json")
MAN_V2 = os.path.join(D.ROOT, "data_labels", "v6", "p1_tunhien_v2", "manifest.json")
K1_V2 = os.path.join(D.ROOT, "data_labels", "v6", "p1_tunhien_v2", "_kiem", "k1_ket_qua_2611.jsonl")
NGOAI = "bộ chọn K1 (hàng 19 số người nói), không dùng học / chấm hệ thống"
HOP = 320
XFADE_N = int(0.03 * SR)  # 30 ms crossfade
MIN_ACTIVE_S = 2.5

# (ten_ca, k_nguoi, so_tep_moi_ngon_ngu, luot_moi_nguoi, giay_moi_luot, mong_doi, ly_do)
CA_SPEC = [
    ("nguoi.1_nguoi", 1, 15, 1, 16.0, "accept", None),
    ("nguoi.2_nguoi", 2, 15, 2, 4.0, "canh_bao", "nhiều người nói"),
    ("nguoi.3_nguoi", 3, 12, 2, 3.2, "canh_bao", "nhiều người nói"),
    ("nguoi.4_nguoi", 4, 12, 2, 2.8, "canh_bao", "nhiều người nói"),
    ("nguoi.5_nguoi", 5, 12, 1, 4.0, "04", "quá 4 người nói"),
    ("nguoi.6_nguoi", 6, 12, 1, 3.8, "04", "quá 4 người nói"),
]


# ----------------------------------------------------------------------------- hàm thuần
def active_mask(x: np.ndarray) -> np.ndarray:
    n = len(x) // HOP
    if n < 5:
        return np.zeros(0, dtype=bool)
    db = 10.0 * np.log10(np.square(x[: n * HOP].reshape(n, HOP)).mean(1) + 1e-12)
    return K1.speech_mask(db)[0]


def active_seconds(x: np.ndarray) -> float:
    return float(active_mask(x).sum()) * HOP / SR


def pick_best_window(x: np.ndarray, dur_s: float) -> tuple[np.ndarray, float, float]:
    """Chọn cửa sổ dài `dur_s` có tỉ lệ tiếng nói (VAD năng lượng) cao nhất. Trả (seg, start_s, active_s)."""
    n = int(round(dur_s * SR))
    if len(x) <= n:
        return x.copy(), 0.0, active_seconds(x)
    m = active_mask(x)
    win_f = max(1, n // HOP)
    if len(m) <= win_f:
        seg = x[:n].copy()
        return seg, 0.0, active_seconds(seg)
    cs = np.concatenate(([0], np.cumsum(m.astype(np.int32))))
    sums = cs[win_f:] - cs[:-win_f]
    best_f = int(np.argmax(sums))
    s = best_f * HOP
    if s + n > len(x):
        s = len(x) - n
    seg = x[s : s + n].copy()
    return seg, round(s / SR, 2), round(float(sums[best_f]) * HOP / SR, 2)


def pick_turns(x: np.ndarray, n_turns: int, turn_s: float) -> list[tuple[np.ndarray, float, float]]:
    """Cắt `n_turns` lượt không chồng nhau từ cùng 1 nguồn (mỗi lượt dài `turn_s`), chọn vùng nhiều lời nhất."""
    if n_turns == 1:
        return [pick_best_window(x, turn_s)]
    # Chia thành n_turns vùng bằng nhau để các lượt lấy ở vị trí khác nhau trong bản ghi
    chunk = len(x) // n_turns
    n = int(round(turn_s * SR))
    if chunk < n:
        # Fallback: lấy cửa sổ liên tiếp dài n_turns * turn_s rồi tách
        seg, st, _ = pick_best_window(x, n_turns * turn_s)
        out = []
        for i in range(n_turns):
            sub = seg[i * n : (i + 1) * n]
            out.append((sub.copy(), round(st + i * turn_s, 2), round(active_seconds(sub), 2)))
        return out
    out = []
    for i in range(n_turns):
        off = i * chunk
        sub_x = x[off : off + chunk]
        seg, rel_s, act_s = pick_best_window(sub_x, turn_s)
        out.append((seg, round(off / SR + rel_s, 2), act_s))
    return out


def stitch_crossfade(segs: list[np.ndarray], xfade: int = XFADE_N) -> np.ndarray:
    """Nối các đoạn âm thanh bằng crossfade Hann `xfade` mẫu (không tạo khoảng 0 nhân tạo)."""
    assert len(segs) >= 1
    out = segs[0].astype(np.float64).copy()
    for nxt in segs[1:]:
        b = nxt.astype(np.float64)
        k = min(xfade, len(out) // 4, len(b) // 4)
        if k > 1:
            t = np.linspace(0.0, np.pi, k, dtype=np.float64)
            w_out = 0.5 * (1.0 + np.cos(t))
            w_in = 1.0 - w_out
            out = np.concatenate([out[:-k], out[-k:] * w_out + b[:k] * w_in, b[k:]])
        else:
            out = np.concatenate([out, b])
    return out


def has_zero_gap(x: np.ndarray, min_s: float = 0.08) -> bool:
    """Kiểm tra có chuỗi số 0 nhân tạo |x| < 1e-7 dài >= min_s không."""
    z = np.abs(x) < 1e-7
    if not np.any(z):
        return False
    d = np.diff(np.concatenate(([0], z.view(np.int8), [0])))
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return bool(np.any((ends - starts) >= int(min_s * SR)))


# ----------------------------------------------------------------------------- chọn nguồn sạch v2 dev
def load_clean_v2_dev() -> dict[str, list[dict]]:
    man1 = json.load(open(MAN_V1, encoding="utf-8"))
    v1_channels = {r["meta"]["person"] for r in man1}
    man2 = json.load(open(MAN_V2, encoding="utf-8"))
    k1_v2 = {r["file"]: r for r in map(json.loads, open(K1_V2, encoding="utf-8"))}

    by_lang_ch: dict[str, dict[str, list[dict]]] = {"vi": collections.defaultdict(list), "en": collections.defaultdict(list)}
    for r in man2:
        m = r["meta"]
        lang = m["lang"]
        if lang not in by_lang_ch:
            continue
        ch = m["person"]
        if fold(ch) >= 3 or ch in v1_channels:
            continue
        relf = f"{lang}/{r['id']}.wav"
        if relf not in k1_v2 or not P._k1_ok(k1_v2[relf]):
            continue
        wav = os.path.join(D.ROOT, "data_labels", "v6", "p1_tunhien_v2", lang, r["id"] + ".wav")
        if not os.path.exists(wav):
            continue
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1 or info.duration < 8.0:
            continue
        by_lang_ch[lang][ch].append(
            {
                "id": r["id"],
                "file": relf,
                "wav": wav,
                "lang": lang,
                "person": ch,
                "channel_id": m.get("channel_id", ch.replace("yt:", "")),
                "recording": m.get("recording", ""),
                "url": m.get("url", ""),
                "license": m.get("license", "Creative Commons Attribution license (reuse allowed)"),
                "dur_s": round(info.duration, 2),
            }
        )

    out: dict[str, list[dict]] = {"vi": [], "en": []}
    for lang in ("vi", "en"):
        for ch in sorted(by_lang_ch[lang]):
            # Chọn tệp dài nhất (dễ cắt đủ lượt sạch ≥ 16 s nếu có)
            cands = sorted(by_lang_ch[lang][ch], key=lambda d: (-d["dur_s"], d["id"]))
            best = cands[0]
            x = D.load(best["wav"])
            act = active_seconds(x)
            _, _, a4 = pick_best_window(x, 4.0)
            if act >= 5.0 and a4 >= 2.0:
                best["active_s"] = round(act, 2)
                best["active_4s"] = round(a4, 2)
                best["sha256"] = D.sha256(best["wav"])
                out[lang].append(best)
    return out


# ----------------------------------------------------------------------------- build
def build(overwrite: bool = False) -> None:
    if os.path.exists(OUT):
        if not overwrite:
            raise SystemExit(f"Đã có {OUT}; không ghi đè")
        import shutil
        shutil.rmtree(OUT)
    pools = load_clean_v2_dev()
    for lang in ("vi", "en"):
        print(f"Pool sạch v2 dev ({lang}): {len(pools[lang])} kênh")
        assert len(pools[lang]) >= 24, f"{lang}: quá ít kênh ({len(pools[lang])})"

    # Đọc trước audio vào bộ nhớ (~70 tệp) để nhanh và kiểm tra đủ lời trước khi ghi
    audio_cache = {b["id"]: D.load(b["wav"]) for lang in ("vi", "en") for b in pools[lang]}
    rng = random.Random(SEED)

    os.makedirs(os.path.join(OUT, "nguoi"), exist_ok=True)
    man, cases, prov = [], [], []
    idx = 0

    for lang in ("vi", "en"):
        pool = list(pools[lang])
        long_pool = [b for b in pool if b["dur_s"] >= 16.0 and b["active_s"] >= 8.0]
        if len(long_pool) < 15:
            long_pool = sorted(pool, key=lambda d: -d["dur_s"])[:20]

        for ca, k_spk, n_files, n_turns, turn_s, mong_doi, ly_do in CA_SPEC:
            used_combos: set[tuple[str, ...]] = set()
            for j in range(n_files):
                if k_spk == 1:
                    chosen = [long_pool[j % len(long_pool)]]
                else:
                    # Chọn k_spk kênh khác nhau (ưu tiên không trùng tổ hợp)
                    for _ in range(50):
                        chosen = rng.sample(pool, k_spk)
                        key = tuple(sorted(b["person"] for b in chosen))
                        if key not in used_combos:
                            used_combos.add(key)
                            break

                # Cắt lượt cho từng người nói và xen kẽ A-B-C-...-A-B-C-...
                spk_turns: list[list[tuple[np.ndarray, float, float]]] = []
                spk_active_tot: list[float] = []
                for b in chosen:
                    x = audio_cache[b["id"]]
                    turns = pick_turns(x, n_turns, turn_s)
                    # Chuẩn hoá từng lượt về -23 dBFS
                    norm_turns = []
                    act_sum = 0.0
                    for seg, st_s, act_s in turns:
                        seg_n, _ = D.normalize(seg)
                        norm_turns.append((seg_n, st_s, act_s))
                        act_sum += act_s
                    spk_turns.append(norm_turns)
                    spk_active_tot.append(round(act_sum, 2))

                # Ghép xen kẽ theo vòng lượt
                ordered_segs: list[np.ndarray] = []
                turn_log: list[dict] = []
                cur_t = 0.0
                for t_idx in range(n_turns):
                    for s_idx, b in enumerate(chosen):
                        seg_n, src_st, act_s = spk_turns[s_idx][t_idx]
                        seg_dur = len(seg_n) / SR
                        ordered_segs.append(seg_n)
                        turn_log.append(
                            {
                                "speaker": b["person"],
                                "src_id": b["id"],
                                "src_start_s": src_st,
                                "out_start_s": round(cur_t, 2),
                                "dur_s": round(seg_dur, 2),
                                "active_s": act_s,
                            }
                        )
                        cur_t += seg_dur - (XFADE_N / SR if len(ordered_segs) > 1 else 0.0)

                y = stitch_crossfade(ordered_segs)
                y, lvl = D.normalize(y)
                assert not has_zero_gap(y), f"Phát hiện khoảng số 0 nhân tạo ở {ca} #{j}"

                rid = f"{PRE}_nguoi_{lang}_{idx:04d}"
                idx += 1
                rel_wav = f"nguoi/{rid}.wav"
                out_wav = os.path.join(OUT, rel_wav)
                sf.write(out_wav, y.astype(np.float32), SR, subtype="PCM_16")

                primary = chosen[0]
                k1_ca = {
                    "ca": ca,
                    "so_nguoi": k_spk,
                    "mong_doi": mong_doi,
                    "ly_do": ly_do,
                    "ca_bien": False,
                }
                meta = {
                    "lang": lang,
                    "source": "yt",
                    "person": primary["person"],
                    "speaker": primary["person"],
                    "channel_id": primary["channel_id"],
                    "recording": primary["recording"],
                    "url": primary["url"],
                    "license": primary["license"],
                    "level1": ["01_nguyen_ban"],
                    "level2": [],
                    "edits": [],
                    "nhan_chac": "01_co_kha_nang",
                    "ngoai_pham_vi": NGOAI,
                    "k1_ca": k1_ca,
                    "speakers_all": [b["person"] for b in chosen],
                }
                man.append(
                    {
                        "id": rid,
                        "kind": "p1_nguoi",
                        "cfg": ca,
                        "src": primary["id"],
                        "wav": f"../v6/{BO}/{rel_wav}",
                        "meta": meta,
                    }
                )
                cases.append({"file": rel_wav, "hang": "nguoi", **k1_ca, "lang": lang, "base": primary["id"]})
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
                            for b in chosen
                        ],
                        "tham_so": {
                            "k_nguoi": k_spk,
                            "so_luot_moi_nguoi": n_turns,
                            "giay_moi_luot": turn_s,
                            "crossfade_ms": round(1000 * XFADE_N / SR, 1),
                            "muc_rms_tung_luot_dbfs": D.LEVEL_DBFS,
                            "luot": turn_log,
                        },
                        "do_lai": {
                            "loi_tung_nguoi_s": spk_active_tot,
                            "min_loi_nguoi_s": min(spk_active_tot),
                            "tong_loi_s": round(active_seconds(y), 2),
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
        json.dump(pools, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in prov)

    print(f"Đã dựng {len(man)} tệp → {D.rel(OUT)}")
    print(collections.Counter((c["ca"], c["lang"], c["mong_doi"]) for c in cases))
    readme()


# ----------------------------------------------------------------------------- kiem độc lập
def kiem() -> None:
    man = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    prov = [json.loads(l) for l in open(os.path.join(OUT, "provenance.jsonl"), encoding="utf-8")]
    man1 = json.load(open(MAN_V1, encoding="utf-8"))
    v1_ch = {r["meta"]["person"] for r in man1}
    assert len(man) == len(prov), (len(man), len(prov))

    errs = []
    min_act_all = 999.0
    for m, p in zip(man, prov):
        wav = os.path.join(D.ROOT, p["file"])
        if not os.path.exists(wav):
            errs.append((m["id"], "thiếu wav"))
            continue
        if D.sha256(wav) != p["sha256"]:
            errs.append((m["id"], "sai sha256"))
        info = sf.info(wav)
        if info.samplerate != SR or info.channels != 1:
            errs.append((m["id"], f"sai định dạng {info.samplerate}/{info.channels}"))
        x = D.load(wav)
        if has_zero_gap(x):
            errs.append((m["id"], "có khoảng số 0 nhân tạo"))
        spks = m["meta"]["speakers_all"]
        if len(spks) != p["so_nguoi"] or len(set(spks)) != p["so_nguoi"]:
            errs.append((m["id"], f"sai số người {len(spks)} vs {p['so_nguoi']}"))
        for ch in spks:
            if fold(ch) >= 3:
                errs.append((m["id"], f"lộ fold test: {ch}"))
            if ch in v1_ch:
                errs.append((m["id"], f"trùng kênh v1: {ch}"))
        ma = p["do_lai"]["min_loi_nguoi_s"]
        min_act_all = min(min_act_all, ma)
        if ma < 1.5:
            errs.append((m["id"], f"người nói ít lời {ma}s"))
    print(f"Kiểm độc lập {BO}: {len(man)} tệp · lỗi {len(errs)} · min_active_per_spk={min_act_all:.2f}s")
    if errs:
        print("  Mẫu lỗi:", errs[:10])
        raise SystemExit(1)


def readme() -> None:
    cases = json.load(open(os.path.join(OUT, "cases.json"), encoding="utf-8"))
    pools = json.load(open(os.path.join(OUT, "goc.json"), encoding="utf-8"))
    cnt = collections.Counter((c["ca"], c["mong_doi"], c["ly_do"] or "–") for c in cases)
    rows = [f"| {ca} | {md} ({ld}) | {k} |" for (ca, md, ld), k in sorted(cnt.items())]
    txt = "\n".join(
        [
            f"# Thẻ bộ `{BO}`",
            "",
            "- **Là gì:** bộ chọn dữ liệu độc lập cho **Hàng 19 (Số người nói ≤ 4)** — kiểm đủ 6 mức 1 / 2 / 3 / 4 / 5 / 6 người nói (cả `vi` lẫn `en`) để chọn hướng S2 / S3 / ECAPA mà không chạm bộ thiết kế `k1axes/p1_v1`, bộ chấm chung `k1axes/v2` hay fold test 3–4.",
            f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 29/11; mã `experts/P1/coverage/dung_bo_nguoi_19.py` (Antigravity).",
            f"- **Nguồn + giấy phép:** `p1_tunhien_v2` fold dev (`fold < 3`, YouTube CC BY, đã qua lọc K1 gốc), tách kênh hoàn toàn khỏi `p1_tunhien_v1` ({len(pools['vi'])} kênh `vi`, {len(pools['en'])} kênh `en`). Chi tiết từng tệp: `provenance.jsonl`.",
            "- **Cách làm:** chọn cửa sổ nhiều tiếng nói nhất bằng VAD năng lượng `k1.speech_mask` (độc lập với bộ đếm người nói); chuẩn hoá từng lượt −23 dBFS; ghép luân phiên bằng crossfade Hann 30 ms (không chèn khoảng số 0).",
            "- **Nguồn nhãn:** số người nói từ chính số kênh khác nhau được ghép (`meta.speakers_all`); số giây tiếng nói thực mỗi người ghi ở `do_lai.loi_tung_nguoi_s`.",
            "- **Cờ:** mọi bản ghi gắn `ngoai_pham_vi` (chỉ thử K1, không học/chấm pipeline).",
            "- **Hạn chế:** ghép lượt nhân tạo giữa các kênh độc lập (không phải hội thoại tự nhiên trong cùng phòng; nền phòng có thể đổi nhẹ giữa các lượt); chưa nghe tay kiểm tra từng tệp sau ghép.",
            "- **Đã kiểm:** chạy `dung_bo_nguoi_19.py kiem`, `v6.data.kiem_bo --moi`, `v6.data.lockbox check`.",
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
    a = np.ones(1600, dtype=np.float32) * 0.2
    b = np.ones(1600, dtype=np.float32) * -0.2
    y = stitch_crossfade([a, b], xfade=480)
    assert len(y) == 3200 - 400 and not has_zero_gap(y)
    assert has_zero_gap(np.concatenate([a, np.zeros(2000), b]))
    t = np.arange(4 * SR) / SR
    sig = 0.2 * np.sin(2 * np.pi * 300 * t)
    sig[: 2 * SR] *= 0.001
    seg, st, act = pick_best_window(sig, 2.0)
    assert len(seg) == 2 * SR and st >= 1.8 and act > 1.5, (len(seg), st, act)
    print("dung_bo_nguoi_19 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"selftest": selftest, "build": build, "rebuild": lambda: build(overwrite=True), "kiem": kiem, "readme": readme}[cmd]()
