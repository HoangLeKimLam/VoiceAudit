# -*- coding: utf-8 -*-
"""Hàng 20 · hướng A (Huấn chọn 12/12): đo độc lập xem ĐOẠN NGUỒN của hỗn hợp nói chồng có sẵn giọng thứ hai không. NHAT_KY_P1 2.179.

Vì sao: nhãn tỉ lệ chồng = |A∧B| / |A∨B| trên mặt nạ VAD năng lượng giả định mỗi nguồn chỉ một người. Nếu nguồn A đã có người thứ hai
(đáp «ừm», cười, giọng nền, chồng sẵn), nhãn thấp hơn thật → đầu dò bị tính «cảnh báo oan» dù đúng. Cảnh báo oan dev vòng 2 dồn vào
3 cặp chung kênh (2.178) — nhưng luật dưới áp cho MỌI nguồn, không chỉ kênh nghi.

LUẬT CHỐT TRƯỚC (viết trước khi đo bất cứ nguồn nào):
  * Nguồn được đo: mọi đoạn nguồn 12 s của dev mới noichong_ft_v2/dev (37 kênh) và của p1_noichong_v4 (_nguon, 80 kênh). Đo nguồn v4
    là kiểm nhãn, KHÔNG chạy đầu dò trên v4.
  * Phép đo 1 — seg-3.0 (vaudit.k1x._seg, ONNX; khác phương pháp với VAD năng lượng và với đầu dò XLS-R): hai cửa sổ 10 s (bắt đầu 0 s
    và 2 s). Lớp powerset 0 = lặng, 1-3 = một người cục bộ, 4-6 = hai người. Cờ seg = (người cục bộ hoạt động nhiều thứ hai ≥ 1,0 s ở
    một cửa sổ bất kỳ) HOẶC (khung chồng / khung lời gộp hai cửa sổ ≥ 5 %).
  * Phép đo 2 — Gemini nghe mù sơ bộ MỌI nguồn (không chỉ nguồn bị cờ), hai gói A / B (mỗi gói một phiên Gemini mới), xáo seed 1212, trộn
    đối chứng: 8 dương (hỗn hợp học noichong_ft_v2/train hai kênh khác nhau, đo chồng 15-40 %, cắt 12 s từ trước lúc B vào 2 s) và
    8 âm (FLEURS ≥ 12 s, một người đọc; 4 vi + 4 en); mỗi gói 4 dương + 4 âm (2 vi + 2 en). Mọi khúc đúng 12 s, RMS −23 dBFS.
    Cờ Gemini = so_nguoi_chinh ≥ 2 HOẶC so_giong_xen ≥ 1 HOẶC co_giong_nen HOẶC noi_chong.
    Gói nào Gemini bỏ sót > 1/4 đối chứng dương hoặc cờ > 1/4 đối chứng âm → gói đó không dùng.
  * Xác nhận: Huấn nghe tay các nguồn bị cờ seg HOẶC Gemini (kèm vài đối chứng). «Nguồn có giọng thứ hai» = Huấn xác nhận.
    Chưa có Huấn nghe thì báo tạm «seg VÀ Gemini» và ghi rõ là sơ bộ.
  * Cách đếm P1: hỗn hợp có nguồn A hoặc B «có giọng thứ hai» = ca biên, bỏ khỏi cổng. Cách đếm nhóm: giữ mọi tệp. Báo CẢ HAI.
    Trên dev: chọn lại (cứng / mềm, t) theo cách đếm P1 bằng đúng khoá 2.175; qua cổng dev (P1) VÀ v2 → đường CPU int8 → hỏi Huấn mở v4.
    v4 đếm theo cùng luật, với danh sách nguồn v4 chốt TRƯỚC khi mở.
Lệnh: .venv/Scripts/python.exe experts/P1/coverage/nguon20_1212.py selftest | seg | goi
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond"), os.path.join(HERE, "..", "..", "..")]
import ovft_data_1212 as OD  # noqa: E402  (đặt O.SRC_BO = p1_tunhien_v1)

O, D = OD.O, OD.O.D
SR, NC = 16000, 12 * 16000
RES = os.path.join(O.ROOT, ".tmp_v6", "results", "hang20_1212")
GEM = "F:/CODING/Voiceaudit_ai002/gemini"
TEN = "nghe20_1212"
SEED = 1212
MIN_S2, MIN_OV = 1.0, 0.05
FR_S = 10.0 / 589
SPK = {1: (0,), 2: (1,), 3: (2,), 4: (0, 1), 5: (0, 2), 6: (1, 2)}


def nguon() -> list[dict]:
    """[{bo, kenh, lang, y}] — dev mới (theo manifest_dev, mỗi kênh một đoạn) + v4 (_nguon)."""
    out, seen = [], set()
    for m in json.load(open(os.path.join(O.OUT_TR, "manifest_dev.json"), encoding="utf-8")):
        for k in ("a", "b"):
            ch, s = m[f"kenh_{k}"], m[f"nguon_{k}"]
            if ch not in seen:
                seen.add(ch)
                out.append({"bo": "dev", "kenh": ch, "lang": m["lang"], "y": O.doc_nguon({"file": s["file"]}, mau=s["bat_dau_mau"])[0]})
    for g in json.load(open(os.path.join(O.OUT_TEST, "goc.json"), encoding="utf-8")):
        out.append({"bo": "v4", "kenh": g["channel_id"], "lang": g["lang"], "y": D.load(g["wav"])})
    return out


def do_seg(cls: np.ndarray) -> dict:
    """cls (cửa sổ, khung) lớp powerset → giây người cục bộ thứ hai (max theo cửa sổ) và tỉ lệ chồng gộp."""
    s2 = max(sorted((np.isin(c, [p for p, v in SPK.items() if k in v]).sum() for k in range(3)), reverse=True)[1] for c in cls) * FR_S
    ov = float((cls >= 4).sum() / max(1, (cls > 0).sum()))
    return {"s2_s": round(float(s2), 2), "chong": round(ov, 3), "co": bool(s2 >= MIN_S2 or ov >= MIN_OV)}


def seg() -> None:
    from vaudit import k1x
    sess = k1x._seg()
    out = []
    for e in nguon():
        y = np.pad(e["y"].astype(np.float32), (0, max(0, NC - len(e["y"]))))[:NC]
        x = np.stack([y[0:10 * SR], y[2 * SR:12 * SR]])[:, None, :]
        cls = sess.run(None, {sess.get_inputs()[0].name: x})[0].argmax(-1)
        out.append({"bo": e["bo"], "kenh": e["kenh"], "lang": e["lang"], **do_seg(cls)})
    json.dump(out, open(os.path.join(RES, "NGUON_SEG.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for b in ("dev", "v4"):
        v = [x for x in out if x["bo"] == b]
        print(f"{b}: {len(v)} nguồn · cờ seg {sum(x['co'] for x in v)} (s2 ≥ {MIN_S2:g} s: {sum(x['s2_s'] >= MIN_S2 for x in v)}, "
              f"chồng ≥ {100 * MIN_OV:g} %: {sum(x['chong'] >= MIN_OV for x in v)})")


def doi_chung() -> list[dict]:
    rng = random.Random(SEED)
    man = [m for m in json.load(open(os.path.join(O.OUT_TR, "manifest_train.json"), encoding="utf-8")) if 15 <= m["noi_chong_pct_do"] <= 40]
    duong = []
    for m in rng.sample(man, 8):
        y = D.load(os.path.join(O.OUT_TR, m["file"]))
        a = int(max(0.0, m["lech_b_s"] - 2) * SR)
        duong.append({"bo": "dc_duong", "kenh": m["id"], "lang": m["lang"], "y": y[a:a + NC]})
    D.MIN_BASE_S = 12.0
    am = [{"bo": "dc_am", "kenh": f"fleurs:{r['file']}", "lang": l[:2], "y": D.load(r["wav"])[:NC]}
          for l in ("vi_vn", "en_us") for r in D.fleurs_bases(l, 4, rng)]
    return duong + am


def goi() -> None:
    p_khoa = os.path.join(RES, "KHOA_NGHE20.json")
    if os.path.exists(p_khoa):
        raise SystemExit(f"Đã có {p_khoa}; không ghi đè")
    ds = [{**e, "y": np.pad(e["y"], (0, NC - len(e["y"])))} for e in nguon()]      # 7 nguồn < 12 s (kênh chỉ có tệp ngắn): đệm lặng cuối
    dc = doi_chung()
    assert all(len(e["y"]) == NC for e in ds + dc), "khúc không đủ 12 s"
    rng = random.Random(SEED)
    rng.shuffle(ds)
    goi_ = {"A": ds[: len(ds) // 2] + dc[0:4] + dc[8:10] + dc[12:14], "B": ds[len(ds) // 2:] + dc[4:8] + dc[10:12] + dc[14:16]}
    khoa = []
    for g, v in goi_.items():
        rng.shuffle(v)
        d = os.path.join(GEM, f"{TEN}{g}")
        os.makedirs(d)
        rows = []
        for i, e in enumerate(v, 1):
            p = os.path.join(d, f"{g.lower()}{i:03d}.wav")
            sf.write(p, D.normalize(e["y"])[0].astype(np.float32), SR, subtype="PCM_16")
            rows.append((i, f"gemini/{TEN}{g}/{g.lower()}{i:03d}.wav", 12.0))
            khoa.append({"goi": g, "stt": i, "bo": e["bo"], "kenh": e["kenh"], "lang": e["lang"]})
        with open(os.path.join(GEM, f"DS_NGHE20{g}_1212.csv"), "w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerows([("stt", "tep", "giay")] + rows)
        print(f"gói {g}: {len(v)} tệp ({sum(e['bo'].startswith('dc') for e in v)} đối chứng)")
    json.dump(khoa, open(p_khoa, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def selftest() -> None:
    c = np.zeros((2, 589), int)
    c[0, :300], c[0, 300:400] = 1, 2                 # người 2: 100 khung ≈ 1,7 s → cờ
    r = do_seg(c)
    assert r["co"] and abs(r["s2_s"] - 100 * FR_S) < 0.01 and r["chong"] == 0.0, r
    c[0, 300:400] = 1
    c[1, :20] = 4                                     # 20 khung chồng / 420 khung lời ≈ 4,8 % → chưa cờ; người 2 = 20 khung
    r = do_seg(c)
    assert not r["co"] and r["chong"] < MIN_OV, r
    print("nguon20_1212 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"selftest": selftest, "seg": seg, "goi": goi}[sys.argv[1]]()
