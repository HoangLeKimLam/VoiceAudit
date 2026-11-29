"""Chọn nguồn mới cho p1_dieukien_v5 theo luật chốt NHAT_KY 2.38b (Huấn duyệt tải 27/11, duyệt chép 7,2 GB sang D: 27/11).
  ds   : viết danh sách tệp cần giải nén (FSD50K eval: CC0/CC BY, không nhãn giọng / TV; nhạc ≥ 10 s, ồn ≥ 1 s · BUT ReverbDB: RIR v00 + silence v00)
  kiem : sau khi giải nén: đếm tệp, đối chiếu danh sách, ghi NGUON.md + chon.csv (giấy phép, người tải lên để ghi công)

  .venv/Scripts/python.exe experts/P1/build_cond/chon_nguon_v5.py ds | kiem
"""
from __future__ import annotations

import csv
import json
import os
import sys

NGUON = r"F:\p1_nguon_v5"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DICH = {"fsd": os.path.join(ROOT, "data", "p1_raw", "fsd50k_v5"), "but": os.path.join(ROOT, "data", "p1_raw", "but_reverbdb_v5")}
OK = ("publicdomain/zero", "licenses/by/")
GIONG = ("Human_voice", "Speech", "Singing", "Shout", "Whispering", "Screaming", "Laughter", "Chatter", "Conversation", "Crowd", "Cheering",
         "Child_speech", "Male_speech", "Female_speech", "Giggle", "Chuckle", "Crying", "Sigh", "Yell", "Human_group_actions", "Breathing",
         "Cough", "Sneeze", "Burping", "Television", "Radio")
MIN_S = {"nhac": 10.0, "on": 1.0}


def fsd_chon() -> list[dict]:
    m = os.path.join(NGUON, "fsd50k", "meta")
    info = json.load(open(os.path.join(m, "FSD50K.metadata", "eval_clips_info_FSD50K.json"), encoding="utf-8"))
    sz = dict(ln.split() for ln in open(os.path.join(NGUON, "fsd50k", "kich_thuoc.txt"), encoding="utf-8"))
    out = []
    for r in csv.DictReader(open(os.path.join(m, "FSD50K.ground_truth", "eval.csv"), encoding="utf-8")):
        L, lic = r["labels"].split(","), info[r["fname"]]["license"]
        if not any(o in lic for o in OK) or any(g in L for g in GIONG):
            continue
        nhom = "nhac" if ("Music" in L or "Musical_instrument" in L) else "on"
        if (int(sz[r["fname"]]) - 44) / (44100 * 2) < MIN_S[nhom]:       # ponytail: thời lượng ước từ cỡ tệp PCM16 44,1 kHz mono; `kiem` đo lại bằng soundfile
            continue
        out.append({"fname": r["fname"], "nhom": nhom, "license": lic, "uploader": info[r["fname"]]["uploader"], "labels": r["labels"]})
    return out


def but_chon() -> list[str]:
    ds = [ln.strip() for ln in open(os.path.join(NGUON, "but_reverbdb", "danh_sach.txt"), encoding="utf-8")]
    return [p for p in ds if (p.endswith("/RIR/IR_sweep_15s_45Hzto22kHz_FS16kHz.v00.wav") or p.endswith("/silence/silence_16kHz_60sec.v00.wav")
                              or p.endswith("mic_meta.txt") or p == "./read_me.txt")]


def ds() -> None:
    for d in DICH.values():
        if os.path.exists(d) and os.listdir(d):
            raise SystemExit(f"{d} không trống: không ghi đè")
    f = fsd_chon()
    open(os.path.join(NGUON, "fsd50k", "giai_nen.txt"), "w", encoding="utf-8").write("".join(f"FSD50K.eval_audio/{x['fname']}.wav\n" for x in f))
    b = but_chon()
    open(os.path.join(NGUON, "but_reverbdb", "giai_nen.txt"), "w", encoding="utf-8").write("".join(p + "\n" for p in b))
    print(f"FSD50K: {len(f)} ({sum(x['nhom'] == 'nhac' for x in f)} nhạc) · BUT: {len(b)} mục")


def kiem() -> None:
    import soundfile as sf
    f = fsd_chon()
    d = os.path.join(DICH["fsd"], "FSD50K.eval_audio")
    thieu = [x["fname"] for x in f if not os.path.exists(os.path.join(d, x["fname"] + ".wav"))]
    ngan = [x["fname"] for x in f if sf.info(os.path.join(d, x["fname"] + ".wav")).duration < MIN_S[x["nhom"]]] if not thieu else []
    with open(os.path.join(DICH["fsd"], "chon.csv"), "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=list(f[0]))
        w.writeheader()
        w.writerows(f)
    b = but_chon()
    tb = [p for p in b if not os.path.exists(os.path.join(DICH["but"], p))]
    print(f"FSD50K thiếu {len(thieu)} · ngắn hơn luật {len(ngan)} {ngan[:5]} · BUT thiếu {len(tb)}")
    assert not thieu and not tb, "giải nén thiếu tệp"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"ds": ds, "kiem": kiem}[sys.argv[1]]()
