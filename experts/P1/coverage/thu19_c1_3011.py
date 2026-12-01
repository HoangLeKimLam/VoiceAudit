# -*- coding: utf-8 -*-
"""Hàng 19 (NHAT_KY 2.59): pyannote/speaker-diarization-community-1 (CC BY 4.0; pyannote.audio 4.1.1, VBx) ZERO-SHOT trên p1_nguoi_v1.
Chạy trong D:\\venv_pa4 (riêng; không đụng venv khác). GPU, TF32 tắt. Luật chốt trước khi chạy:
  - pipeline nguyên bản, không chỉnh tham số; số người = số nhãn trong `speaker_diarization`; 0 → 1;
  - tệp K1 chặn vì lý do khác (lấy từ q3011_sw19_wes_1.5.pkl, cùng lượt K1) tính sai, như các ứng viên khác;
  - báo kèm (không chọn): chỉ đếm người có ≥ 1 s lời.
  D:/venv_pa4/Scripts/python.exe experts/P1/coverage/thu19_c1_3011.py   → .tmp_v6/results/q3011_c1_19.jsonl + in bảng
"""
from __future__ import annotations

import collections
import json
import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D = os.path.join(ROOT, "data_labels", "v6", "p1_nguoi_v1")
RES = os.path.join(ROOT, ".tmp_v6", "results")
OUT = os.path.join(RES, "q3011_c1_19.jsonl")


def quyet(n: int) -> str:
    return "accept" if n <= 1 else "canh_bao" if n <= 4 else "04"


def main() -> None:
    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1").to(torch.device("cuda"))
    khac = {r["file"]: bool(r["khac"]) for r in pickle.load(open(os.path.join(RES, "q3011_sw19_wes_1.5.pkl"), "rb"))}
    cases = json.load(open(os.path.join(D, "cases.json"), encoding="utf-8"))
    xong = {json.loads(x)["file"] for x in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
    with open(OUT, "a", encoding="utf-8") as fo:
        for i, c in enumerate(cases):
            if c["file"] in xong:
                continue
            y, sr = sf.read(os.path.join(D, c["file"]), dtype="float32", always_2d=True)
            assert sr == 16000, (c["file"], sr)
            out = p({"waveform": torch.from_numpy(y.mean(1))[None], "sample_rate": sr})
            dz = out.speaker_diarization
            dur = {str(s): round(float(dz.label_duration(s)), 2) for s in dz.labels()}
            fo.write(json.dumps({"file": c["file"], "ca": c["ca"], "so_nguoi": c["so_nguoi"], "mong_doi": c["mong_doi"],
                                 "khac": khac[c["file"]], "n": len(dur), "giay": dur}, ensure_ascii=False) + "\n")
            fo.flush()
            if i % 25 == 0:
                print(i, len(cases), c["file"], len(dur), flush=True)
    tom()


def tom() -> None:
    rows = [json.loads(x) for x in open(OUT, encoding="utf-8")]
    for ten, dem in (("thô (chọn)", lambda r: max(1, r["n"])), ("≥ 1 s (kèm)", lambda r: max(1, sum(v >= 1 for v in r["giay"].values())))):
        dung, pb = collections.Counter(), collections.defaultdict(collections.Counter)
        for r in rows:
            n = dem(r)
            pb[r["so_nguoi"]][n] += 1
            dung[r["ca"]] += (not r["khac"]) and quyet(n) == r["mong_doi"]
        print(f"## community-1 {ten}: {sum(dung.values())}/{len(rows)}", dict(sorted(dung.items())))
        for k in sorted(pb):
            print(f"   {k} người → đếm {dict(sorted(pb[k].items()))}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    tom() if sys.argv[1:] == ["tom"] else main()
