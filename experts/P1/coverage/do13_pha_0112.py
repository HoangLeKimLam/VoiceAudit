# -*- coding: utf-8 -*-
"""Hàng 13: «một pha ồn có đủ để loại?» (luật chốt trước: NHAT_KY_P1 2.106). Brouhaha theo khung, chỉ để trả lời câu hỏi định nghĩa.

  D:/venv_gpu/Scripts/python.exe -I experts/P1/coverage/do13_pha_0112.py do     → .tmp_v6/results/do13_pha_0112.jsonl (chạy tiếp được)
  .venv/Scripts/python.exe experts/P1/coverage/do13_pha_0112.py bang              → .tmp_v6/results/DO13_PHA_0112.md
  .venv/Scripts/python.exe experts/P1/coverage/do13_pha_0112.py selftest
"""
from __future__ import annotations

import collections
import json
import os
import sys
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import do15_doclap_0112 as D  # noqa: E402

V4 = os.path.join(D.ROOT, "data_labels", "v6", "p1_dieukien_v4")
OUT = os.path.join(D.R, "do13_pha_0112.jsonl")
XS, NGUONG, CUA_S, CAT_S = (0.5, 1.0, 2.0, 3.0), 10.0, 1.0, 0.5


def pha(d: np.ndarray, step: float) -> dict:
    """d: (khung, 3) vad / snr / c50 của Brouhaha → bh (trung vị SNR khung lời) và L_max (giây lời của pha ồn dài nhất)."""
    from scipy.ndimage import median_filter
    sp = np.where(d[:, 0] > 0.5)[0]
    if len(sp) == 0:
        return {"bh": None, "L_max": 0.0, "loi_s": 0.0}
    s = d[sp, 1]
    z = median_filter(s, size=max(1, round(CUA_S / step)), mode="nearest")
    cat = np.r_[False, np.diff(sp) * step > CAT_S]
    best = cur = 0
    for on, c in zip(z < NGUONG, cat):
        cur = (0 if c else cur) + 1 if on else 0
        best = max(best, cur)
    return {"bh": round(float(np.median(s)), 2), "L_max": round(best * step, 2), "loi_s": round(len(sp) * step, 2)}


def ds() -> list:
    """[(bo, file, nhan)]; nhan ∈ that | duong | am_cb | am_goc."""
    that = [("that", f, "that") for f, r in sorted(D.doc("k1moi").items()) if r["mong_doi"] == "accept"]
    cases = json.load(open(os.path.join(V4, "cases.json"), encoding="utf-8"))
    v4 = []
    for c in cases:
        if zlib.crc32(c["base"].encode()) % 5 >= 3 or not (c["ca"].startswith("snr_") or c["ca"] == "goc"):
            continue
        nhan = "am_goc" if c["ca"] == "goc" else {"04": "duong", "canh_bao": "am_cb", "accept": "am_nhan"}.get(c["mong_doi"])
        if nhan is None:
            raise SystemExit(f"{c['file']}: mong_doi lạ {c['mong_doi']}")
        v4.append(("v4", c["file"], nhan))
    return that + v4


def doc_v4(f: str):
    import soundfile as sf
    y, sr = sf.read(os.path.join(V4, f), dtype="float32", always_2d=True)
    if sr != D.SR:
        raise SystemExit(f"{f}: sr={sr}")
    return y.mean(1).astype(np.float32)


def do() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("không thấy cuda")
    torch.backends.cuda.matmul.allow_tf32 = False             # P1_QUY_TRINH §6
    torch.backends.cudnn.allow_tf32 = False
    from pyannote.audio import Inference, Model
    from pyannote.audio.core.model import Introspection
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion, Specifications, Problem, Resolution, Introspection])
    bh = Inference(Model.from_pretrained("pyannote/brouhaha"), device=torch.device("cuda"))
    xong = {(r["bo"], r["file"]) for r in map(json.loads, open(OUT, encoding="utf-8"))} if os.path.exists(OUT) else set()
    todo = [x for x in ds() if x[:2] not in xong]
    print(f"{len(todo)} tệp cần đo", flush=True)
    with open(OUT, "a", encoding="utf-8") as fh:
        for i, (bo, f, nhan) in enumerate(todo):
            y = D.doc_wav(f) if bo == "that" else doc_v4(f)
            o = bh({"waveform": torch.from_numpy(y[None]), "sample_rate": D.SR})
            r = {"bo": bo, "file": f, "nhan": nhan, "thiet_bi": "cuda", "dur_s": round(len(y) / D.SR, 2),
                 **pha(np.asarray(o.data), o.sliding_window.step)}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(todo)}", flush=True)
    print("xong", OUT, flush=True)


def bang() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(l) for l in open(OUT, encoding="utf-8")]
    need = {x[:2] for x in ds()}
    have = {(r["bo"], r["file"]) for r in rows}
    if need - have:
        raise SystemExit(f"thiếu {len(need - have)} tệp, chạy lại «do»")
    that = [r for r in rows if r["bo"] == "that"]
    v4 = [r for r in rows if r["bo"] == "v4"]
    cases = {c["file"]: c for c in json.load(open(os.path.join(V4, "cases.json"), encoding="utf-8"))}
    cu = {r["file"]: r.get("snr_bh_db") for r in map(json.loads, open(os.path.join(V4, "_kiem", "dieu_kien.jsonl"), encoding="utf-8"))}
    lech = [abs(r["bh"] - cu[r["file"]]) for r in v4 if r["bh"] is not None and cu.get(r["file"]) is not None]
    ok_bh = lambda r: r["bh"] is not None and r["bh"] >= NGUONG
    L = ["# Hàng 13: «một pha ồn có đủ để loại?» (luật 2.106; Brouhaha theo khung, GPU; dev)", "",
         f"- Đối chiếu `bh` với số cũ v4 (`_kiem/dieu_kien.jsonl`): {len(lech)} tệp, lệch trung vị {np.median(lech):.2f} dB, lớn nhất {max(lech):.2f} dB.",
         f"- Tệp thật dev accept: {len(that)} (vi {sum(r['file'].startswith('vi/') for r in that)}, en {sum(r['file'].startswith('en/') for r in that)}); "
         f"luật toàn tệp `bh < 10` đã chặn {sum(not ok_bh(r) for r in that)}.", "",
         "## (a) Tệp thật dev", "",
         "| X (s) | `L_max ≥ X` (cách nhóm) | **chặn thêm** (`bh ≥ 10`), đếm nghiêm | vi | en | ≤ 2 %? |", "|---|---|---|---|---|---|"]
    chon = None
    for x in XS:
        p = [r for r in that if r["L_max"] >= x]
        them = [r for r in p if ok_bh(r)]
        vi = [r for r in that if r["file"].startswith("vi/")]
        en = [r for r in that if r["file"].startswith("en/")]
        ok = len(them) <= 0.02 * len(that)
        chon = x if ok and chon is None else chon
        L.append(f"| {x} | {D.wilson(len(p), len(that))} | {D.wilson(len(them), len(that))} | "
                 f"{D.wilson(sum(r in them for r in vi), len(vi))} | {D.wilson(sum(r in them for r in en), len(en))} | {'có' if ok else 'không'} |")
    L += ["", "## (b) p1_dieukien_v4 dev (ca `snr_*` và `goc`)", "",
          "| X (s) | bắt dương gộp (04) | chặn oan: cảnh báo 10–15 dB | chặn oan: `snr_*` ≥ 15 dB | chặn oan: gốc | bắt theo loại ồn (04) | chặn oan cảnh báo theo loại |",
          "|---|---|---|---|---|---|---|"]
    loai = lambda r: cases[r["file"]]["ca"].split(".")[0]

    def theo(rs: list, bat) -> str:
        t = collections.defaultdict(lambda: [0, 0])
        for r in rs:
            t[loai(r)][0] += bat(r)
            t[loai(r)][1] += 1
        return ", ".join(f"{k[4:]} {a}/{n}" for k, (a, n) in sorted(t.items()))

    nh = {k: [r for r in v4 if r["nhan"] == k] for k in ("duong", "am_cb", "am_nhan", "am_goc")}
    for x in XS:
        bat = lambda r: r["L_max"] >= x
        L.append(f"| {x} | " + " | ".join(D.wilson(sum(map(bat, nh[k])), len(nh[k])) for k in nh)
                 + f" | {theo(nh['duong'], bat)} | {theo(nh['am_cb'], bat)} |")
    d = [r for r in v4 if r["nhan"] == "duong"]
    L += ["", f"- Tham chiếu luật toàn tệp `bh < 10` trên v4 dev: bắt {D.wilson(sum(not ok_bh(r) for r in d), len(d))}.", "",
          "## Kết luận theo luật 2.106", "",
          f"- **X chọn: {chon} s**" if chon is not None else "- **Không X nào đạt chặn thêm ≤ 2 %** → một pha ồn không đủ để loại; chỉ nên cảnh báo."]
    out = os.path.join(D.R, "DO13_PHA_0112.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    step = 0.1
    d = np.zeros((60, 3))
    d[:, 0], d[:, 1] = 1.0, 20.0
    d[20:40, 1] = 0.0                                           # 2 s ồn giữa lời
    r = pha(d, step)
    assert r["bh"] == 20.0 and abs(r["L_max"] - 2.0) < 0.25, r
    d2 = d.copy()
    d2[29:31, 0] = 0.0                                          # nghỉ 0,2 s ≤ 0,5 s: không cắt pha
    assert abs(pha(d2, step)["L_max"] - 1.8) < 0.25, pha(d2, step)
    d3 = d.copy()
    d3[25:35, 0] = 0.0                                          # nghỉ 1 s > 0,5 s: cắt thành hai pha
    assert pha(d3, step)["L_max"] < 0.8, pha(d3, step)
    assert pha(np.zeros((10, 3)), step)["bh"] is None
    x = ds()
    assert len({t[:2] for t in x}) == len(x), "trùng tệp"
    print("selftest ok", collections.Counter(t[2] for t in x))


if __name__ == "__main__":
    {"do": do, "bang": bang, "selftest": selftest}[sys.argv[1]]()
