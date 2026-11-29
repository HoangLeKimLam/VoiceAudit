"""D (NHAT_KY 2.34, luật chốt trước): đo «lượng tiếng nói» bằng VAD pyannote segmentation 3.0 (onnx, như k1x.overlap_share).
  V0 = K1 hiện tại (kết quả tag 2611) · V1 = số giây V1 thay hẳn mặt nạ · V3 = khi sắp chặn: ctc ∪ (năng lượng ∩ AST) ∪ (năng lượng ∩ V1)
  (V3 chạy k1.check thật, bọc k1.ast_speech_frames → max(AST, V1); chỉ chạy trên tệp V0 chặn «quá ít tiếng nói» vì V3 chỉ gỡ chặn được).
Bộ: tệp thật p1_tunhien_v1 / v2 fold(base) ≤ 2 · T1.x k1axes/p1_v1 (ca phải 04 / phải nhận của hàng Lượng tiếng nói, Loại âm thanh).
Không sửa vaudit/k1.py. Ra .tmp_v6/results/thu_vad_2611.jsonl (không ghi đè) và THU_VAD_2611.md.

  .venv/Scripts/python.exe experts/P1/coverage/thu_vad.py selftest | run | tom
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experts", "P1", "build_cond"))
V6 = os.path.join(ROOT, "data_labels", "v6")
RES = os.path.join(ROOT, ".tmp_v6", "results")
OUT, MD = os.path.join(RES, "thu_vad_2611.jsonl"), os.path.join(RES, "THU_VAD_2611.md")
SR, STEP = 16000, 10 / 589                     # pyannote seg 3.0: 589 khung / cửa sổ 10 s
IT = "quá ít tiếng nói"
T1_04 = ("tinhieu.tiengnoi_1.4s", "tinhieu.tiengnoi_15pct", "tinhieu.tiengnoi_20pct", "loai.chi_tieng_on", "loai.am_thuan")
T1_OK = ("tinhieu.tiengnoi_3.0s", "tinhieu.tiengnoi_40pct", "tinhieu.tiengnoi_50pct")


def v1_frames(y: np.ndarray) -> np.ndarray:
    """Khung (STEP s) có lời theo pyannote seg 3.0: lớp powerset > 0. Cắt cửa sổ như k1x.overlap_share."""
    from vaudit import k1x
    sess = k1x._seg()
    W, n = 10 * SR, len(y)
    pad = (-n) % W
    x = np.pad(y.astype(np.float32), (0, pad)).reshape(-1, 1, W)
    cls = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 4]})[0].argmax(-1).ravel() for i in range(0, len(x), 4)])
    return cls[:int(n / W * 589) + 1] > 0


def to_grid(v: np.ndarray, n: int, win: float = 0.03) -> np.ndarray:
    """Khung STEP → khung `win` của K1, lấy theo tâm khung."""
    idx = np.minimum(((np.arange(n) + 0.5) * win / STEP).astype(int), max(len(v) - 1, 0))
    return v[idx] if len(v) else np.zeros(n, bool)


def chan_it(s: float, dur: float) -> bool:
    return s < 2 or s < 0.3 * dur


def ds() -> list:
    from cham_dieu_kien import fold
    out = []
    for bo in ("p1_tunhien_v1", "p1_tunhien_v2"):
        d = os.path.join(V6, bo)
        k = {r["file"]: r for r in map(json.loads, open(os.path.join(d, "_kiem", "k1_ket_qua_2611.jsonl"), encoding="utf-8"))}
        for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8")):
            if fold(c["base"]) <= 2 and c["file"] in k:
                r = k[c["file"]]
                out.append({"nhom": bo[-2:], "file": c["file"], "path": os.path.join(d, c["file"]), "lang": c["file"][:2],
                            "phai": "nhan", "v0": r["decision"], "v0_ly": r["reasons"]})
    for r in json.load(open(os.path.join(RES, "k1_axes_p1_v1_c4.json"), encoding="utf-8")):
        if r["ca"] in T1_04 + T1_OK:
            out.append({"nhom": "t1", "ca": r["ca"], "file": r["file"], "path": os.path.join(V6, "k1axes", "p1_v1", r["file"]), "lang": r["lang"],
                        "phai": "04" if r["ca"] in T1_04 else "nhan", "v0": r["decision"], "v0_ly": r["reasons"]})
    return out


def run() -> None:
    if os.path.exists(OUT):
        raise SystemExit(f"Đã có {OUT}; không ghi đè")
    from vaudit import k1
    if os.environ.get("K1_GPU") == "1":               # D:\venv_k1gpu: mô hình K1 lên GPU (k1_gpu.py); số đo phải so lại CPU trước khi sửa k1.py
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import k1_gpu
        k1_gpu.bat()
    assert hasattr(k1, "AST_SPEECH_THR"), "k1.py trên đĩa không phải bản P1 (thiếu hợp AST): chờ e2e k1goc khôi phục"
    goc = k1.ast_speech_frames

    def ast_v1(y, n, win=0.03):
        return np.maximum(goc(y, n, win), to_grid(v1_frames(y), n, win).astype(float))
    rows = []
    for i, e in enumerate(ds()):
        y = k1.decode(e["path"], 1)[:, 0]
        v = v1_frames(y)
        o = {k: e[k] for k in e if k != "path"}
        o.update(dur=round(len(y) / SR, 2), v1_s=round(float(v.sum() * STEP), 2))
        if e["v0"] == "04" and any(IT in x for x in e["v0_ly"]):
            k1.ast_speech_frames = ast_v1
            try:
                r = k1.check(e["path"], extended=False, events=None)
            finally:
                k1.ast_speech_frames = goc
            o.update(v3=r["decision"], v3_ly=r["reasons"], v3_s=max(m.get("tieng_noi_s", 0) for m in r["measures"].get("kenh", [{}])))
        rows.append(o)
        print(i + 1, o["nhom"], o["file"], o["v0"], o["v1_s"], o.get("v3"), flush=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def quyet(o: dict) -> dict:
    """Quyết định 04 hay không của từng ứng viên."""
    khac = [x for x in o["v0_ly"] if IT not in x]
    return {"V0": o["v0"] == "04", "V1": bool(khac) or chan_it(o["v1_s"], o["dur"]), "V3": o.get("v3", o["v0"]) == "04"}


def tom() -> None:
    from cham_dieu_kien import pct
    R = [json.loads(x) for x in open(OUT, encoding="utf-8")]
    Q = [(o, quyet(o)) for o in R]
    UV = ("V0", "V1", "V3")
    that = [(o, q) for o, q in Q if o["nhom"] != "t1"]
    L = ["# D: đo lượng tiếng nói bằng VAD pyannote (NHAT_KY 2.34) — chỉ dev", "",
         f"## Tệp thật dev ({len(that)} tệp, p1_tunhien_v1 / v2 fold 0–2; đáp án nhận)", "",
         "| ứng viên | 04 mọi lý do (cách nhóm) | 04 «quá ít tiếng nói» | vi | en |", "|---|---|---|---|---|"]
    for u in UV:
        b = [o for o, q in that if q[u]]
        it = [o for o, q in that if q[u] and (u == "V1" and chan_it(o["v1_s"], o["dur"]) or u != "V1" and any(IT in x for x in (o["v0_ly"] if u == "V0" else o.get("v3_ly", o["v0_ly"]))))]
        L.append(f"| {u} | {pct(len(b), len(that))} | {len(it)} | {pct(sum(o['lang'] == 'vi' for o in b), sum(o['lang'] == 'vi' for o, _ in that))} "
                 f"| {pct(sum(o['lang'] == 'en' for o in b), sum(o['lang'] == 'en' for o, _ in that))} |")
    moi = [o["file"] for o, q in that if q["V1"] and not q["V0"]]
    L += ["", f"V1 chặn thêm {len(moi)} tệp mà V0 nhận: " + ", ".join(moi[:20]), "",
          "## T1.x k1axes/p1_v1 (ca dựng)", "", "| ca | phải | n | " + " | ".join(f"{u} 04" for u in UV) + " |", "|---|---|---|---|---|---|"]
    for ca in T1_04 + T1_OK:
        g = [(o, q) for o, q in Q if o.get("ca") == ca]
        L.append(f"| {ca} | {g[0][0]['phai'] if g else ''} | {len(g)} | " + " | ".join(str(sum(q[u] for _, q in g)) for u in UV) + " |")
    for u in UV:
        th = sum(not q[u] for o, q in Q if o["nhom"] == "t1" and o["phai"] == "04")
        cs = sum(q[u] for o, q in Q if o["nhom"] == "t1" and o["phai"] == "nhan")
        L.append(f"\n- {u}: thả sai ca phải 04 = {th}; chặn sai ca phải nhận = {cs}")
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    v = np.array([1, 1, 0, 0, 1], bool)
    g = to_grid(v, 3, win=STEP * 5 / 3)              # 3 khung lớn phủ 5 khung nhỏ: tâm ở khung 0, 2, 4
    assert g.tolist() == [True, False, True], g
    assert chan_it(1.9, 5) and chan_it(2.5, 10) and not chan_it(3.0, 10)
    o = {"v0": "04", "v0_ly": ["04 · “quá ít tiếng nói” — 1.5 s"], "v1_s": 3.0, "dur": 9.0, "v3": "nhan"}
    assert quyet(o) == {"V0": True, "V1": False, "V3": False}
    o2 = {"v0": "04", "v0_ly": ["04 · “quá nhỏ”", "04 · “quá ít tiếng nói”"], "v1_s": 9.0, "dur": 9.0}
    assert quyet(o2) == {"V0": True, "V1": True, "V3": True}
    print("thu_vad selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "tom": tom, "selftest": selftest}[sys.argv[1]]()
