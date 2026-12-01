# -*- coding: utf-8 -*-
"""NHAT_KY 2.51 H2 (luật chốt trước): giữ E2 (mlp_F1 VÀ S2 < 10 dB) và gbm_F1 (RT60), đo đặc trưng trên CPU như sản phẩm.
  mau  (.venv)              40 tệp v4 dev: 10 goc · 10 snr · 10 nen · 10 vang (thứ tự crc32) → h2_cpu/mau.json
  f1   (venv_brouhaha, -I)  F1 trên CPU (do_dieu_kien · do_tram · do_vang, đúng hàm gốc) + giây / tệp → h2_cpu/f1_cpu.jsonl
  s2   (.venv)              S2 (w2v VI các lớp, dac_trung2.s2) trên CPU + giây / tệp → h2_cpu/_kiem/w2v_lop/*.npy, s2_cpu.jsonl
  khop (.venv)              (a) khớp lại mô hình, dự đoán v5 trùng dự đoán đã lưu · (b) quyết định CPU so với GPU trên 40 tệp → md
Không đọc nhãn v5 (chỉ so dự đoán với dự đoán). Không sửa sản phẩm.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
V6 = os.path.join(ROOT, "data_labels", "v6")
OUTD = os.path.join(ROOT, ".tmp_v6", "results", "h2_cpu")
MAU, F1J, S2J = (os.path.join(OUTD, n) for n in ("mau.json", "f1_cpu.jsonl", "s2_cpu.jsonl"))
MD = os.path.join(ROOT, ".tmp_v6", "results", "THU_H2_VENV_2911.md")
V4, V5 = "p1_dieukien_v4", "p1_dieukien_v5"
BO_CPU = os.path.relpath(OUTD, V6)          # để huan_luyen2.lop đọc npy CPU ở OUTD/_kiem/w2v_lop qua cùng đường V6/<bo>
SKIP = {"file", "s", "dur_s"}
NHOM = ("goc", "snr", "nen", "vang")


def mau() -> None:
    import huan_luyen as H
    if os.path.exists(MAU):
        raise SystemExit(f"Đã có {MAU}")
    ev = sorted(H.dap_an(H.V4), key=lambda f: zlib.crc32(f.encode()))
    files = [f for g in NHOM for f in [x for x in ev if x.split("/")[0].startswith(g)][:10]]
    assert len(files) == 40, len(files)
    os.makedirs(OUTD, exist_ok=True)
    json.dump(files, open(MAU, "w", encoding="utf-8"))
    print(len(files), "tệp →", MAU)


def _ram_mb() -> float | None:
    """Đỉnh working set của tiến trình (Windows, GetProcessMemoryInfo qua ctypes; không cần psutil). None nếu không đọc được."""
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + \
                   [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                                   "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        gpmi = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        gpmi.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        ok = gpmi(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2 ** 20, 1) if ok else None
    except (OSError, ctypes.ArgumentError) as e:
        print("không đọc được RAM:", e, flush=True)
        return None


def f1() -> None:
    """Chạy trong venv_brouhaha trên CPU: đúng ba hàm đo gốc (do_gpu.mot nhưng không nạp cuda)."""
    import soundfile as sf
    import do_dieu_kien as dk
    import do_tram as dt
    import do_vang as dv
    sys.stdout.reconfigure(encoding="utf-8")
    if os.path.exists(F1J):
        raise SystemExit(f"Đã có {F1J}")
    t0 = time.time()
    dk._models()
    dt._M["dfn"] = dk._M["dfn"]
    nap_s = time.time() - t0
    with open(F1J, "w", encoding="utf-8") as fh:
        for f in json.load(open(MAU, encoding="utf-8")):
            y, sr = sf.read(os.path.join(V6, V4, f), dtype="float32")
            assert sr == 16000 and y.ndim == 1
            t = time.time()
            a = dk.measure(y)
            y64 = y.astype(np.float64)
            c = dt.clean_dfn(y64)
            r = {"file": f, "dur_s": round(len(y) / 16000, 2), **a, **dt.nen_bien_the(y64, c), **dv.do_mot(y64, c), "s": round(time.time() - t, 2)}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            fh.flush()
    print(f"f1 xong · nạp mô hình {nap_s:.1f} s · RAM đỉnh {_ram_mb()} MB", flush=True)
    json.dump({"nap_s": round(nap_s, 1), "ram_mb": _ram_mb()}, open(F1J + ".meta.json", "w"))


def s2() -> None:
    import soundfile as sf
    import torch
    import dac_trung2 as D2
    from dac_trung2 import ten_npy
    from vaudit.asr import _load
    sys.stdout.reconfigure(encoding="utf-8")
    if os.path.exists(S2J):
        raise SystemExit(f"Đã có {S2J}")
    nd = os.path.join(OUTD, "_kiem", "w2v_lop")
    os.makedirs(nd, exist_ok=True)
    t0 = time.time()
    D2.DEV = "cpu"
    D2._M["w2v"] = _load()[1].to("cpu").eval()
    nap_s = time.time() - t0
    with open(S2J, "w", encoding="utf-8") as fh:
        for f in json.load(open(MAU, encoding="utf-8")):
            y, _ = sf.read(os.path.join(V6, V4, f), dtype="float32")
            t = time.time()
            with torch.no_grad():
                h = D2.s2(y.astype(np.float32))
            np.save(os.path.join(nd, ten_npy(f)), h.astype(np.float16))
            fh.write(json.dumps({"file": f, "dur_s": round(len(y) / 16000, 2), "s": round(time.time() - t, 2)}) + "\n")
    print(f"s2 xong · nạp {nap_s:.1f} s · RAM đỉnh {_ram_mb()} MB · luồng torch {torch.get_num_threads()}", flush=True)
    json.dump({"nap_s": round(nap_s, 1), "ram_mb": _ram_mb()}, open(S2J + ".meta.json", "w"))


def jl(p: str) -> list:
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def khop_e2() -> tuple:
    """mlp_F1 và S2 khớp đúng như mo_test_v5.du (v4 + v4b fold 0–2)."""
    import huan_luyen as H
    import huan_luyen2 as H2
    from cham_dieu_kien import fold
    da = {**H.dap_an(H.V4), **H.dap_an(H.V4B)}
    D = H2.gop(H2.nap(H.V4), H2.nap(H.V4B))
    tr = sorted(f for f in da if f in D)
    assert max(fold(da[f]["base"]) for f in tr) <= 2
    y = np.array([float(np.clip(da[f]["snr"], -10, 40)) for f in tr])
    base = {f: da[f]["base"] for f in tr}
    return {u: H2.khop(u, tr, y, D, base) for u in ("mlp_F1", "S2")}


def phan_a(mods: dict) -> list:
    """Dự đoán v5 bằng mô hình khớp lại phải trùng dự đoán đã lưu (không đọc nhãn v5)."""
    import huan_luyen as H
    import huan_luyen2 as H2
    import mo_test_v5_vang as MV
    old: dict = {}
    for r in jl(os.path.join(V6, V5, "_kiem", "du_doan_test.jsonl")):
        old.setdefault(r["uv"], {})[r["file"]] = r["du"]
    D5 = H2.gop(H2.nap(V5))
    f5 = sorted(D5)
    new = {u: dict(zip(f5, mods[u](f5, D5).tolist())) for u in mods}
    L = ["## (a) Khớp lại mô hình: dự đoán v5 so với dự đoán đã lưu ở lần mở test", "", "| mô hình | số tệp | max \\|Δ\\| | quyết định đổi |", "|---|---|---|---|"]
    for u in mods:
        d = np.array([new[u][f] - old[u][f] for f in f5])
        L.append(f"| {u} | {len(f5)} | {np.abs(d).max():.4f} dB | {sum((new[u][f] < 10) != (old[u][f] < 10) for f in f5)} |")
    e2n = {f: max(new["mlp_F1"][f], new["S2"][f]) < 10 for f in f5}
    e2o = {f: max(old["mlp_F1"][f], old["S2"][f]) < 10 for f in f5}
    L.append(f"| E2 | {len(f5)} | – | {sum(e2n[f] != e2o[f] for f in f5)} |")
    ov = {r["file"]: r["du_rt60"] for r in jl(os.path.join(V6, V5, "_kiem", "MO_TEST_V5_VANG.jsonl"))}
    fv = sorted(ov)
    pv = MV.khop_du(fv, H.so_do(V5))
    dv = np.abs(pv - np.array([ov[f] for f in fv]))
    L.append(f"| gbm_F1 (RT60) | {len(fv)} | {dv.max():.4f} s | {int(sum((p > 1.0) != (ov[f] > 1.0) for p, f in zip(pv, fv)))} |")
    return L


def m_cpu() -> dict:
    return {r["file"]: {k: v for k, v in r.items() if k not in SKIP and (v is None or isinstance(v, (int, float)))} for r in jl(F1J)}


def phan_b(mods: dict) -> list:
    """40 tệp v4 dev: đặc trưng CPU (F1 venv_brouhaha, S2 .venv) so với GPU đã lưu; quyết định E2 và cảnh báo vang."""
    import huan_luyen as H
    import huan_luyen2 as H2
    import mo_test_v5_vang as MV
    files = json.load(open(MAU, encoding="utf-8"))
    Dg = H2.gop(H2.nap(V4))
    Mc = m_cpu()
    Dc = {f: {"M": Mc[f], "B": Dg[f]["B"], "bo": BO_CPU} for f in files}
    lech = max(abs(Mc[f][k] - v) for f in files for k, v in H.so_do(V4)[f].items() if isinstance(v, (int, float)) and isinstance(Mc[f].get(k), (int, float)))
    lop = max(float(np.abs(H2.lop([f], Dc)[0].astype(np.float32) - H2.lop([f], Dg)[0].astype(np.float32)).max()) for f in files)
    pg = {u: mods[u](files, Dg) for u in mods}
    pc = {u: mods[u](files, Dc) for u in mods}
    e2g, e2c = np.maximum(pg["mlp_F1"], pg["S2"]) < 10, np.maximum(pc["mlp_F1"], pc["S2"]) < 10
    rg, rc = MV.khop_du(files, H.so_do(V4)), MV.khop_du(files, Mc)
    L = ["", "## (b) Thiết bị: 40 tệp v4 dev (10 goc · 10 snr · 10 nen · 10 vang), CPU so với GPU", "",
         f"- Số đo F1: lệch tuyệt đối lớn nhất {lech:.3f} · S2 (lớp w2v float16): lệch lớn nhất {lop:.4f}", "",
         "| đầu ra | max \\|Δ\\| dự đoán | quyết định khớp |", "|---|---|---|"]
    for u in mods:
        L.append(f"| {u} | {np.abs(pg[u] - pc[u]).max():.3f} dB | {int(((pg[u] < 10) == (pc[u] < 10)).sum())}/40 |")
    L.append(f"| E2 (04 «ồn quá» / «nền che») | – | **{int((e2g == e2c).sum())}/40** |")
    L.append(f"| gbm_F1 (cảnh báo vang > 1,0 s) | {np.abs(rg - rc).max():.3f} s | **{int(((rg > 1) == (rc > 1)).sum())}/40** |")
    L.append(f"- Luật (b): E2 và cảnh báo vang khớp ≥ 39/40 → **{'ĐẠT' if (e2g == e2c).sum() >= 39 and ((rg > 1) == (rc > 1)).sum() >= 39 else 'KHÔNG ĐẠT'}**")
    return L


def phan_c() -> list:
    f1r, s2r = jl(F1J), jl(S2J)
    m1, m2 = (json.load(open(p + ".meta.json")) for p in (F1J, S2J))
    rt = lambda rs: sum(r["s"] for r in rs) / sum(r["dur_s"] for r in rs)  # noqa: E731
    return ["", "## (c) Chi phí trên CPU (40 tệp, máy rảnh)", "", "| phần | môi trường | giây / giây âm thanh | nạp mô hình | RAM đỉnh |", "|---|---|---|---|---|",
            f"| F1 (Brouhaha + DeepFilterNet3 + trạm + vang) | venv_brouhaha | {rt(f1r):.3f} | {m1['nap_s']} s | {m1['ram_mb']} MB |",
            f"| S2 (w2v VI các lớp) | .venv | {rt(s2r):.3f} | {m2['nap_s']} s | {m2['ram_mb']} MB |",
            f"- Tổng âm thanh {sum(r['dur_s'] for r in f1r):.0f} s; tệp 10 phút sẽ tốn khoảng {600 * (rt(f1r) + rt(s2r)):.0f} s cho riêng phần này."]


def khop() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if os.path.exists(MD):
        raise SystemExit(f"Đã có {MD}; không ghi đè")
    mods = khop_e2()
    L = ["# H2: E2 / gbm_F1 với đặc trưng ở môi trường riêng trên CPU (NHAT_KY 2.51, luật chốt trước)", ""]
    L += phan_a(mods) + phan_b(mods) + phan_c()
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    assert os.path.normpath(os.path.join(V6, BO_CPU)) == os.path.normpath(OUTD)
    assert len(NHOM) * 10 == 40
    print("thu_h2_venv selftest dat")


if __name__ == "__main__":
    {"mau": mau, "f1": f1, "s2": s2, "khop": khop, "selftest": selftest}[sys.argv[1]]()
