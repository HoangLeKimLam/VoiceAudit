# -*- coding: utf-8 -*-
"""Hàng 12: chấm lại theo thư P0 03/12 mục 2 — đáp án tính trên TỆP HỆ THỐNG NHẬN ĐƯỢC (luật NHAT_KY_P1 2.125, chốt trước).
Bộ đo K1 (`k1.dropouts`) KHÔNG đổi; chỉ đổi đáp án. Hai cách đếm: N2 (cảnh báo + mốc khớp chuỗi số 0 trên tệp nhận được, chính) và N1
(chỉ cảnh báo). Kèm số cũ (đáp án lúc dựng).

  .venv/Scripts/python.exe experts/P1/coverage/cham12_tep_nhan_0312.py selftest
  .venv/Scripts/python.exe experts/P1/coverage/cham12_tep_nhan_0312.py dev      → .tmp_v6/results/CHAM12_TEP_NHAN_0312.md (+ .json)
  .venv/Scripts/python.exe experts/P1/coverage/cham12_tep_nhan_0312.py test     → k1.check thật trên fold 3–4 (Huấn duyệt mở 06/12)
                                                                                  → CHAM12_TEP_NHAN_0312_TEST.md (+ .json)
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m12h_3011 as M  # noqa: E402  (đặt sys.path, PATH ffmpeg; giai_ma_k1, BO, RES)
import dem_lai12_3011 as D  # noqa: E402
import cong_hd_3011 as G  # noqa: E402
from k1_axes_p1 import wilson  # noqa: E402
from vaudit import k1  # noqa: E402

SR, H = k1.SR, "Mất tín hiệu"
T1X = os.path.join(M.ROOT, "data_labels", "v6", "k1axes", "p1_v1")
OUT = os.path.join(M.RES, "CHAM12_TEP_NHAN_0312")


def chuoi_0(y: np.ndarray, lossy: bool) -> list:
    """Đáp án P0 mục 2: chuỗi |y| < ngưỡng K1 dài > 0,1 s, cách đầu / cuối > 0,3 s (giây, làm tròn 2 số như K1)."""
    z = np.abs(y) < (3e-5 if lossy else 1e-7)
    d = np.diff(np.r_[0, z.astype(np.int8), 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(round(a / SR, 2), round(b / SR, 2)) for a, b in zip(s, e)
            if b - a > 0.1 * SR and 0.3 * SR < a and b < len(y) - 0.3 * SR]


def nen(path: str) -> bool:
    """Tệp nén theo đúng luật K1 (`k1.check`: codec_name của ffprobe ∈ k1.COMPRESSED), không theo đuôi tệp.
    Sửa 03/12 22:05: bản đầu xét đuôi (thiếu .ogg vorbis / .amr) → đáp án sai ngưỡng ở 5 tệp ogg T1.x (NHAT_KY_P1 2.126)."""
    pr = k1.probe(path)
    return pr is not None and pr[0].get("codec_name", "") in k1.COMPRESSED


def khop(k1_runs: list, dap: list, tol: float) -> bool:
    return any(abs(a - x) <= tol + 1e-9 and abs(b - y) <= tol + 1e-9 for a, b in k1_runs for x, y in dap)


def ngoai_vung(dap: list, drop) -> list:
    """Chuỗi đáp án không chạm vùng chèn [t0, t1] (hoặc mọi chuỗi nếu tệp không chèn)."""
    if not drop:
        return list(dap)
    return [(a, b) for a, b in dap if b < drop[0] or a > drop[1]]


def cham(rows: list) -> dict:
    """rows: {file, ca, cb (K1 có cảnh báo), k1 (đoạn K1 báo), dap (chuỗi đáp án), tol, bo (bị hàng khác chặn 04)} → bảng cổng."""
    ca = collections.defaultdict(lambda: {"n": 0, "n2": 0, "n1": 0})
    am = {"n": 0, "cb": 0, "ds": []}
    for r in rows:
        if r.get("bo"):
            continue
        if r["dap"]:
            c = ca[r["ca"]]
            c["n"] += 1
            c["n1"] += r["cb"]
            c["n2"] += r["cb"] and khop(r["k1"], r["dap"], r["tol"])
        else:
            am["n"] += 1
            am["cb"] += r["cb"]
            if r["cb"]:
                am["ds"].append(r["file"])
    out = {"ca": dict(ca), "am": am}
    for k in ("n1", "n2"):
        kk, n = sum(v[k] for v in ca.values()), sum(v["n"] for v in ca.values())
        out[k] = {"k": kk, "n": n, "dat": bool(n) and all(v[k] >= 0.9 * v["n"] for v in ca.values())
                  and wilson(kk, n)[0] >= 0.8 and am["cb"] <= 0.05 * max(am["n"], 1)}
    return out


# ----------------------------------------------------------------------------- thước
def dong_dev() -> list:
    """p1_chon_matTH_v1 fold ≤ 2 (M.tep_dev lọc fold); K1 = runs.k1moi của q3011_chon_m12h.json."""
    kq = json.load(open(os.path.join(M.RES, "q3011_chon_m12h.json"), encoding="utf-8"))["runs"]["k1moi"]
    rows = []
    for c in M.tep_dev():
        assert c["fold"] <= 2
        p = os.path.join(M.BO, c["file"])
        ls = nen(p)
        dap = chuoi_0(M.giai_ma_k1(p), ls)
        rows.append({"file": c["file"], "ca": c["ca"], "cb": bool(kq[c["file"]]), "k1": [tuple(x) for x in kq[c["file"]]], "dap": dap,
                     "tol": 0.04 if ls else 0.02, "cu": c["mong_doi"] == "canh_bao", "ngoai": ngoai_vung(dap, c.get("drop"))})
    return rows


def dong_t1x() -> list:
    """T1.x tinhieu.matTH_* của k1moi15 (đã mở → lạc quan); mốc K1 từ warn_detail."""
    rows = []
    for r in json.load(open(os.path.join(M.RES, "k1_axes_q3011p1set_k1moi15.json"), encoding="utf-8")):
        if not r["ca"].startswith("tinhieu.matTH_"):
            continue
        p = os.path.join(T1X, r["file"])
        ls = nen(p)
        dap = chuoi_0(M.giai_ma_k1(p), ls)
        cb = "có đoạn mất tín hiệu" in r.get("warnings", [])
        drop = r["exp"].get("drop")
        rows.append({"file": r["file"], "ca": r["ca"], "cb": cb, "k1": D.moc(r) if cb else [], "dap": dap, "bo": r["decision"] == "04",
                     "tol": 0.04 if ls else 0.02, "cu": G.vai(r, H)[0], "ngoai": ngoai_vung(dap, drop[:2] if drop else None)})
    return rows


# ----------------------------------------------------------------------------- báo cáo
def kw(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.1f}–{100 * hi:.1f}]"


def bang(ten: str, rows: list, cu: str) -> tuple:
    g = cham(rows)
    so_ca = collections.Counter(r["ca"] for r in rows if not r.get("bo"))
    duong_ca = {c: v["n"] for c, v in g["ca"].items()}
    L = [f"## {ten}", "", f"- Số cũ (đáp án lúc dựng): {cu}",
         f"- Tệp bỏ vì hàng khác chặn 04: {sum(bool(r.get('bo')) for r in rows)}",
         f"- Chuỗi đáp án nằm ngoài vùng chèn: {sum(bool(r['ngoai']) for r in rows)} tệp "
         + ", ".join(f"`{r['file']}` {r['ngoai']}" for r in rows if r["ngoai"])[:600], "",
         "| ca | tệp | dương theo đáp án mới | N2 cảnh báo + mốc | N1 có cảnh báo | đáp án cũ dương |", "|---|---|---|---|---|---|"]
    for c in sorted(so_ca):
        v = g["ca"].get(c, {"n": 0, "n2": 0, "n1": 0})
        cu_d = sum(1 for r in rows if r["ca"] == c and not r.get("bo") and r["cu"])
        L.append(f"| {c} | {so_ca[c]} | {v['n']} | {kw(v['n2'], v['n']) if v['n'] else '–'} | {kw(v['n1'], v['n']) if v['n'] else '–'} | {cu_d} |")
    am = g["am"]
    L += ["", f"- **Cảnh báo oan** (K1 cảnh báo trên tệp âm theo đáp án mới): {kw(am['cb'], am['n'])}"
          + (f" — {', '.join(am['ds'][:10])}" if am["ds"] else ""),
          f"- **Cổng HĐ, N2 (chính):** {kw(g['n2']['k'], g['n2']['n'])} → **{'ĐẠT' if g['n2']['dat'] else 'TRƯỢT'}**",
          f"- Cổng HĐ, N1: {kw(g['n1']['k'], g['n1']['n'])} → {'ĐẠT' if g['n1']['dat'] else 'TRƯỢT'}", ""]
    return L, {"theo_ca_duong": duong_ca, **g}


def dev() -> None:
    import torch
    torch.set_num_threads(2)
    tong = json.load(open(os.path.join(M.RES, "q3011_chon_m12h.json"), encoding="utf-8"))["tong"]["k1moi"]
    cu_d = (f"P1 {tong['p1']}/{tong['n_duong']}, gốc {tong['goc']}/{tong['n_duong']}, báo oan ca âm {tong['bao_oan']}/{tong['n_am']}"
            " (CHON_M12H_3011.md)")
    rd, rt = dong_dev(), dong_t1x()
    t1 = G.cham(json.load(open(os.path.join(M.RES, "k1_axes_q3011p1set_k1moi15.json"), encoding="utf-8")), H)
    cu_t = f"gốc {t1['k']}/{t1['n']}, P1 {t1['k_p1']}/{t1['n']}, cảnh báo oan {t1['oancb']}/{t1['ncb']}, HĐ {t1['dat']} (cong_hd_3011)"
    L1, g1 = bang("`p1_chon_matTH_v1` dev fold 1–2 (thước chính; đã mở ở 2.69)", rd, cu_d)
    L2, g2 = bang("T1.x `tinhieu.matTH_*`, k1moi15 (đã mở → lạc quan)", rt, cu_t)
    L = ["# Hàng 12 chấm lại theo thư P0 03/12 mục 2: đáp án tính trên tệp hệ thống nhận được (luật NHAT_KY_P1 2.125)", "",
         "Bộ đo K1 không đổi. Đáp án: chuỗi |y| < 1e-7 (wav) / 3e-5 (nén) dài > 0,1 s, cách đầu / cuối > 0,3 s, trên tệp giải mã như K1.",
         "N2 = cảnh báo + một đoạn K1 khớp chuỗi đáp án (tol 0,02 / 0,04 s); N1 = chỉ cảnh báo. Test fold 3–4 CHƯA mở.", ""] + L1 + L2
    open(OUT + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"dev": {"rows": rd, "cong": g1}, "t1x": {"rows": rt, "cong": g2}}, open(OUT + ".json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    print("\n".join(L))


# ----------------------------------------------------------------------------- test fold 3–4 (Huấn duyệt mở 06/12, NHAT_KY_P1 2.127)
KQ_TEST = os.path.join(M.RES, "cham12_test_k1_0612.jsonl")


def tep_test() -> list:
    cases = json.load(open(os.path.join(M.BO, "cases.json"), encoding="utf-8"))
    return [c for c in cases if c["fold"] >= 3]


def chay_test() -> None:
    """k1.check thật trên fold 3–4, ghi nối tiếp (chạy lại thì bỏ tệp đã có)."""
    xong = {json.loads(s)["file"] for s in open(KQ_TEST, encoding="utf-8")} if os.path.exists(KQ_TEST) else set()
    todo = [c for c in tep_test() if c["file"] not in xong]
    print("test:", len(todo), "tệp cần chạy", flush=True)
    with open(KQ_TEST, "a", encoding="utf-8") as fo:
        for i, c in enumerate(todo):
            r = k1.check(os.path.join(M.BO, c["file"]))
            fo.write(json.dumps({"file": c["file"], **{k: r[k] for k in ("decision", "reasons", "warnings", "warn_detail")}},
                                ensure_ascii=False, default=str) + "\n")
            fo.flush()
            if i % 25 == 0:
                print(f"  {i}/{len(todo)}", flush=True)


def so_cu(rows: list) -> str:
    """Số cũ (đáp án lúc dựng, như m12h_3011.diem): dương = mong_doi canh_bao có drop; mốc gốc / P1 so với drop; báo oan = cảnh báo ở ca accept."""
    d = [r for r in rows if not r["bo"] and r["cu"]]
    a = [r for r in rows if not r["bo"] and not r["cu"]]
    goc = sum(r["cb"] and M.khop_goc(r["k1"], r["drop"], r["tol_cu"]) for r in d)
    p1 = sum(r["cb"] and M.khop_p1(r["k1"], r["drop"], r["tol_cu"], r["ext"]) for r in d)
    return f"P1 {kw(p1, len(d))}, gốc {kw(goc, len(d))}, có cảnh báo {sum(r['cb'] for r in d)}/{len(d)}, báo oan ca âm {kw(sum(r['cb'] for r in a), len(a))}"


def test() -> None:
    chay_test()
    kq = {json.loads(s)["file"]: json.loads(s) for s in open(KQ_TEST, encoding="utf-8")}
    rows = []
    for c in tep_test():
        r, p = kq[c["file"]], os.path.join(M.BO, c["file"])
        ls = nen(p)
        dap = chuoi_0(M.giai_ma_k1(p), ls)
        cb = "có đoạn mất tín hiệu" in r["warnings"]
        rows.append({"file": c["file"], "ca": c["ca"], "cb": cb, "k1": D.moc(r) if cb else [], "dap": dap, "bo": r["decision"] == "04",
                     "tol": 0.04 if ls else 0.02, "cu": c["mong_doi"] == "canh_bao", "drop": c.get("drop"), "tol_cu": c.get("tol"),
                     "ext": os.path.splitext(c["file"])[1].lower(), "ngoai": ngoai_vung(dap, c.get("drop"))})
    L, g = bang("`p1_chon_matTH_v1` **test fold 3–4** (mở lần đầu 06/12, Huấn duyệt; K1 thật)", rows, so_cu(rows))
    L = ["# Hàng 12: số chính thức trên test fold 3–4 của `p1_chon_matTH_v1` (luật NHAT_KY_P1 2.125–2.127)", "",
         "Bộ đo K1 không đổi. Đáp án theo thư P0 03/12 mục 2: chuỗi |y| < 1e-7 / 3e-5 (nén theo codec như K1) dài > 0,1 s,"
         " cách đầu / cuối > 0,3 s, trên tệp giải mã như K1. N2 = cảnh báo + mốc khớp (chính); N1 = chỉ cảnh báo.", ""] + L
    open(OUT + "_TEST.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"rows": rows, "cong": g}, open(OUT + "_TEST.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("\n".join(L))


def selftest() -> None:
    y = np.full(SR * 4, 0.1, np.float32)
    y[SR:SR + int(0.12 * SR)] = 0.0                         # 0,12 s số 0 giữa tệp → dương
    y[int(2.5 * SR):int(2.5 * SR) + int(0.09 * SR)] = 0.0   # 0,09 s → không tính
    y[:int(0.2 * SR)] = 0.0                                 # sát đầu → không tính
    assert chuoi_0(y, False) == [(1.0, 1.12)], chuoi_0(y, False)
    y2 = y.copy()
    y2[SR:SR + int(0.12 * SR)] = 2e-5                       # nén: dưới 3e-5 vẫn là «số 0», không nén thì không
    assert chuoi_0(y2, True) == [(1.0, 1.12)] and chuoi_0(y2, False) == []
    assert khop([(1.01, 1.13)], [(1.0, 1.12)], 0.02) and not khop([(1.05, 1.12)], [(1.0, 1.12)], 0.02)
    assert ngoai_vung([(1.0, 1.12), (3.0, 3.2)], [0.98, 1.1]) == [(3.0, 3.2)] and ngoai_vung([(1.0, 1.1)], None) == [(1.0, 1.1)]
    rows = [{"file": "a", "ca": "x", "cb": True, "k1": [(1.0, 1.12)], "dap": [(1.0, 1.12)], "tol": 0.02},
            {"file": "b", "ca": "x", "cb": True, "k1": [(1.2, 1.3)], "dap": [(1.0, 1.12)], "tol": 0.02},
            {"file": "c", "ca": "y", "cb": True, "k1": [(1.0, 1.1)], "dap": [], "tol": 0.02},
            {"file": "d", "ca": "y", "cb": False, "k1": [], "dap": [], "tol": 0.02, "bo": False},
            {"file": "e", "ca": "x", "cb": False, "k1": [], "dap": [(1.0, 1.12)], "tol": 0.02, "bo": True}]
    g = cham(rows)
    assert g["ca"]["x"] == {"n": 2, "n2": 1, "n1": 2} and g["am"]["n"] == 2 and g["am"]["cb"] == 1, g
    print("selftest ok")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"dev": dev, "test": test, "selftest": selftest}[sys.argv[1]]()
