"""Bộ khảo sát Req 13 «bằng chứng dễ hiểu» (Huấn duyệt 27/11; quy trình theo nháp gemini/NHAP_KHAO_SAT_REQ13.md, luật chọn NHAT_KY 2.39).
  chon : chọn hồ sơ từ e2e `_p1_2611` (luật chốt trước, xem LUAT) → .tmp_v6/khao_sat_req13/chon.json
  dung : ảnh bước 1 (che tiêu đề + nhãn trục lộ loại), bản hồ sơ đầy đủ bước 2, trang index.html chạy cục bộ, dap_an.json (không nhúng vào trang)
  cham : đọc .tmp_v6/khao_sat_req13/tra_loi/*.json → KET_QUA.md (Wilson 95 %, theo loại, theo người, Fleiss' kappa bước 1)
Dữ liệu natvi / naten chỉ dùng nội bộ (thư P0 26/11 mục 2): trang chạy trên máy của Huấn, không tải lên mạng.

  .venv/Scripts/python.exe experts/P1/coverage/khao_sat_req13.py chon | dung | cham | selftest
"""
from __future__ import annotations

import collections
import json
import math
import os
import random
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
E2E = os.path.join(ROOT, ".tmp_v6", "e2e9", "e2e_v9F_p1_2611")
RESJ = os.path.join(ROOT, ".tmp_v6", "results", "e2e_v9F_p1_2611.json")
OUT = os.path.join(ROOT, ".tmp_v6", "khao_sat_req13")
LOAI5 = ("khử ồn", "đổi giọng", "ghép lời thật", "xoá lời", "giọng máy")
N_MOI_LOAI, SEED = 8, 13
LUAT = ("tệp exp 02/03 mà hệ thống ra đúng nhãn; hồ sơ đúng MỘT thao tác và đáp án đúng MỘT chỗ sửa; loại thao tác của hồ sơ trùng loại thật; "
        "khoảng thời gian hồ sơ chồng lên chỗ sửa thật; mỗi loại 1 mẫu hướng dẫn + 8 câu chấm, ưu tiên người nói khác nhau, seed 13")
# Kiểm tra chú ý kiểu «làm theo lời dặn» (không tính điểm): bước 1 dặn chọn một loại, bước 2 dặn chọn một phương án câu 1.
CHU_Y = {"b1": {"cy1": "đổi giọng", "cy2": "xoá lời"}, "b2": {"cy3": "04", "cy4": "03"}}


def diem_chu_y(t: dict, buoc: str) -> int:
    lay = (lambda q: t["b1"].get(q)) if buoc == "b1" else (lambda q: (t["b2"].get(q) or {}).get("c1"))
    return sum(lay(q) == v for q, v in CHU_Y[buoc].items())


def loai_that(ed: dict) -> str:
    l2, op = ed.get("level2", ""), str(ed.get("op", ""))
    if l2.startswith("02_nen"):
        return "khử ồn"
    if l2.startswith("02_giong"):
        return "đổi giọng"
    if "may" in l2 or "may" in op:
        return "giọng máy"
    if op.startswith("xoa"):
        return "xoá lời"
    return "ghép lời thật"


def chong(a0, a1, b0, b1) -> bool:
    return min(a1, b1) - max(a0, b0) > 0


def ung_vien() -> dict:
    rows = json.load(open(RESJ, encoding="utf-8"))["rows"]
    man = {}
    for s in ("natvi", "naten"):
        for e in json.load(open(os.path.join(ROOT, "data_labels", "v6", s, "manifest.json"), encoding="utf-8")):
            man[e["id"]] = e
    out = collections.defaultdict(list)
    for r in rows:
        if r["exp"] not in ("02", "03") or r["got"] != r["exp"] or r["n_ops"] != 1:
            continue
        eds = man[r["id"]]["meta"].get("edits") or []
        if len(eds) != 1:
            continue
        h = json.load(open(os.path.join(E2E, r["id"], "ho_so.json"), encoding="utf-8"))
        op = h["output_chinh"]["thao_tac"][0]
        lt = loai_that(eds[0])
        e0, e1 = eds[0].get("start", 0.0), eds[0].get("end", math.inf)      # kind=global: chỗ sửa phủ cả tệp
        if op["loai"] == lt and chong(op["bat_dau_s"], op["ket_thuc_s"], e0, e1):
            out[lt].append({"id": r["id"], "set": r["set"], "person": r["person"], "nhan": h["output_chinh"]["nhan"]["ma"], "op": op})
    return out


def chon() -> None:
    p = os.path.join(OUT, "chon.json")
    if os.path.exists(p):
        raise SystemExit(f"Đã có {p}; không ghi đè")
    rng, uv, sel = random.Random(SEED), ung_vien(), {}
    for lt in LOAI5:
        ds = sorted(uv.get(lt, []), key=lambda x: x["id"])
        rng.shuffle(ds)
        moi, nguoi = [], set()
        for x in ds + ds:                                  # lượt 1: người nói chưa có; lượt 2: lấp cho đủ
            if len(moi) == N_MOI_LOAI + 1:
                break
            if x in moi or (x["person"] in nguoi and len(moi) < len({y["person"] for y in ds})):
                continue
            moi.append(x)
            nguoi.add(x["person"])
        sel[lt] = {"co": len(ds), "mau": moi[:1], "cau": moi[1:]}
        print(f"{lt}: {len(ds)} ứng viên → mẫu {len(moi[:1])}, câu chấm {len(moi[1:])}")
    os.makedirs(OUT, exist_ok=True)
    json.dump({"luat": LUAT, "chon": sel}, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def che(src: str, dst: str) -> None:
    """Che tiêu đề (ghi loại thao tác) và nhãn trục khung dưới (ghi kênh K) bằng nền trắng."""
    from PIL import Image, ImageDraw
    im = Image.open(src).convert("RGB")
    w, h = im.size
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, int(0.065 * h)], fill="white")
    d.rectangle([0, int(0.72 * h), int(0.075 * w), int(0.90 * h)], fill="white")
    im.save(dst)


def cau_co_che(gt: str) -> str:
    """Câu cơ chế cố định theo loại × phạm vi, nằm sau câu điểm (kết thúc bằng «).») và trước «Dấu hiệu lệch nhiều nhất» (mẫu K9)."""
    m = re.search(r"\)\.\s+(.*?)\s+Dấu hiệu lệch nhiều nhất", gt)
    return m.group(1).strip() if m else ""


def dung() -> None:
    sel = json.load(open(os.path.join(OUT, "chon.json"), encoding="utf-8"))["chon"]
    rng = random.Random(SEED + 1)
    items, dap, mau = [], {}, []
    ds = [(lt, i, x) for lt, v in sel.items() for i, x in enumerate(v["mau"] + v["cau"])]
    rng.shuffle(ds)                                         # mã câu ngẫu nhiên: tên tệp ảnh không lộ thứ tự theo loại
    os.makedirs(os.path.join(OUT, "b1"), exist_ok=True)
    for n, (lt, i, x) in enumerate(ds):
        qid = f"q{n:03d}"
        shutil.copytree(os.path.join(E2E, x["id"]), os.path.join(OUT, "b2", qid), dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.npz", "*.pdf", "*.csv", "ho_so.json"))
        bc = os.path.join(OUT, "b2", qid, "bao_cao.html")                   # tên tệp dựng lộ cách sửa (nen_ / ghep_ / xoa_) → tên trung tính
        h = open(bc, encoding="utf-8").read().replace(x["id"], f"ban_ghi_{qid}")
        open(bc, "w", encoding="utf-8").write(h)
        che(os.path.join(E2E, x["id"], x["op"]["anh"]), os.path.join(OUT, "b1", qid + ".png"))
        rec = {"qid": qid, "b1": f"b1/{qid}.png", "b2": f"b2/{qid}/bao_cao.html", "co_che": cau_co_che(x["op"]["giai_thich"]),
               "co_che_vi": x["op"]["giai_thich"].split(".")[0]}
        dap[qid] = {"id": x["id"], "loai": lt, "nhan": x["nhan"], "moc": [x["op"]["bat_dau_s"], x["op"]["ket_thuc_s"]], "mau": i == 0}
        (mau if i == 0 else items).append(rec)
    tat = items + mau
    assert all(r["co_che"] for r in tat), [r["qid"] for r in tat if not r["co_che"]]
    pv = {r["qid"]: "cả file" in r["co_che_vi"] for r in tat}
    mau_loai = {}
    for r in tat:                                           # mỗi (loại, phạm vi) một câu cơ chế (mẫu cố định của K9)
        mau_loai.setdefault((dap[r["qid"]]["loai"], pv[r["qid"]]), r["co_che"])
    for n, r in enumerate(tat):                             # câu 2: cơ chế đúng + cơ chế của 3 loại khác, ưu tiên cùng phạm vi
        lt0, p0 = dap[r["qid"]]["loai"], pv[r["qid"]]
        khac = sorted({mau_loai.get((lt, p0)) or mau_loai.get((lt, not p0)) for lt, _ in mau_loai if lt != lt0})
        opts = [(f"sai{k}", s) for k, s in enumerate(rng.sample(khac, min(3, len(khac))))]
        opts.insert(n % (len(opts) + 1), ("dung", r["co_che"]))       # vị trí đáp án đúng chia đều
        r["c2"] = [{"id": f"o{k}", "text": s} for k, (_, s) in enumerate(opts)]
        dap[r["qid"]]["c2_dung"] = next(f"o{k}" for k, (t, _) in enumerate(opts) if t == "dung")
    json.dump(dap, open(os.path.join(OUT, "dap_an.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    an = lambda r: {k: r[k] for k in ("qid", "b1", "b2", "c2")}            # noqa: E731  không nhúng chữ lộ loại vào trang
    de = {"loai": LOAI5, "cau": [an(r) for r in items], "mau": [{**an(m), "co_che": m["co_che"], "dap": dap[m["qid"]]["loai"]} for m in mau], "chu_y": CHU_Y}
    html = open(os.path.join(HERE, "khao_sat_req13_trang.html"), encoding="utf-8").read().replace("/*DE*/null", json.dumps(de, ensure_ascii=False))
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
    os.makedirs(os.path.join(OUT, "tra_loi"), exist_ok=True)
    print(f"{len(items)} câu chấm, {len(mau)} mẫu → {OUT}")


def wilson(k: int, n: int, z: float = 1.96) -> str:
    if not n:
        return "0/0"
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{k}/{n} = {100 * p:.1f} % ({100 * (c - h):.1f}–{100 * (c + h):.1f})"


def fleiss(tab: list) -> float | None:
    """tab: mỗi câu một list đếm theo hạng mục (cùng số người chấm)."""
    if not tab or len({sum(r) for r in tab}) != 1 or sum(tab[0]) < 2:
        return None
    n, N = sum(tab[0]), len(tab)
    P = [(sum(c * c for c in r) - n) / (n * (n - 1)) for r in tab]
    pj = [sum(r[j] for r in tab) / (N * n) for j in range(len(tab[0]))]
    pe = sum(p * p for p in pj)
    return None if pe == 1 else (sum(P) / N - pe) / (1 - pe)


def cham() -> None:
    dap = json.load(open(os.path.join(OUT, "dap_an.json"), encoding="utf-8"))
    tl = [json.load(open(os.path.join(OUT, "tra_loi", f), encoding="utf-8")) for f in sorted(os.listdir(os.path.join(OUT, "tra_loi"))) if f.endswith(".json")]
    hop = [t for t in tl if all(diem_chu_y(t, b) >= 1 for b in ("b1", "b2"))]   # sai cả 2 câu kiểm tra chú ý ở một bước → loại
    cau = [q for q, d in dap.items() if not d["mau"]]
    b1 = [(t["ma"], q, t["b1"].get(q) == dap[q]["loai"]) for t in hop for q in cau if q in t["b1"]]
    b2 = []
    for t in hop:
        for q in cau:
            a = t["b2"].get(q)
            if not a:
                continue
            c1 = a.get("c1") == ("03" if dap[q]["nhan"] == "03" else "02")
            c2 = a.get("c2") == dap[q]["c2_dung"]
            try:
                c3 = abs(float(a["c3s"]) - dap[q]["moc"][0]) <= 1.0 and abs(float(a["c3e"]) - dap[q]["moc"][1]) <= 1.0
            except (KeyError, TypeError, ValueError):
                c3 = False
            b2.append((t["ma"], q, c1, c2, c3))
    L = ["# Kết quả khảo sát Req 13", "", f"- Người trả lời: {len(tl)} · hợp lệ (qua kiểm tra chú ý): {len(hop)}", f"- Luật chọn hồ sơ: {LUAT}",
         "- **Giới hạn:** chỉ phủ 4/5 loại (hệ thống chưa ra đúng loại «giọng máy» lần nào); vẫn để 5 phương án, mức đoán bừa 20 %. "
         "Câu 2 dùng câu cơ chế mẫu theo loại, nên đo việc tìm đúng câu trong hồ sơ.", "",
         f"## Bước 1 (chỉ ảnh) — **Req 13: {wilson(sum(x[2] for x in b1), len(b1))}** (đích ≥ 70 %)", ""]
    for lt in LOAI5:
        g = [x for x in b1 if dap[x[1]]["loai"] == lt]
        L.append(f"- {lt}: {wilson(sum(x[2] for x in g), len(g))}")
    for m in sorted({x[0] for x in b1}):
        g = [x for x in b1 if x[0] == m]
        L.append(f"- người {m}: {wilson(sum(x[2] for x in g), len(g))}")
    tab = [[sum(t["b1"].get(q) == lt for t in hop) for lt in LOAI5] for q in cau if all(q in t["b1"] for t in hop)]
    k = fleiss(tab)
    L += [f"- Fleiss' kappa: {'chưa đủ' if k is None else f'{k:.2f}'} (≥ 0,6 là chấp nhận được)", "",
          f"## Bước 2 (cả hồ sơ) — đúng cả 3 câu: {wilson(sum(a and b and c for _, _, a, b, c in b2), len(b2))}", "",
          f"- câu 1 (ý nghĩa nhãn): {wilson(sum(x[2] for x in b2), len(b2))}", f"- câu 2 (dấu hiệu): {wilson(sum(x[3] for x in b2), len(b2))}",
          f"- câu 3 (mốc ± 1 s): {wilson(sum(x[4] for x in b2), len(b2))}"]
    open(os.path.join(OUT, "KET_QUA.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    assert loai_that({"level2": "02_nen_cuc_bo"}) == "khử ồn" and loai_that({"level2": "03_chen_giong_may"}) == "giọng máy"
    assert loai_that({"level2": "03_ghep_giong_that", "op": "xoa_loi"}) == "xoá lời"
    assert loai_that({"level2": "03_ghep_giong_that", "op": "ghep_chen"}) == "ghép lời thật"
    assert chong(1, 3, 2, 4) and not chong(1, 2, 2, 3)
    assert cau_co_che("X ở 00:01. Điểm 1 (tỉ lệ 1,0 %; chưa đo lại). Mối nối này bị cắt. Dấu hiệu lệch nhiều nhất: a") == "Mối nối này bị cắt."
    t = {"b1": {"cy1": "đổi giọng", "cy2": "khử ồn"}, "b2": {"cy3": {"c1": "02"}}}
    assert diem_chu_y(t, "b1") == 1 and diem_chu_y(t, "b2") == 0
    assert abs(fleiss([[3, 0], [0, 3], [3, 0]]) - 1.0) < 1e-9
    assert wilson(7, 10).startswith("7/10 = 70.0 %")
    print("khao_sat_req13 selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"chon": chon, "dung": dung, "cham": cham, "selftest": selftest}[sys.argv[1]]()
