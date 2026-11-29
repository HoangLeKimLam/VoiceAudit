"""Chấm chung ứng viên K1 (f:/CODING/Voiceaudit_ai002/CHAM_CHUNG_P1_2611.md), chạy GPU khi chấm (k1_gpu.py, ưu tiên Idle, 2 luồng CPU).
  t1  <uv>  : T1.x CỦA NHÓM data_labels/v6/k1axes/v2 bằng bộ chạy và bộ chấm `judge` của nhóm (v6.coverage.k1_axes.run), tag p1chung_<uv>
  that <uv> : ghi âm thật p1_tunhien_v1 fold(base) ≤ 2 → .tmp_v6/results/p1chung_that_<uv>.jsonl (ghi nối tiếp, chạy lại bỏ qua tệp đã có)
  tom <uv>  : so <uv> với goc: theo hàng T1.x (đúng / tổng), chặn oan tệp thật vi / en, danh sách tệp đổi chặn ↔ nhận
uv = goc | B1 | C12 | D1 | N2 | ECAPA (ung_vien_k1.py). Không sửa vaudit/k1.py.

  set K1_GPU=1; D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/cham_chung.py t1 goc
"""
from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path[:0] = [ROOT, HERE, os.path.join(ROOT, "experts", "P1", "build_cond")]
V6, RES = os.path.join(ROOT, "data_labels", "v6"), os.path.join(ROOT, ".tmp_v6", "results")
BO_THAT = "p1_tunhien_v1"
ONLY = "tinhieu.,nguoi.,loai.,dinhdang.,bitrate.,tanso.,dosau.,kenh."      # mọi ca không dài; ứng viên DSP có thể đổi bất kỳ ca nào


def chuan_bi(uv: str):
    from vaudit import k1
    if os.environ.get("K1_GPU") == "1":
        import k1_gpu
        k1_gpu.bat()
    import ung_vien_k1
    ung_vien_k1.ap(uv, k1, "cuda" if os.environ.get("K1_GPU") == "1" else "cpu")
    return k1


def t1(uv: str) -> None:
    p = os.path.join(RES, f"k1_axes_p1chung_{uv}.json")
    if os.path.exists(p):
        raise SystemExit(f"Đã có {p}; không ghi đè (mỗi cấu hình chấm một lần)")
    chuan_bi(uv)
    from v6.coverage import k1_axes as K
    K.run(only=ONLY, tag=f"p1chung_{uv}")


def that(uv: str) -> None:
    from cham_dieu_kien import fold
    k1 = chuan_bi(uv)
    d = os.path.join(V6, BO_THAT)
    out = os.path.join(RES, f"p1chung_that_{uv}.jsonl")
    xong = {json.loads(x)["file"] for x in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    cs = [c for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8")) if fold(c["base"]) <= 2 and c["file"] not in xong]
    with open(out, "a", encoding="utf-8") as fh:
        for i, c in enumerate(cs):
            thu = 0
            r = k1.check(os.path.join(d, c["file"]))
            while thu < 2 and any("không đọc được" in x for x in r["reasons"]):   # 2.37c: ffprobe hỏng tạm thời (tệp thật đều là wav đọc được)
                thu += 1
                time.sleep(2)
                r = k1.check(os.path.join(d, c["file"]))
            fh.write(json.dumps({"file": c["file"], "mong_doi": c["mong_doi"], "decision": r["decision"], "reasons": r["reasons"],
                                 "warnings": r["warnings"], "thu_lai": thu}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(uv, i, len(cs), c["file"], r["decision"], flush=True)


def _pct(k: int, n: int) -> str:
    from cham_dieu_kien import pct
    return pct(k, n)


def tom(uv: str) -> None:
    import theo_hang as TH
    L = [f"# Chấm chung: {uv} so với goc (K1 hiện tại) — T1.x nhóm k1axes/v2 + p1_tunhien_v1 dev", ""]
    a = json.load(open(os.path.join(RES, "k1_axes_p1chung_goc.json"), encoding="utf-8"))
    b = json.load(open(os.path.join(RES, f"k1_axes_p1chung_{uv}.json"), encoding="utf-8"))
    A, B = {r["file"]: r for r in a}, {r["file"]: r for r in b}
    hang = sorted({TH.hang_cua(r["ca"]) for r in a})
    L += ["| hàng | n | goc đúng | " + uv + " đúng |", "|---|---|---|---|"]
    for h in hang:
        fs = [f for f in A if TH.hang_cua(A[f]["ca"]) == h and f in B]
        L.append(f"| {h} | {len(fs)} | {sum(A[f]['ok'] for f in fs)} | {sum(B[f]['ok'] for f in fs)} |")
    tot = [f for f in A if f in B]
    L += [f"| **tổng** | {len(tot)} | {sum(A[f]['ok'] for f in tot)} | {sum(B[f]['ok'] for f in tot)} |", "",
          "Ca đổi đúng → sai: " + ", ".join(f for f in tot if A[f]["ok"] and not B[f]["ok"])[:1500], "",
          "Ca đổi sai → đúng: " + str(sum(not A[f]["ok"] and B[f]["ok"] for f in tot)), ""]
    ra = {json.loads(x)["file"]: json.loads(x) for x in open(os.path.join(RES, "p1chung_that_goc.jsonl"), encoding="utf-8")}
    rb = {json.loads(x)["file"]: json.loads(x) for x in open(os.path.join(RES, f"p1chung_that_{uv}.jsonl"), encoding="utf-8")}
    hong = [f for f in rb if any("không đọc được" in x for x in rb[f]["reasons"])]
    if hong:
        raise SystemExit(f"{uv}: {len(hong)} tệp thật «không đọc được» (lỗi hạ tầng, 2.37c) — chạy lại `that {uv}`, không tóm")
    fs = [f for f in ra if f in rb and ra[f]["mong_doi"] == "accept"]
    L += ["| tệp thật v1 dev (đáp án nhận) | n | goc 04 | " + uv + " 04 |", "|---|---|---|---|"]
    for lg in ("vi", "en"):
        g = [f for f in fs if f.startswith(lg)]
        L.append(f"| {lg} | {len(g)} | {_pct(sum(ra[f]['decision'] == '04' for f in g), len(g))} | {_pct(sum(rb[f]['decision'] == '04' for f in g), len(g))} |")
    L += ["", "Đổi nhận → chặn: " + ", ".join(f for f in fs if ra[f]["decision"] != "04" and rb[f]["decision"] == "04"),
          "Đổi chặn → nhận: " + ", ".join(f for f in fs if ra[f]["decision"] == "04" and rb[f]["decision"] != "04")]
    out = os.path.join(RES, f"CHAM_CHUNG_{uv}.md")
    open(out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"t1": t1, "that": that, "tom": tom}[sys.argv[1]](sys.argv[2])
