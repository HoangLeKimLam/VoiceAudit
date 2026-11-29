# -*- coding: utf-8 -*-
"""Bao so tieng Viet 3 dong theo nguon VSS (P0 23/10, tra loi de xuat VSS cua P4). CHI DOC OOF; khong ghi gi vao kho,
tru tep --out neu ban dua (dat trong experts/P4/, moi lan chay mot ten rieng).
  (a) toan bo   : nhu ghep_thu - nguong dat tu tep that moi nguon, cham moi tep
  (b) khong VSS : nguong dat tu tep that KHONG VSS, cham moi tep khong co nguon vss (ca tep that lan tep sua)
  (c) rieng VSS : voi nguong cua (b): tep that VSS bi vu oan 03 (co dong ghep / xoa) = bo thu «kenh chua gap» (mot kenh),
                  kem chi so tren cac tep VSS (that + sua) de thay do bat tren kenh nay (chuyen gia khong duoc ha vu oan bang cach bo qua ca kenh)
Diem van hanh mac dinh = ngan sach muc tieu 0,5 %/kenh (ngansach3: f03 0.005, freg 0.005, fh 0.0025); --F = params cua thresholds_v9F.json.
Vu oan 03 = tep that tieng Viet (expected 01, final khac 04) co dong loai ghep / xoa (req_check.row_type), nhu ghep_thu.evaluate.
OOF: mac dinh OOF he thong (params.bound = fuse1, params.heads = h2). Chuyen gia moi: chay ghep_thu --name p4_<ten> --col ... nhu thuong le
  (tao .tmp_v6/cache/boundary_oof_gt_p4_<ten>.pkl), roi chay tep nay voi --bound gt_p4_<ten> (them --heads gt_p4_<ten> neu co --head).
NANG (~1-2 GB, nap OOF 2 lan noi tiep) - chay qua khoa chung (Linux; Windows thay .venv/bin/python bang .venv/Scripts/python.exe):
  bash .tmp_v6/wf/run_serial.sh .venv/bin/python -X utf8 -B experts/P4/bao_3_dong.py [--F] [--bound gt_p4_<ten>] [--out experts/P4/<ten>.md]"""
import argparse
import gc
import json
import os
import sys

BASE = os.environ.get("VA_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, BASE)

from v6.boundary import fuse9 as F9  # noqa: E402
from v6.boundary import fusion as F  # noqa: E402
from v6.natural import req_check as RC  # noqa: E402

KEYS = ("1", "2", "3", "4", "7a", "7b")


def dem(recs: list, chon) -> tuple:
    """(vu oan ghep+xoa, so tep that, so tep co dong ghep, so tep co dong xoa) tren tep that tieng Viet duoc chon."""
    that = [r for r in recs if r["set"] == "v6natvi" and r["expected"] == "01" and r["final"] != "04" and chon(r["id"])]
    loai = [{RC.row_type(x) for x in r["rows"]} for r in that]
    return (sum(bool(t & {"ghep", "xoa"}) for t in loai), len(that), sum("ghep" in t for t in loai), sum("xoa" in t for t in loai))


def chi_so(recs: list) -> dict:
    m = RC.metrics([r for r in recs if r["set"] == "v6natvi"])
    return {k: float(m.get(k, float("nan"))) for k in KEYS}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--F", action="store_true", help="diem van hanh F thay cho ngan sach 0,5 %%/kenh")
    ap.add_argument("--bound", default=None, help="tag OOF khung (mac dinh params.bound = fuse1); chuyen gia moi: gt_<ten> do ghep_thu --col tao ra")
    ap.add_argument("--heads", default=None, help="tag dau ca tep (mac dinh params.heads = h2); gt_<ten> neu ghep_thu co --head")
    ap.add_argument("--f03", type=float, default=0.005, help="(09/11) ngan sach rieng kenh 03 cua P4 (freg / fh giu ngansach3)")
    ap.add_argument("--out", default=None, help="ghi bang markdown ra tep nay (moi lan chay mot ten rieng, vd experts/P4/<ten>_ns3.md)")
    a = ap.parse_args()
    thr = json.load(open(os.path.join(BASE, ".tmp_v6", "results", "thresholds_v9F.json"), encoding="utf-8"))
    p = thr["params"]
    op = {k: p.get(k, 0.0) for k in ("f03", "freg", "fh", "ftts", "fspl", "snap", "typed")}
    if not a.F:
        op.update(f03=a.f03, freg=0.005, fh=0.0025)
    tag, heads = a.bound or p.get("bound", "fuse1"), a.heads or p.get("heads", "h2")
    run = lambda c: c.records(op["f03"], op["freg"], op["fh"], op["ftts"], fspl=op["fspl"], snap=op["snap"], typed=op["typed"])  # noqa: E731

    ctx = F9.Ctx9(tag, tag, heads, F.NAT_SETS)
    recs = run(ctx)
    a_fa, a_m = dem(recs, lambda i: True), chi_so(recs)
    del ctx, recs
    gc.collect()

    ctx = F9.Ctx9(tag, tag, heads, F.NAT_SETS, drop_real_src=("vss",))
    recs = run(ctx)
    src = {i: str(ctx.items[i]["meta"].get("source")) for i in ctx.ids}
    khong = [r for r in recs if src[r["id"]] != "vss"]
    b_fa, b_m = dem(khong, lambda i: True), chi_so(khong)
    c_fa = dem(recs, lambda i: src[i] == "vss")
    c_m = chi_so([r for r in recs if src[r["id"]] == "vss"])     # do bat tren tep VSS (that + sua) o nguong cua (b)

    pct = lambda t: f"{t[0]}/{t[1]} = {100 * t[0] / max(t[1], 1):.1f} %"  # noqa: E731
    ten = "F (thresholds_v9F.json)" if a.F else ("ngân sách 0,5 %/kênh (ngansach3)" if a.f03 == 0.005 else f"ngansach3, kênh 03 = {a.f03:.2%}/kênh")
    L = [f"# Số tiếng Việt 3 dòng — {ten}; OOF {tag} / {heads}; op = {op}; tệp ngưỡng làm {thr.get('made', '?')}", "",
         "| dòng | vu oan 03 (ghép + xoá) trên tệp thật | tệp có dòng ghép | tệp có dòng xoá | Req 1 | Req 2 | Req 3 | Req 4 | 7a | 7b |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for lab, fa, m in (("(a) toàn bộ", a_fa, a_m), ("(b) không VSS", b_fa, b_m)):
        L.append(f"| {lab} | {pct(fa)} | {fa[2]} | {fa[3]} | " + " | ".join(f"{m[k]:.3f}" for k in KEYS) + " |")
    L.append(f"| (c) riêng VSS (tệp VSS thật + sửa) với ngưỡng của (b) | {pct(c_fa)} | {c_fa[2]} | {c_fa[3]} | "
             + " | ".join(f"{c_m[k]:.3f}" for k in KEYS) + " |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8", newline="\n").write(txt)
        print("->", a.out)


if __name__ == "__main__":
    main()
