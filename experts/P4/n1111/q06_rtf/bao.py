# -*- coding: utf-8 -*-
"""q06_rtf: gom ket qua do 7a / 7b o int8 -> experts/P4/dem/N1111_Q06_INT8.md; in tom tat (cho ghi_context).
Doc: CD/b3_<ten>.txt (dong (b) / (b1) cua bao_3_dong / _en @ 0,5 %), CD/kc_<ten>.md (kenh_cap_dai, chong A2 <= 20 s),
     experts/P4/dem/N1111_M01_A2_CHONG.md (chong fp cua m01_nen_vi_vft4v), CD/*.log cua cac buoc. Cong DAT TRUOC o CONG (khong doi sau khi co so)."""
from __future__ import annotations

import os
import re
import sys

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
CD = os.path.join(KHO, "experts", "P4", "cache", "n1111_q06")
OUT = os.path.join(KHO, "experts", "P4", "dem", "N1111_Q06_INT8.md")
CHONG_FP = os.path.join(KHO, "experts", "P4", "dem", "N1111_M01_A2_CHONG.md")

# RTF do o q06 (1 luong, cpu-s/s; cpu-s / ung vien) — lanes/P4/nghien_cuu_1111b/q06_rtf.md §1, §3
FT4V, FT2, VERIFY = 0.185, 0.095, 0.0025 * 4
WH = {"fp32": 0.134, "int8": 0.0562}
ZF = {"fp32": 0.170, "int8": 0.139}

CONG = """Cổng đặt trước (seed 0, @ 0,5 %/kênh, so đúng cặp):
- **I8 nền** (vft4vq so với vft4v) và **I8 STACK** (q06_A1qg_vft4vq + A2 so với m01_nen_vi_vft4v + A2): 7a vi ≥ −0,01; 7a en ≥ −0,01; 7b vi / en ≥ −0,02; vu oan (b) ≤ +1; (STACK thêm) Req 10 ghép vi / en ≥ −0,01.
- **G1 cổng p ≥ 0,1** (q06_A1g_vft4v so với m01_nen_vi_vft4v): |Δ 7a vi| ≤ 0,002, vu oan (b) bằng, |Δ Req 10 ghép vi| ≤ 0,005 (chồng A2).
- **G2 whisper int8** (q06_A1qg_vft4v so với q06_A1g_vft4v): điều kiện trước DIEU_KIEN_G2 (Δ logit gộp p99 ≤ 0,5, max ≤ 1,0 trên ứng viên p ≥ 0,1); 7a vi ≥ −0,005; vu oan (b) ≤ +1; Req 10 ghép vi ≥ −0,01."""


def doc(p: str) -> str:
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


def b3(ten: str) -> dict | None:
    t = doc(os.path.join(CD, f"b3_{ten}.txt"))
    b = [l for l in t.split("\n") if l.startswith("| (b) ")]; e = [l for l in t.split("\n") if l.startswith("| (b1)")]
    if not (b and e):
        return None
    c = [x.strip() for x in b[0].strip().strip("|").split("|")]; d = [x.strip() for x in e[0].strip().strip("|").split("|")]
    return {"vu_oan": int(c[1].split("/")[0]), "7a_vi": float(c[-2]), "7b_vi": float(c[-1]), "7a_en": float(d[-2]), "7b_en": float(d[-1])}


def kc(text: str, seed: str) -> dict | None:
    """dong A1+A2≤20s cua mot seed trong md kenh_cap_dai: {vi/en: (7a, 7b, Req10 ghep)}."""
    m = re.search(r"## " + re.escape(seed) + r" \(.*?(?=\n## |\Z)", text, re.S)
    if not m:
        return None
    r = {}
    for l in m.group(0).split("\n"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) >= 7 and c[0] in ("vi", "en") and c[1].startswith("A1+A2"):
            r[c[0]] = (float(c[2]), float(c[3]), float(c[5]))
    return r if len(r) == 2 else None


def main() -> None:
    names = ["vft4v", "vft4vq", "m01_nen_vi_vft4v", "q06_A1g_vft4v", "q06_A1qg_vft4v", "q06_A1_vft4vq", "q06_A1qg_vft4vq", "q06_ZAqg_vft4vq"]
    B = {n: b3(n) for n in names}
    K = {"m01_nen_vi_vft4v": kc(doc(CHONG_FP), "m01_nen_vi_vft4v")}
    for n in names[3:]:
        K[n] = kc(doc(os.path.join(CD, f"kc_{n}.md")), n)
    L = [f"# N1111 Q06 — 7a / 7b ở INT8 (FT-4v dựng đúng 12 tầng) + G1 cổng p ≥ 0,1 + G2 whisper int8 (seed 0, @ 0,5 %)", "",
         "Mã `experts/P4/n1111/q06_rtf/` (int8_ft4v.py, thanh_vien.py, bao.py); nghiên cứu `lanes/P4/nghien_cuu_1111b/q06_rtf.md`. Job tự ghi, Claude chưa đọc lại.",
         "INT8 = thân XLS-R int8 động → hs[0] → FT-4v 12 tầng int8 (như sản phẩm sau khi sửa _l6). TCN-reg, khung z, đầu cả tệp vẫn từ khung fp32 có sẵn (giới hạn: chỉ nhánh FT-4v int8).",
         "verify_v1 học lại trên p6 int8 (cham_bo_moi --cham-nat, như vft4v học trên p6 fp) ⇒ cấu hình «học và chạy cùng int8».", "", CONG, ""]
    L += ["## Lệch điểm khung FT-4v int8 so với OOF fp", "", doc(os.path.join(CD, "gop_i8.txt")).strip(), ""]
    L += ["## Bảng 3 dòng @ 0,5 % ((b) vi không VSS, (b1) en)", "", "| bản | vu oan (b) | 7a vi | 7b vi | 7a en | 7b en | STACK (+A2 ≤ 20 s) 7a vi / Req10 ghép vi | 7a en / Req10 ghép en |", "|---|---|---|---|---|---|---|---|"]
    for n in names:
        b, k = B[n], K.get(n)
        if b is None:
            L.append(f"| {n} | (thiếu) | | | | | | |"); continue
        ks = (f"{k['vi'][0]:.3f} / {k['vi'][2]:.3f} | {k['en'][0]:.3f} / {k['en'][2]:.3f}") if k else "— | —"
        L.append(f"| {n} | {b['vu_oan']} | {b['7a_vi']:.3f} | {b['7b_vi']:.3f} | {b['7a_en']:.3f} | {b['7b_en']:.3f} | {ks} |")

    def i8(a, r, ka=None, kr=None):
        if not (a and r):
            return "THIẾU", ""
        ok = (a["7a_vi"] >= r["7a_vi"] - 0.01 and a["7a_en"] >= r["7a_en"] - 0.01 and a["7b_vi"] >= r["7b_vi"] - 0.02 and a["7b_en"] >= r["7b_en"] - 0.02
              and a["vu_oan"] <= r["vu_oan"] + 1)
        if ka is not None or kr is not None:
            ok = ok and bool(ka and kr) and ka["vi"][2] >= kr["vi"][2] - 0.01 and ka["en"][2] >= kr["en"][2] - 0.01
        return ("ĐẠT" if ok else "BẠI"), f"7a vi {a['7a_vi'] - r['7a_vi']:+.3f}, 7a en {a['7a_en'] - r['7a_en']:+.3f}, 7b vi {a['7b_vi'] - r['7b_vi']:+.3f}, 7b en {a['7b_en'] - r['7b_en']:+.3f}, vu oan {a['vu_oan'] - r['vu_oan']:+d}"
    v = {}
    v["I8 nền"] = i8(B["vft4vq"], B["vft4v"])
    v["I8 STACK"] = i8(B["q06_A1qg_vft4vq"], B["m01_nen_vi_vft4v"], K.get("q06_A1qg_vft4vq"), K.get("m01_nen_vi_vft4v"))
    a, r, ka, kr = B["q06_A1g_vft4v"], B["m01_nen_vi_vft4v"], K.get("q06_A1g_vft4v"), K.get("m01_nen_vi_vft4v")
    if a and r and ka and kr:
        ok = abs(a["7a_vi"] - r["7a_vi"]) <= 0.002 and a["vu_oan"] == r["vu_oan"] and abs(ka["vi"][2] - kr["vi"][2]) <= 0.005
        v["G1"] = ("ĐẠT" if ok else "BẠI", f"Δ 7a vi {a['7a_vi'] - r['7a_vi']:+.3f}, vu oan {a['vu_oan'] - r['vu_oan']:+d}, Δ Req10 ghép vi {ka['vi'][2] - kr['vi'][2]:+.3f}")
    else:
        v["G1"] = ("THIẾU", "")
    dk = "DIEU_KIEN_G2 DAT" in doc(os.path.join(CD, "dlogit.txt"))
    a, r, ka, kr = B["q06_A1qg_vft4v"], B["q06_A1g_vft4v"], K.get("q06_A1qg_vft4v"), K.get("q06_A1g_vft4v")
    if a and r and ka and kr:
        ok = dk and a["7a_vi"] >= r["7a_vi"] - 0.005 and a["vu_oan"] <= r["vu_oan"] + 1 and ka["vi"][2] >= kr["vi"][2] - 0.01
        v["G2"] = ("ĐẠT" if ok else "BẠI", f"điều kiện Δ logit {'đạt' if dk else 'BẠI'}; Δ 7a vi {a['7a_vi'] - r['7a_vi']:+.3f}, vu oan {a['vu_oan'] - r['vu_oan']:+d}, Δ Req10 ghép vi {ka['vi'][2] - kr['vi'][2]:+.3f}")
    else:
        v["G2"] = ("THIẾU", "")
    L += ["", "## Cổng", ""] + [f"- **{k}: {x[0]}** — {x[1]}" for k, x in v.items()]
    L += ["", "## Gộp thành viên (số đỉnh thay / bỏ qua vì cổng / khớp lệch 1–2 khung / thiếu)", "", "```", doc(os.path.join(CD, "gop.log")).strip(), "```",
          "", "## Δ logit gộp whisper int8 − fp32", "", "```", doc(os.path.join(CD, "dlogit.txt")).strip(), "```"]
    # RTF cuoi: ung vien / s sau cong tren nen int8 (tile) x chi phi / ung vien; nen theo hai cau hinh
    t = doc(os.path.join(CD, "tile.txt")); m = re.search(r"TILE vft4vq g 0\.1: .*?ung vien/s TB ([\d.]+) -> ([\d.]+) \(p90 ([\d.]+) -> ([\d.]+)\)", t)
    L += ["", "## RTF cuối (4 nhân = 1 luồng / 4; số 1 luồng đo q06 trên máy tải 34–45)", ""]
    if m:
        r0, rg, p0, pg = map(float, m.groups())
        wh, zf = rg * WH["int8"] / 4, rg * ZF["fp32"] / 4
        for ten, nen in (("(a) FT-4v THAY FT-2 cho mọi lane", (FT4V - FT2 + VERIFY) / 4), ("(b) GIỮ FT-2, FT-4v nhánh riêng", (FT4V + VERIFY) / 4)):
            L.append(f"- {ten}: nền {nen:.4f} + A1 int8 cổng 0,1 {wh:.4f} (p90 {pg * WH['int8'] / 4:.4f}) = **{nen + wh:.4f}**; + Zipformer fp32 cổng {zf:.4f} = **{nen + wh + zf:.4f}** (ngân sách 0,06)")
        L.append(f"- ứng viên / s (tệp vi gốc, nền vft4vq): {r0:.3f} → {rg:.3f} sau cổng; A1 fp32 không cổng sẽ là {r0 * WH['fp32'] / 4:.4f}")
    else:
        L.append("- thiếu tile.txt")
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join([l for l in L if l.startswith("- **") or l.startswith("- (a)") or l.startswith("- (b)")]))


if __name__ == "__main__":
    sys.exit(main())
