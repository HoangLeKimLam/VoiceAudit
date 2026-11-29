# -*- coding: utf-8 -*-
"""k06_xoa_en: bang dai duoi 7b en (b1) tu dai.tsv + LUAT CHON DINH TRUOC (viet 10/11 22:30, truoc khi co so moi; BRIEF §3: >= 2 seed + dai duoi).
  D(b) = trung binh 7b en (b1) qua f03 0,2 / 0,3 / 0,4 / 0,6 / 1 / 2 %.  Nen = trung binh D(vft4v, vft4vs1).
  Ho thanh vien NHAN cho en khi: >= 2 ban hien thuc deu D >= nen + 0,03 VA moi ban o 0,4 %: vu oan en tho 0, da xu ly <= 10 (vft4v 8 + 2).
  Bien the (s1en = S1-en; xf1p / xft = cot xoa en lay TRUOC verify: fuse1' / FT dung rieng) NHAN khi: tren >= 3 ban goc KHONG dung de chon
  (s1en: moi ban tru vft4v) moi dD > 0, trung binh dD >= +0,02, da xu ly <= ban goc + 2.
  Chon: ban goc = ban D cao nhat trong cac ho NHAN (khong co -> vft4v); roi bien the NHAN co trung binh dD lon nhat (neu co). Khong chong 2 bien the.
  python experts/P4/n1011/k06_xoa_en/bang.py          -> markdown
  python experts/P4/n1011/k06_xoa_en/bang.py --chon   -> ten OOF en duoc chon (rong = khong nhan)"""
import os
import re
import sys

import numpy as np

KHO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
T = os.path.join(KHO, "experts", "P4", "cache", "n1011_k06_xoa_en", "dai.tsv")
F03 = ("0.002", "0.003", "0.004", "0.006", "0.01", "0.02")
NEN = ["gt_p4_vft4v_ns004", "gt_p4_vft4vs1_ns004"]
HO = {"soup ft4v· + ft4w (S2, sp2w, S8 soups1)": ["gt_p4_vft4soup_ns004", "gt_p4_k06_xoa_en_sp2w", "gt_p4_vft4soups1_ns004"],
      "soup 3 ft4v + ft4v2 + ft4w (sp3)": ["gt_p4_k06_xoa_en_sp3"],
      "soup seed ft4v (S6 vft4vsp, S9 vft4vsp3)": ["gt_p4_vft4vsp_ns004", "gt_p4_vft4vsp3_ns004"],
      "ft4v2 nhieu thay (S4)": ["gt_p4_vft4v2_ns004"],
      "ft4w": ["gt_p4_vft4w_ns004"],
      "ft4v seed 2 (doi chung, khong vao nen)": ["gt_p4_vft4vs2_ns004"]}
CHAN_DOAN = ["gt_p4_k06_xoa_en_tb4"]                                   # trung binh logit 4 chong: KHONG nop duoc


def oof(b: str) -> str:
    return b[len("gt_p4_"):].removesuffix("_ns004")


BIEN = ("s1en", "xf1p", "xft")


def bien(b: str, k: str) -> str:
    n = oof(b)
    return "gt_p4_" + (n if n.startswith("k06_xoa_en_") else "k06_xoa_en_" + n) + "_" + k


def doc() -> dict:
    d = {}
    for l in open(T, encoding="utf-8") if os.path.exists(T) else []:
        b, f, lang, row = (l.rstrip("\n").split("\t") + ["", "", "", ""])[:4]
        c = [x.strip() for x in row.split("|")]
        if len(c) >= 9:
            m = re.search(r"xử lý (\d+)/", c[2]); t = re.search(r"thô (\d+)/", c[2])
            d[(b, f, lang)] = dict(vu=c[2], xl=int(m.group(1)) if m else None, tho=int(t.group(1)) if t else None, a=float(c[-3]), b=float(c[-2]))
    return d


def D(d, b):
    v = [d.get((b, f, "en")) for f in F03]
    return None if None in v else float(np.mean([x["b"] for x in v]))


def ok_vu(d, b):
    x = d.get((b, "0.004", "en"))
    return x is not None and x["tho"] == 0 and x["xl"] is not None and x["xl"] <= 10


def quyet(d) -> tuple:
    dn = [D(d, b) for b in NEN]
    nen = float(np.mean(dn)) if None not in dn else None
    ho = {}
    for h, bs in HO.items():
        co = [b for b in bs if D(d, b) is not None]
        ho[h] = (co, nen is not None and len(co) >= 2 and all(D(d, b) >= nen + 0.03 and ok_vu(d, b) for b in co))
    bv = {}
    for k in BIEN:
        goc = [b for b in NEN + [b for v in HO.values() for b in v] if not (k == "s1en" and b == NEN[0])]
        cap = [(b, bien(b, k)) for b in goc if D(d, b) is not None and D(d, bien(b, k)) is not None]
        dd = [D(d, v) - D(d, b) for b, v in cap]
        xl = all((d[(v, "0.004", "en")]["xl"] or 0) <= (d[(b, "0.004", "en")]["xl"] or 0) + 2 and ok_vu(d, v) for b, v in cap)
        bv[k] = (cap, dd, len(cap) >= 3 and min(dd) > 0 and float(np.mean(dd)) >= 0.02 and xl)
    return nen, ho, bv


def chon(d) -> str:
    nen, ho, bv = quyet(d)
    nhan = [b for h, (co, ok) in ho.items() if ok for b in co]
    b = max(nhan, key=lambda x: D(d, x)) if nhan else NEN[0]
    tot = [(float(np.mean(dd)), bien(b, k)) for k, (cap, dd, ok) in bv.items() if ok and D(d, bien(b, k)) is not None]
    c = max(tot)[1] if tot else b
    return "" if c == NEN[0] else oof(c)


def md(d) -> str:
    nen, ho, bv = quyet(d)
    bs = list(dict.fromkeys(["gt_p4_fcombo_ns004"] + NEN + [b for v in HO.values() for b in v] + [v for c, _, _ in bv.values() for _, v in c] + CHAN_DOAN
                            + sorted({k[0] for k in d})))
    L = ["| bound | " + " | ".join(f"7b en {float(f):.1%}" for f in F03) + " | **D** | 7a en 0,4 % | vu oan en 0,4 % | vi (b) 7a / 7b 0,4 % |",
         "|---" * (len(F03) + 5) + "|"]
    for b in bs:
        if not any(k[0] == b for k in d):
            continue
        e = [d.get((b, f, "en")) for f in F03]; v = d.get((b, "0.004", "vi")); x = d.get((b, "0.004", "en"))
        Db = D(d, b)
        L.append(f"| {oof(b)}{' (chẩn đoán, không nộp được)' if b in CHAN_DOAN else ''} | " + " | ".join(f"{y['b']:.3f}" if y else "—" for y in e)
                 + (f" | **{Db:.3f}** | " if Db is not None else " | — | ")
                 + (f"{x['a']:.3f} | {x['vu']} | " if x else "— | — | ") + (f"{v['a']:.3f} / {v['b']:.3f} |" if v else "— |"))
    L += ["", f"- Nền D (vft4v, vft4vs1) = {nen:.3f}; ngưỡng nhận họ = nền + 0,03 = {nen + 0.03:.3f}." if nen is not None else "- Nền chưa đủ số."]
    for h, (co, ok) in ho.items():
        L.append(f"- Họ «{h}»: {len(co)} bản có số ({', '.join(f'{oof(b)} {D(d, b):.3f}' for b in co) or '—'}) → **{'NHẬN' if ok else 'không nhận'}**")
    for k, (cap, dd, ok) in bv.items():
        L.append(f"- Biến thể {k} trên {len(cap)} bản gốc: ΔD " + ", ".join(f"{oof(b)} {x:+.3f}" for (b, _), x in zip(cap, dd))
                 + (f" (TB {np.mean(dd):+.3f})" if dd else "") + f" → **{'NHẬN' if ok else 'không nhận'}**")
    c = chon(d)
    L.append(f"- **Chọn cho en:** {c or '(không có — giữ vft4v)'}")
    return "\n".join(L) + "\n"


def selftest() -> None:
    r = lambda b7, xl=8: dict(vu="", xl=xl, tho=0, a=0.85, b=b7)  # noqa: E731
    d = {}
    for b, v in [("gt_p4_vft4v_ns004", 0.40), ("gt_p4_vft4vs1_ns004", 0.42), ("gt_p4_vft4soup_ns004", 0.47), ("gt_p4_k06_xoa_en_sp2w", 0.46)]:
        d.update({(b, f, "en"): r(v) for f in F03})
    assert chon(d) == "vft4soup"                                        # D cao nhat trong ho da nhan
    for b, v in [("gt_p4_vft4v_ns004", 0.43), ("gt_p4_vft4vs1_ns004", 0.45), ("gt_p4_vft4soup_ns004", 0.50)]:   # xft +0,03 tren 3 ban goc
        d.update({(bien(b, "xft"), f, "en"): r(v) for f in F03})
    assert chon(d) == "k06_xoa_en_vft4soup_xft", chon(d)
    d.update({("gt_p4_k06_xoa_en_sp2w", f, "en"): r(0.43) for f in F03})  # ban thu 2 duoi nguong -> ho khong nhan -> goc vft4v
    assert chon(d) == "k06_xoa_en_vft4v_xft", chon(d)
    d.update({(bien("gt_p4_vft4v_ns004", "xft"), f, "en"): r(0.39) for f in F03})  # mot ban am -> bien the khong nhan
    assert chon(d) == "", chon(d)
    print("bang selftest dat")


if __name__ == "__main__":
    if sys.argv[1:2] == ["selftest"]:
        selftest(); raise SystemExit
    d = doc()
    print(chon(d) if sys.argv[1:2] == ["--chon"] else md(d))
