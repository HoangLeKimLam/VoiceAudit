# -*- coding: utf-8 -*-
"""i8_zb (12/11; P0 A3: cham chinh thuc chay int8): ZB (Zip = TB zip m01 + zipaug q07) tren NEN INT8, dung y nhu q06_i8_day/day.py dung REF int8.
ZB chi doi cot 0 cua tep vi tu nhien goc (nhu r3.zb); W chi cham tep en, X0 chi cot 1 (day.day) => i8zb_<s> = q06i8d_<s> voi cot 0 tep vi
lay tu thanh_vien.gop(nen int8, wh + zb, g 0,1): cung cong G1, cung khop dinh +-1 / +-2 khung, cung hang so z tinh tren nen int8 nhu REF int8.
Chi import / goi lai ma co san (thanh_vien, wx); khong sua tep nao. Tham so co dinh (g 0,1, lam 0,5, khop +-2) = day.py.
  kiem : (1) wh + zb, nen fp, g 0, ghep vao q02_zwx -> phai TRUNG n1112_r3_dieukien_zb_<s>; (2) wh + zf, nen int8, g 0,1 -> phai TRUNG q06i8d_zw_<s>q
  dung : -> oof/i8zb_<s>.pkl + dem dinh nen int8 khong khop bang ung vien (REF va ZB)
  bao  : 4 arm (REF int8 = tham chieu Δ, ZB int8, REF fp, ZB fp), giai ma A2X, 3 dong vi + en -> dem/N1112_I8_ZB.md
  ve   : chi dung lai md tu cache/n1112_i8_zb/bao.pkl"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
from experts.P4 import common as C  # noqa: E402
from experts.P4.n1111.m01_nen_vi import a1 as A1  # noqa: E402
from experts.P4.n1111.q06_rtf import thanh_vien as TV  # noqa: E402

SEEDS = ("vft4v", "vft4vs1", "vft4vs2"); G = 0.1
CD = os.path.join(C.P4, "cache", "n1112_i8_zb"); OUT_MD = os.path.join(C.DEM, "N1112_I8_ZB.md")
ZAUG = os.path.join(C.P4, "cache", "n1111_q07_dieukien", "pred_zipaug.npy")
_nm = TV.nap_mem
TV.nap_mem = lambda ten: 0.5 * (_nm("zf") + np.load(ZAUG)) if ten == "zb" else _nm(ten)   # zb = TB(zip, zipaug) nhu r3.nap_tu_nhien
ARMS = (("REF int8", "gt_p4_q06i8d_{s}_ns005"), ("ZB int8", "gt_p4_i8zb_{s}_ns005"), ("REF fp", "gt_p4_q02_zwxx0_{s}_ns005"), ("ZB fp", "gt_p4_n1112_r3_zb_{s}_ns005"))
# so da cong bo (N1111_Q06_I8_DAY.md, N1112_R3_DIEUKIEN_ZB.md): 7a vi (b), Req 10 ghep vi, Req 10 ghep en -> kiem tai lap bao
CU = {"REF int8": {"vft4v": (0.799, 0.689, 0.799), "vft4vs1": (0.786, 0.669, 0.789), "vft4vs2": (0.780, 0.633, 0.789)},
      "REF fp": {"vft4v": (0.803, 0.696, 0.813), "vft4vs1": (0.799, 0.681, 0.800), "vft4vs2": (0.793, 0.650, 0.784)},
      "ZB fp": {"vft4v": (0.816, 0.707, 0.813), "vft4vs1": (0.801, 0.686, 0.800), "vft4vs2": (0.788, 0.652, 0.784)}}


def nap(ten: str) -> dict:
    return pickle.load(open(os.path.join(C.OOF_DIR, f"{ten}.pkl"), "rb"))


def la_vi(it) -> bool:
    return it is not None and it["meta"].get("lang") == "vi" and it["set"] in C.NAT and it["cfg"] == "goc"   # = dieu kien cua thanh_vien.gop


def ghep(base: str, zw: str, ra: str) -> str:
    """base voi cot 0 tep vi tu nhien goc lay tu zw (nhu r3.zb lay q02_zwx thay dong vi)."""
    items = C.items_nat(); b, z = nap(base), nap(zw)
    for i in b:
        if la_vi(items.get(i)):
            s = np.asarray(b[i], np.float32).copy(); s[:, 0] = np.asarray(z[i], np.float32)[:, 0]; b[i] = s
    return C.save_oof(ra, b)


def maxd(x: str, y: str) -> tuple:
    a, b = nap(x), nap(y)
    d = {i: float(np.abs(a[i].astype(np.float32) - b[i].astype(np.float32)).max()) for i in b if i in a}
    return max(d.values()), sum(v > 1e-3 for v in d.values()), len(set(a) ^ set(b))


def dem(nen: str, mem: list, g: float) -> dict:
    """tach 'thieu' cua thanh_vien.gop: dinh nen khong khop bang ung vien trong +-2 khung / khop nhung o bang khong ok (thieu thanh vien, p nen <= 2e-4)."""
    tab = pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb")); items = C.items_nat(); v = nap(nen)
    pv = np.array([float(v[i][t, 0]) if (i in v and t < len(v[i])) else np.nan for i, t in zip(tab["id"], tab["t"])])
    ok = (pv > 2e-4) & np.all([~np.isnan(TV.nap_mem(t)) for t in mem], 0)
    key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
    n = dict(dinh=0, dinh_qua_cong=0, khong_khop=0, khong_khop_qua_cong=0, khong_ok=0, khong_ok_qua_cong=0)
    for i, s in v.items():
        if not la_vi(items.get(i)):
            continue
        c0 = np.asarray(s, np.float32)[:, 0]
        for t in A1.dinh(c0):
            q = int(c0[t] >= g); n["dinh"] += 1; n["dinh_qua_cong"] += q
            k = next((key[(i, int(t) + d)] for d in (0, 1, -1, 2, -2) if (i, int(t) + d) in key), None)
            x = "khong_khop" if k is None else "khong_ok" if not ok[k] else None
            if x:
                n[x] += 1; n[x + "_qua_cong"] += q
    return n


def kiem(a) -> None:
    os.makedirs(CD, exist_ok=True)
    assert len(np.load(ZAUG)) == len(pickle.load(open(os.path.join(A1.CD, "ung.pkl"), "rb"))["id"]), "pred_zipaug khong cung bang ung vien m01"
    res, ok = {}, True
    for s in a.seeds:
        TV.gop(s, ["wh", "zb"], 0.0, f"i8zb_kiemfp_zw_{s}")
        ghep(f"q02_zwx_{s}", f"i8zb_kiemfp_zw_{s}", f"i8zb_kiemfp_{s}")
        d1 = maxd(f"i8zb_kiemfp_{s}", f"n1112_r3_dieukien_zb_{s}")
        nr = TV.gop(f"{s}q", ["wh", "zf"], G, f"i8zb_kiemref_zw_{s}q")
        d2 = maxd(f"i8zb_kiemref_zw_{s}q", f"q06i8d_zw_{s}q")
        res[s] = dict(zb_fp=d1, ref_i8=d2, n_ref=nr); ok &= all(d[0] <= 1e-3 and d[2] == 0 for d in (d1, d2))
        print(f"kiem {s}: ZB fp vs n1112_r3_dieukien_zb max|Δ| {d1[0]:.2e} ({d1[1]} tep > 1e-3, lech tap {d1[2]}); "
              f"REF int8 zw vs q06i8d_zw max|Δ| {d2[0]:.2e} ({d2[1]} tep, lech tap {d2[2]})", flush=True)
    json.dump(res, open(os.path.join(CD, "kiem.json"), "w"))
    print("KIEM_I8ZB_DAT" if ok else "KIEM_I8ZB_BAI"); sys.exit(0 if ok else 1)


def dung(a) -> None:
    os.makedirs(CD, exist_ok=True); res = {}
    for s in a.seeds:
        n = TV.gop(f"{s}q", ["wh", "zb"], G, f"i8zb_zw_{s}q")
        res[s] = dict(gop=n, dem_zb=dem(f"{s}q", ["wh", "zb"], G), dem_ref=dem(f"{s}q", ["wh", "zf"], G),
                      ra=ghep(f"q06i8d_{s}", f"i8zb_zw_{s}q", f"i8zb_{s}"))
        assert res[s]["dem_zb"]["khong_khop"] + res[s]["dem_zb"]["khong_ok"] == n["thieu"], "dem khong khop 'thieu' cua thanh_vien.gop"
        print(f"dung {s}: {res[s]}", flush=True)
    json.dump(res, open(os.path.join(CD, "dung.json"), "w"), ensure_ascii=False)


def bao(a) -> None:
    from experts.P4.n1111.q02_req10_en import wx
    os.makedirs(CD, exist_ok=True)
    wx.ARMS = tuple(("STACK" if k == 0 else nm, b, "A2X") for k, (nm, b) in enumerate(ARMS))
    R, RW, _db, _bd = {}, {}, wx.do_bound, wx.ba_dong
    wx.do_bound = lambda b, gms, limit=0: R.setdefault(b, _db(b, gms, limit))

    def bd(b, gm, f, langs=None):
        rows, so = _bd(b, gm, f, ("vi", "en")); RW[b] = rows; return rows, so
    wx.ba_dong = bd
    tmp = os.path.join(CD, "wx_bao.md")
    wx.bao(argparse.Namespace(seeds=a.seeds, limit=0, smoke=False, out=tmp, ba=True, dai=False))
    pickle.dump(dict(R=R, RW=RW, seeds=a.seeds), open(os.path.join(CD, "bao.pkl"), "wb"))
    ve(a)


def ve(a) -> None:
    from experts.P4.n1111.m05_req10 import kenh_cap_dai as KCD
    P = pickle.load(open(os.path.join(CD, "bao.pkl"), "rb")); R, RW, S = P["R"], P["RW"], P["seeds"]
    kj = json.load(open(os.path.join(CD, "kiem.json"))); dj = json.load(open(os.path.join(CD, "dung.json")))
    x = lambda nm, s, lg: R[dict(ARMS)[nm].format(s=s)][("A2X", 0.005, lg)]  # noqa: E731

    def ba(nm, s, lg="vi"):   # {(a)|(b)|(c)|...: o} tu bang 3 dong
        return {r.split("|")[1].strip().split(" ")[0]: [c.strip() for c in r.split("|")] for r in RW[dict(ARMS)[nm].format(s=s)][lg] if r.startswith("| (")}
    L = [f"# N1112 I8 ZB — ZB (Zip = TB zip m01 + zipaug q07) ở INT8 vs REF int8, chồng đầy đủ ZW/ZB + X0 + W + X, giải mã A1 + A2X, 3 seed @ 0,5 % ({time.strftime('%d/%m %H:%M')})", "",
         "**REF int8** = `gt_p4_q06i8d_<s>_ns005` (N1111_Q06_I8_DAY.md). **ZB int8** = `gt_p4_i8zb_<s>_ns005` = `oof/q06i8d_<s>.pkl` với cột ghép tệp vi tự nhiên gốc thay bằng "
         "`thanh_vien.gop(nền int8 <s>q, thành viên wh + zb, g 0,1)`, zb = TB(zip m01, zipaug q07) (đúng r3 ZB). Như REF int8: thân XLS-R + FT-4v int8 (verify_v1 học lại trên int8), "
         "thành viên whisper A1 / Zipformer fp32 giữ nguyên mô hình + điểm ứng viên, λ 0,5, hằng số z tính lại trên nền int8 (tệp thật vi không VSS fold khác), cổng G1 p nền ≥ 0,1, "
         "đỉnh nền int8 khớp bảng ứng viên ±1 / ±2 khung, W (en) và X0 (cột xoá) lấy y nguyên của REF int8. Ngưỡng `ghep_thu` đặt trên điểm int8. **REF fp / ZB fp** = "
         "`gt_p4_q02_zwxx0` / `gt_p4_n1112_r3_zb` (để so). vi = (b) không VSS trừ khi ghi (a) / (c); en = toàn bộ naten; Δ so **REF int8 cùng seed**, SE bootstrap 2 000 theo tệp. "
         "Mã `experts/P4/n1112/i8_zb/i8zb.py`; tham số cố định theo `day.py`, không chọn sau khi thấy số.", "", "## Kiểm tái lập", ""]
    for s in S:
        k = kj[s]
        L.append(f"- {s}: ZB dựng lại trên nền fp vs `n1112_r3_dieukien_zb_{s}` max|Δ| {k['zb_fp'][0]:.1e} ({k['zb_fp'][1]} tệp > 1e-3); "
                 f"REF int8 dựng lại (wh + zf) vs `q06i8d_zw_{s}q` max|Δ| {k['ref_i8'][0]:.1e} ({k['ref_i8'][1]} tệp)")
    for nm in CU:
        hit = [all(abs(round(v, 3) - c) < 6e-4 for v, c in zip((x(nm, s, "vi")["7a"], x(nm, s, "vi")["10g"], x(nm, s, "en")["10g"]), CU[nm][s])) for s in S]
        L.append(f"- {nm}: 7a vi / Req 10 ghép vi / en tính lại khớp số đã công bố (3 chữ số) ở {sum(hit)}/{len(S)} seed")
    L += ["", "## Đỉnh nền int8 không có trong bảng ứng viên (dựng trên fp) — xử lý như day.py", "",
          "Đỉnh nền int8 không có đúng khung trong bảng → khớp ô bảng lệch ±1 rồi ±2 khung; không khớp hoặc ô không đủ thành viên → giữ điểm nền (không đổi). "
          "Đỉnh p < 0,1 (cổng G1) giữ điểm nền.", "",
          "| seed | bản | đỉnh vi (≥ 0,1) | thay đúng khung | khớp ±1 | khớp ±2 | bị cổng G1 | không khớp ±2 (≥ 0,1) | khớp nhưng thiếu thành viên (≥ 0,1) |", "|---|---|---|---|---|---|---|---|---|"]
    for s in S:
        g = dj[s]["gop"]
        for b in ("ref", "zb"):
            d = dj[s][f"dem_{b}"]
            gg = g if b == "zb" else kj[s]["n_ref"]
            L.append(f"| {s} | {'ZB' if b == 'zb' else 'REF'} | {d['dinh']} ({d['dinh_qua_cong']}) | {gg.get('thay', '-')} | {gg.get('khop1', '-')} | {gg.get('khop2', '-')} | {gg.get('cong_bo', '-')} | "
                     f"{d['khong_khop']} ({d['khong_khop_qua_cong']}) | {d['khong_ok']} ({d['khong_ok_qua_cong']}) |")
    L += ["", "## Tóm tắt @ 0,5 % theo seed", "",
          "| seed | arm | 7a vi (a) / **(b)** / (c) | 7b vi | Req 10 ghép vi (Δ, SE) | Req 10 xoá vi (Δ) | Req 11 ghép vi | vu oan (b) tệp ghép / xoá (03) | 7a en | 7b en | Req 10 ghép en (Δ, SE) | Req 10 xoá en | Req 11 en | vu oan en ghép / 03 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    T = {}
    for s in S:
        fold = R[dict(ARMS)["REF int8"].format(s=s)]["fold"]
        for nm, _ in ARMS:
            v, e, r0v, r0e, b3 = x(nm, s, "vi"), x(nm, s, "en"), x("REF int8", s, "vi"), x("REF int8", s, "en"), ba(nm, s)
            dv = KCD.dsel(v["per"], r0v["per"], fold); de = KCD.dsel(e["per"], r0e["per"], fold)
            a7 = [float(b3[k][9]) for k in ("(a)", "(b)", "(c)")]; vg, vx = int(b3["(b)"][3]), int(b3["(b)"][4])
            T[(s, nm)] = dict(a7=a7, b7=v["7b"], g10=v["10g"], x10=v["10x"], r11=v["11g"], vg=vg, vx=vx, v03=v["v03"], e7a=e["7a"], e7b=e["7b"], eg10=e["10g"], ex10=e["10x"], er11=e["11g"], evg=e["vg"], ev03=e["v03"])
            ref = nm == "REF int8"
            L.append(f"| {s} | {nm} | {a7[0]:.3f} / **{a7[1]:.3f}** / {a7[2]:.3f} | {v['7b']:.3f} | {v['10g']:.3f}" + ("" if ref else f" ({dv[0]:+.4f}, {dv[1]:.4f})") + f" | {v['10x']:.3f}"
                     + ("" if ref else f" ({v['10x'] - r0v['10x']:+.4f})") + f" | {v['11g']:.3f} | {vg} / {vx} ({v['v03']}) | {e['7a']:.3f} | {e['7b']:.3f} | {e['10g']:.3f}"
                     + ("" if ref else f" ({de[0]:+.4f}, {de[1]:.4f})") + f" | {e['10x']:.3f} | {e['11g']:.3f} | {e['vg']} / {e['v03']} |")
    L += ["", "## Trung bình 3 seed", "", "| arm | 7a vi (b) s0 / s1 / s2 · TB | seed 7a vi (b) ≥ 0,80 | 7a vi (a) / (c) TB | 7b vi | Req 10 ghép vi | Req 10 xoá vi | Req 11 vi | vu oan (b) ghép / xoá tổng | 7a en | 7b en | Req 10 ghép en | Req 10 xoá en | Req 11 en min | vu oan en ghép / 03 tổng |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for nm, _ in ARMS:
        t = [T[(s, nm)] for s in S]; m = lambda k: np.mean([z[k] for z in t])  # noqa: E731
        b = [z["a7"][1] for z in t]
        L.append(f"| {nm} | {' / '.join(f'{z:.3f}' for z in b)} · **{np.mean(b):.3f}** | {sum(z >= 0.80 for z in b)}/{len(S)} | {np.mean([z['a7'][0] for z in t]):.3f} / {np.mean([z['a7'][2] for z in t]):.3f} | "
                 f"{m('b7'):.3f} | {m('g10'):.3f} | {m('x10'):.3f} | {m('r11'):.3f} | {sum(z['vg'] for z in t)} / {sum(z['vx'] for z in t)} | {m('e7a'):.3f} | {m('e7b'):.3f} | {m('eg10'):.3f} | "
                 f"{m('ex10'):.3f} | {min(z['er11'] for z in t):.3f} | {sum(z['evg'] for z in t)} / {sum(z['ev03'] for z in t)} |")
    d = lambda k, j=None: [(T[(s, 'ZB int8')][k] if j is None else T[(s, 'ZB int8')][k][j]) - (T[(s, 'REF int8')][k] if j is None else T[(s, 'REF int8')][k][j]) for s in S]  # noqa: E731
    L += ["", "**ZB int8 − REF int8 (s0 / s1 / s2 · TB):** "
          + " · ".join(f"{lab} " + " / ".join(f"{z:+.4f}" for z in v) + f" · **{np.mean(v):+.4f}**" for lab, v in
                       (("7a vi (b)", d("a7", 1)), ("7a vi (a)", d("a7", 0)), ("7a vi (c)", d("a7", 2)), ("7b vi", d("b7")), ("Req 10 ghép vi", d("g10")), ("Req 10 xoá vi", d("x10")),
                        ("Req 11 vi", d("r11")), ("vu oan (b) ghép", d("vg")), ("vu oan (b) xoá", d("vx")), ("7a en", d("e7a")), ("7b en", d("e7b")), ("Req 10 ghép en", d("eg10")),
                        ("Req 10 xoá en", d("ex10")), ("Req 11 en", d("er11")), ("vu oan en 03", d("ev03")))), ""]
    t = open(os.path.join(CD, "wx_bao.md"), encoding="utf-8").read()
    t = t[t.index("\n## "):t.index("**Cổng đề xuất")]
    t = (t.replace("(vi (b): chỉ STACK và W+X vì W / X không đổi tệp vi; en: mọi arm)", "").replace("Δ so STACK", "Δ so REF int8").replace("| STACK |", "| REF int8 |")
         .replace("_STACK —", "_REF int8 —").replace("## Tổng hợp en", "## Tổng hợp en (wx)"))
    L += ["## Bảng đầy đủ theo seed (wx.bao; vi = (b))", t]
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L))
    print("\n".join(L[:80])); print("->", a.out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("buoc", choices=["kiem", "dung", "bao", "ve"]); p.add_argument("--seeds", nargs="+", default=list(SEEDS)); p.add_argument("--out", default=OUT_MD)
    a = p.parse_args()
    {"kiem": kiem, "dung": dung, "bao": bao, "ve": ve}[a.buoc](a)


if __name__ == "__main__":
    main()
