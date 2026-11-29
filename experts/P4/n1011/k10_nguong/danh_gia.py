# -*- coding: utf-8 -*-
"""k10_nguong Viec 3 — gop OOF verify co san (0 GPU), chon bang DAI DUOI f03 + 2 seed, khoa cau hinh roi do chinh thuc 1 lan.
Danh gia = DUNG duong cua bao_3_dong (b) / bao_3_dong_en (b1): Ctx9(fuse1, drop vss) + thay cot ghep / xoa nhu ghep_thu --col (replace, float16),
nhung nap Ctx9 MOT lan roi thay PB trong bo nho (nhanh) -> chay duoc ca dai f03 0,2-2 %. Ban tron chi ap cho tep tieng Viet (en giu thanh vien chinh).
  python experts/P4/n1011/k10_nguong/danh_gia.py smoke        (tai tao vft4v @ 0,4 %: vi (b) 0,698 / 0,347, 6/570; en (b1) 0,853 / 0,368)
  python experts/P4/n1011/k10_nguong/danh_gia.py chon         (cong: bang dai duoi + chon -> N1011_K10_NGUONG.md, cache/n1011_k10_nguong/khoa.json)
  python experts/P4/n1011/k10_nguong/danh_gia.py xuat         (OOF ban da khoa -> experts/P4/oof/k10_nguong_<ten>_i<k>.pkl)
  python experts/P4/n1011/k10_nguong/danh_gia.py selftest
NANG VUA (~1-2 GB): chay qua run_serial.sh trong job."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, BASE)
OOF = os.path.join(BASE, "experts", "P4", "oof")
KC = os.path.join(BASE, "experts", "P4", "cache", "n1011_k10_nguong")
MD = os.path.join(BASE, "experts", "P4", "dem", "N1011_K10_NGUONG.md")
BAND = (0.002, 0.003, 0.004, 0.006, 0.01, 0.015, 0.02)
Q0, EPS = 0.004, 1e-4
# thanh vien -> (OOF, chong FT). RTF: moi tep chay hop cac chong cua ban tron; p6 da co 1 chong => toi da 2 chong (1 chong them).
MEM = {"A0": ("vft4v", "ft4v"), "A1": ("vft4vs1", "ft4vs1"), "S": ("vft4soup", "ft4soup"), "W": ("vft4w", "ft4w"), "F": ("fcombo_v_vbal", "ft2"),
       "T": ("t2n", "ft2+ft3b"), "P": ("vft4vsp", "ft4vsp"), "V2": ("vft4v2", "ft4v2"),
       "Y0": ("k10_nguong_am", "ft4v"), "Y1": ("k10_nguong_ams1", "ft4vs1"),                  # Y = Viec 2 (am_vi.py)
       "K": ("k10_nguong_ftv", "k10ft4vy")}                                                    # 11/11: FT-4v + am YouTube vi (ft4_am.py), KHONG trong CFG cong
NOTE_Y = ("LƯU Ý: Y0 / Y1 (Việc 2) học thêm p4_that_ngoai_yodas2 theo fold người nói ⇒ YODAS2 vừa là tập HỌC vừa là bộ BÁO vu oan (OOF theo fold, "
          "nhưng cùng kho / cùng kiểu kênh). Vu oan trên tệp thật vi KHÔNG dùng để học: p4_tepdai_dev_vi, p4_that_ngoai_datahive (bảng của am_vi bên dưới).")
# CAU HINH KHOA TRUOC (10/11 22:40, truoc khi thay so dai duoi): ten -> (phep tron, [the hien = bo thanh vien]); base cua the hien:
# co A0 -> A0, co A1 -> A1 (cap seed), khong / ca hai -> ca A0 lan A1.
CFG = {"S": ("m", [("S",)]), "W": ("m", [("W",)]), "F": ("m", [("F",)]), "T": ("m", [("T",)]), "P": ("m", [("P",)]), "V2": ("m", [("V2",)]),
       "Y": ("m", [("Y0",), ("Y1",)]),
       "m:A0+A1": ("m", [("A0", "A1")]), "z:A0+A1": ("z", [("A0", "A1")]),
       **{f"{o}:A+{x}": (o, [("A0", x), ("A1", x)]) for o in ("m", "z") for x in ("S", "W", "F")},
       **{f"z:{p}+{x}": ("z", [(p, x)]) for p in ("P", "V2") for x in ("S", "F")}}
SEED = {"A0": "A0", "Y0": "A0", "A1": "A1", "Y1": "A1"}                      # the hien cung seed FT-4v -> so voi base cung seed
LUAT = {"d_tb": 0.015, "d_min": 0.005, "vu_oan_max": 8, "p_boot": 0.90}


def logit(p):
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def stacks(inst: tuple) -> set:
    return {s for k in inst for s in MEM[k][1].split("+")}


def tron(Ps: list, shifts: list, op: str) -> np.ndarray:
    """(T, 2) tron cac (T, 2) thanh vien: m = sigmoid(tb logit); z = sigmoid(tb (logit - logit nguong rieng thanh vien)) (ham thuan)."""
    T = min(len(p) for p in Ps)
    L = [logit(p[:T, :2]) - (sh if op == "z" else 0.0) for p, sh in zip(Ps, shifts)]
    return 1 / (1 + np.exp(-np.mean(L, 0)))


class Danh:
    def __init__(self):
        from v6.boundary import fuse9 as F9
        from v6.boundary import fusion as F
        t = time.time()
        self.ctx = c = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS, drop_real_src=("vss",))
        self.base = {i: c.PB[i].copy() for i in c.ids}
        self.src = {i: str(c.items[i]["meta"].get("source")) for i in c.ids}
        self.real0 = list(c.real)
        self.mem = {}
        print(f"Ctx9 nap {time.time() - t:.0f} s: {len(c.ids)} tep, {len(c.real)} tep that dat nguong", flush=True)

    def nap(self, k: str) -> dict | None:
        if k not in self.mem:
            p = os.path.join(OOF, MEM[k][0] + ".pkl")
            self.mem[k] = pickle.load(open(p, "rb")) if os.path.exists(p) else None
        return self.mem[k]

    def shift(self, o: dict) -> dict:
        """{fold: (2,) logit nguong} cua MOT thanh vien: phan vi 1 - Q0 max tep that vi (b) fold khac (nhu Ctx9.th, ngoai mau)."""
        c = self.ctx
        rv = [i for i in self.real0 if c.lang[i] == "vi" and i in o]
        mx = {i: np.asarray(o[i], np.float32)[:, :2].max(0) for i in rv}
        return {f: logit(np.quantile(np.array([mx[i] for i in rv if c.fold[i] != f]), 1 - Q0, axis=0)) for f in range(5)}

    def ban(self, inst: tuple, op: str) -> dict:
        """{id: (T, 2)}: tep vi = tron inst, tep en = thanh vien dau (nhu ban don)."""
        os_ = [self.nap(k) for k in inst]
        sh = [self.shift(o) for o in os_] if op == "z" and len(inst) > 1 else [None] * len(inst)
        out = {}
        for i in self.ctx.ids:
            if i not in os_[0]:
                continue
            if self.ctx.lang[i] != "vi" or len(inst) == 1 or any(i not in o for o in os_):
                out[i] = np.asarray(os_[0][i], np.float32)[:, :2]
            else:
                f = self.ctx.fold[i]
                out[i] = tron([np.asarray(o[i], np.float32) for o in os_], [s[f] if s else 0.0 for s in sh], op)
        return out

    def dat(self, cand: dict, real: list | None = None) -> None:
        c = self.ctx
        for i in c.ids:
            P = self.base[i]
            if i in cand:
                P = P.copy(); n = min(len(P), len(cand[i])); P[:n, :2] = np.asarray(cand[i][:n], np.float16).astype(np.float32)
            c.PB[i] = P                                              # PR la cung dict (reg == bound): cot vung 2: khong doi
        if real is not None or c.real != self.real0:
            c.real = list(real if real is not None else self.real0)
            c.mr = {i: c.PR[i][:, 2:].max(0) for i in c.real}
            c._th, c._rr = {}, {}
        c.mb = {i: c.PB[i][:, :2].max(0) for i in c.real}
        c._th = {k: v for k, v in c._th.items() if not k[0].startswith("b")}
        c._r3 = {}

    def do(self, q: float) -> dict:
        """chi so (b) vi khong VSS + (b1) en tai f03 = q (op nhu bao_3_dong: freg 0,005, fh 0,0025, ftts / fspl 0)."""
        from v6.natural import req_check as RC
        recs = self.ctx.records(q, 0.005, 0.0025, 0.0, fspl=0.0, snap=False, typed=False)
        vi = [r for r in recs if r["set"] == "v6natvi" and self.src[r["id"]] != "vss"]
        en = [r for r in recs if r["set"] == "v6naten"]
        mv, me = RC.metrics(vi), RC.metrics(en)
        that = [r for r in vi if r["expected"] == "01" and r["final"] != "04"]
        fa = sum(bool({RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}) for r in that)
        sc = sorted((r for r in vi if RC.constraint_reasons(r) is None), key=lambda r: r["id"])
        return {"vi7a": float(mv["7a"]), "vi7b": float(mv["7b"]), "fa": fa, "n_that": len(that), "en7a": float(me["7a"]), "en7b": float(me["7b"]),
                "X": RC.contrib_matrix(sc), "cl": [RC.person_of(r) for r in sc], "ids": [r["id"] for r in sc]}

    def dai(self, cand: dict) -> dict:
        self.dat(cand)
        return {q: self.do(q) for q in BAND}


def boot_delta(da: dict, db: dict, n: int = 400) -> float:
    """P(tb dai 7a vi (a) > (b)) — bootstrap cum nguoi noi, cung hat giong => ghep cap (cung tap tep)."""
    from v6.natural import req_check as RC
    s = np.zeros(n)
    for q in BAND:
        assert da[q]["ids"] == db[q]["ids"]
        s += RC.boot_arrays(da[q]["X"], da[q]["cl"], n, seed=7)["7a"] - RC.boot_arrays(db[q]["X"], db[q]["cl"], n, seed=7)["7a"]
    return float(np.mean(s > 0))


def tb(d: dict, k: str = "vi7a") -> float:
    return float(np.mean([d[q][k] for q in BAND]))


def smoke() -> None:
    t = time.time()
    D = Danh()
    D.dat(D.ban(("A0",), "m"))
    m = D.do(Q0)
    print(f"vft4v @ 0,4 %: vi (b) 7a {m['vi7a']:.3f} 7b {m['vi7b']:.3f} vu oan {m['fa']}/{m['n_that']}; en (b1) 7a {m['en7a']:.3f} 7b {m['en7b']:.3f}", flush=True)
    assert abs(m["vi7a"] - 0.698) < 0.0015 and abs(m["vi7b"] - 0.347) < 0.0015 and m["fa"] == 6 and m["n_that"] == 570, "khong tai tao vft4v (b)"
    assert abs(m["en7a"] - 0.853) < 0.0015 and abs(m["en7b"] - 0.368) < 0.0015, "khong tai tao vft4v (b1)"
    from v6.natural import req_check as RC
    v, _ = RC.finish(dict(zip(RC.FEATS, m["X"].sum(0))))
    assert abs(float(v["7a"]) - m["vi7a"]) < 1e-9, "contrib_matrix khong khop metrics (bootstrap sai)"
    t1 = time.time()
    m2 = (D.dat(D.ban(("A0", "A1"), "z")), D.do(Q0))[1]
    print(f"z:A0+A1 @ 0,4 % (thu): vi 7a {m2['vi7a']:.3f} 7b {m2['vi7b']:.3f} vu oan {m2['fa']}; 1 lan do {time.time() - t1:.0f} s; tong {time.time() - t:.0f} s")
    print("SMOKE DAT")


def chon() -> None:
    os.makedirs(KC, exist_ok=True)
    D = Danh()
    res, base = {}, {}
    for k in ("A0", "A1"):
        base[k] = D.dai(D.ban((k,), "m"))
    L = [f"# N1011 k10_nguong — gộp OOF verify theo đuôi (tự ghi {time.strftime('%d/%m %H:%M')})", "",
         "Thước: đúng đường `bao_3_dong` (b) / `bao_3_dong_en` (b1), f03 = dải " + " / ".join(f"{q:.1%}" for q in BAND) + "; bản trộn chỉ áp cho tệp vi.",
         f"Luật khoá trước: Δ tb dải 7a vi (b) ≥ +{LUAT['d_tb']} (tb các thể hiện) VÀ mọi thể hiện ≥ +{LUAT['d_min']} so với base cùng seed; "
         f"vu oan (b) @ 0,4 % ≤ {LUAT['vu_oan_max']}/570; P_boot(Δ > 0) ≥ {LUAT['p_boot']}; ≤ 2 chồng FT / tệp.", "", NOTE_Y, "",
         "| cấu hình | thể hiện | chồng | 7a vi (b) " + " / ".join(f"{q:.1%}" for q in BAND) + " | tb dải | Δ base | P_boot | 7b vi tb dải | vu oan @0,4 % | en 7a / 7b @0,4 % |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    row = lambda name, inst, d, dl, pb: L.append(                                          # noqa: E731
        f"| {name} | {'+'.join(inst)} | {len(stacks(inst))} | " + " / ".join(f"{d[q]['vi7a']:.3f}" for q in BAND) + f" | {tb(d):.3f} | {dl} | {pb} | "
        f"{tb(d, 'vi7b'):.3f} | {d[Q0]['fa']}/{d[Q0]['n_that']} | {d[Q0]['en7a']:.3f} / {d[Q0]['en7b']:.3f} |")
    for k in ("A0", "A1"):
        row("base", (k,), base[k], "—", "—")
    for name, (op, insts) in CFG.items():
        if any(D.nap(k) is None for inst in insts for k in inst):
            L.append(f"| {name} | thiếu OOF | | | | | | | | |"); continue
        ds, dl, pb = [], [], None
        for inst in insts:
            assert len(stacks(inst)) <= 2, (name, inst)
            d = D.dai(D.ban(inst, op))
            bs = sorted({SEED[k] for k in inst if k in SEED})
            bs = bs if len(bs) == 1 else ["A0", "A1"]
            dd = [tb(d) - tb(base[b]) for b in bs]
            if pb is None:
                pb = boot_delta(d, base[bs[0]])
            ds.append(d); dl += dd
            row(name, inst, d, " / ".join(f"{x:+.3f}" for x in dd), f"{pb:.2f}" if len(ds) == 1 else "")
        res[name] = {"op": op, "insts": insts, "d_tb": float(np.mean(dl)), "d_min": float(np.min(dl)), "p_boot": pb,
                     "vu_oan": max(d[Q0]["fa"] for d in ds), "vi7a_04": [d[Q0]["vi7a"] for d in ds]}
    ok = {n: r for n, r in res.items() if r["d_tb"] >= LUAT["d_tb"] and r["d_min"] >= LUAT["d_min"] and r["vu_oan"] <= LUAT["vu_oan_max"] and r["p_boot"] >= LUAT["p_boot"]}
    win = max(ok, key=lambda n: (ok[n]["d_tb"], -max(len(stacks(i)) for i in ok[n]["insts"]))) if ok else None
    L += ["", "## Cổng", ""]
    L += [f"- {n}: Δ tb {r['d_tb']:+.3f}, Δ min {r['d_min']:+.3f}, P_boot {r['p_boot']:.2f}, vu oan ≤ {r['vu_oan']}/570 → {'QUA' if n in ok else 'trượt'}"
          for n, r in sorted(res.items(), key=lambda x: -x[1]["d_tb"])]
    L += ["", f"**Kết luận cổng: {'QUA — khoá ' + win if win else 'KHÔNG cấu hình nào qua; giữ vft4v'}**"]
    L += diag_dau(D)
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"win": win, "cfg": res.get(win), "luat": LUAT, "res": res}, open(os.path.join(KC, "khoa.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(L)); print("->", MD)
    print("WIN", win or "NONE")


def diag_dau(D: Danh) -> list:
    """Chan doan (khong phai ung vien): neu N tep that vi cao nhat cua vft4v KHONG dat nguong (van bi cham) thi 7a vi (b) @ 0,4 % = ?"""
    a0 = D.nap("A0")
    c = D.ctx
    rv = sorted((i for i in D.real0 if c.lang[i] == "vi" and i in a0), key=lambda i: -float(np.asarray(a0[i], np.float32)[:, 0].max()))
    L = ["", "## Chẩn đoán trần do đuôi (vft4v; N tệp thật vi cao nhất bị bỏ khỏi tập đặt ngưỡng nhưng vẫn bị chấm)", "",
         "| N | 7a vi (b) | 7b vi (b) | vu oan (b) |", "|---|---|---|---|"]
    for N in (0, 5, 10, 15):
        D.dat(D.ban(("A0",), "m"), real=[i for i in D.real0 if i not in set(rv[:N])])
        m = D.do(Q0)
        L.append(f"| {N} | {m['vi7a']:.3f} | {m['vi7b']:.3f} | {m['fa']}/{m['n_that']} |")
    D.dat({}, real=D.real0)
    return L


def xuat() -> None:
    k = json.load(open(os.path.join(KC, "khoa.json")))
    assert k["win"], "cong khong qua: khong xuat"
    D = Danh()
    for j, inst in enumerate(k["cfg"]["insts"]):
        b = D.ban(tuple(inst), k["cfg"]["op"])
        p = os.path.join(OOF, f"k10_nguong_{k['win'].replace(':', '_').replace('+', '_')}_i{j}.pkl")
        pickle.dump({i: np.asarray(v, np.float16) for i, v in b.items()}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
        print(p)


def xuat_dk(bos=("p4_dieukien", "p4_dieukien_kenh")) -> None:
    """(T4.5) ban da khoa tren bo dieu kien: tep vi = tron thanh vien (<oof>_<bo>.pkl), dich z = nguong NAT cua thanh vien theo fold tep nguon.
    Thieu OOF dieu kien cua thanh vien nao -> in THIEU va thoat 0 (khong do)."""
    import json as J
    from v6.boundary.detect import person_fold
    k = J.load(open(os.path.join(KC, "khoa.json")))
    assert k["win"], "cong khong qua"
    D = Danh()
    for j, inst in enumerate(k["cfg"]["insts"]):
        op = k["cfg"]["op"]
        sh = [D.shift(D.nap(m)) for m in inst] if op == "z" and len(inst) > 1 else [None] * len(inst)
        for b in bos:
            ps = [os.path.join(OOF, f"{MEM[m][0]}_{b}.pkl") for m in inst]
            if not all(os.path.exists(p) for p in ps):
                print("THIEU", b, [p for p in ps if not os.path.exists(p)]); continue
            os_ = [pickle.load(open(p, "rb")) for p in ps]
            meta = {e["id"]: e["meta"] for e in J.load(open(os.path.join(BASE, "data_labels", "v6", b, "manifest.json"), encoding="utf-8"))}
            out = {}
            for i, v in os_[0].items():
                m = meta.get(i, {})
                if len(inst) == 1 or str(m.get("lang", "vi"))[:2] != "vi" or any(i not in o for o in os_):
                    out[i] = np.asarray(v, np.float32)[:, :2]
                else:
                    f = person_fold(m)
                    out[i] = tron([np.asarray(o[i], np.float32) for o in os_], [s[f] if s else 0.0 for s in sh], op)
            p = os.path.join(OOF, f"k10_nguong_{k['win'].replace(':', '_').replace('+', '_')}_i{j}_{b}.pkl")
            pickle.dump({i: np.asarray(v, np.float16) for i, v in out.items()}, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p)
            print("DK", b, p)


def so(names: list) -> None:
    """bang dai duoi cho thanh vien don (vd K) so voi A0 / A1 -> noi vao N1011_K10_NGUONG.md (khong chon, chi bao)."""
    D = Danh()
    base = {b: D.dai(D.ban((b,), "m")) for b in ("A0", "A1")}
    L = ["", f"## Dải đuôi thành viên ngoài lưới cổng ({time.strftime('%d/%m %H:%M')})", "",
         "| OOF | 7a vi (b) " + " / ".join(f"{q:.1%}" for q in BAND) + " | tb dải | Δ A0 / A1 | P_boot vs A0 | 7b vi tb | vu oan @0,4 % | en 7a / 7b @0,4 % |", "|---|---|---|---|---|---|---|---|"]
    for n in ["A0", "A1"] + names:
        if n not in base and D.nap(n) is None:
            L.append(f"| {n} | thiếu OOF |"); continue
        d = base.get(n) or D.dai(D.ban((n,), "m"))
        L.append(f"| {n} = {MEM[n][0]} | " + " / ".join(f"{d[q]['vi7a']:.3f}" for q in BAND) + f" | {tb(d):.3f} | {tb(d) - tb(base['A0']):+.3f} / {tb(d) - tb(base['A1']):+.3f} | "
                 f"{boot_delta(d, base['A0']):.2f} | {tb(d, 'vi7b'):.3f} | {d[Q0]['fa']}/{d[Q0]['n_that']} | {d[Q0]['en7a']:.3f} / {d[Q0]['en7b']:.3f} |")
    open(MD, "a", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    a, b = np.full((5, 2), 0.9, np.float32), np.full((5, 2), 0.5, np.float32)
    assert np.allclose(tron([a, b], [0.0, 0.0], "m"), 1 / (1 + np.exp(-(logit(0.9) + logit(0.5)) / 2)))
    sh = [logit(np.array([0.9, 0.9])), logit(np.array([0.5, 0.5]))]
    assert np.allclose(tron([a, b], sh, "z"), 0.5, atol=1e-4)                    # moi thanh vien dung bang nguong rieng -> 0,5
    assert all(len(stacks(i)) <= 2 for _, ins in CFG.values() for i in ins)
    print("danh_gia selftest dat")


if __name__ == "__main__":
    if sys.argv[1] == "so":
        so(sys.argv[2:])
    else:
        {"smoke": smoke, "chon": chon, "xuat": xuat, "xuat_dk": xuat_dk, "selftest": selftest}[sys.argv[1]]()
