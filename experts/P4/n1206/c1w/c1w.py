# -*- coding: utf-8 -*-
"""C1W (lanes/P4/moi_0612/BAO_C1W.md, 06/12): CNN 1 chieu tren song tho 16 kHz +-150 ms quanh vi tri -> 1 logit «co moi xoa o giua».
  trich        -> cache/n1206_c1w/{hoc,cham}.npz: cua so int16 +-200 ms (6 400 mau) cho bang hoc (moi fold, khong VSS) va bang cham (dinh H6 vi + moc xoa natvi vi)
  hoc --k K    -> ck_f<K>.pt + cham_f<K>.npy (max logit qua 9 do dich -40..+40 ms cho MOI hang bang cham)
  do  --k K    -> markdown cong (i) / (ii) ra stdout
  selftest"""
from __future__ import annotations

import argparse
import collections
import json
import os
import pickle
import random
import sys

import numpy as np
import soundfile as sf

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts", "P4", "cache", "n1206_c1w"); B1 = os.path.join(KHO, "experts", "P4", "cache", "n1126_b1")
DU = "/data/work/longvnm/local/VA_i8du/experts/P4"
UNG = os.path.join(DU, "cache", "n1113_h6i8", "ung.pkl"); COT = os.path.join(DU, "oof", "h6w6b2m3_{s}.pkl")
HOST = [os.path.join(KHO, "data", "natural_v6", d, "hosts.jsonl") for d in ("hosts", "hosts_en")]
SR, HW, W, J = 16000, 3200, 4800, 160                     # nua cua so luu, cua so mo hinh, dich hoc +-10 ms
LECH = np.arange(-640, 641, 160)                          # 9 do dich cham -40..+40 ms
TOL, KHE = 0.5, 0.1


def _doc(wav: str, t: float) -> np.ndarray:
    c = int(round(t * SR)); a, b = c - HW, c + HW; n = sf.info(wav).frames
    x = sf.read(wav, start=max(0, a), stop=min(n, b), dtype="int16", always_2d=True)[0][:, 0]
    return np.pad(x, (max(0, -a), max(0, b - n)))[:2 * HW]


def _luu(name: str, rows: list, cols: tuple) -> None:
    X = np.zeros((len(rows), 2 * HW), np.int16)
    for k, r in enumerate(rows):
        X[k] = _doc(r["wav"], r["t"])
        if k % 2000 == 0:
            print(f"{name}: {k}/{len(rows)}", flush=True)
    meta = {c: np.array([r[c] for r in rows]) for c in cols}
    p = os.path.join(CD, name + ".npz"); np.savez(p + ".tmp.npz", X=X, **meta); os.replace(p + ".tmp.npz", p)
    print(f"{name}: {len(rows)} cua so -> {p}", flush=True)


def _xoa(it: dict, sets: tuple) -> list:
    from v6.natural import req_check as RC
    out = []
    for i, v in it.items():
        if v["set"] not in sets or str(v["meta"].get("source")) == "vss" or not v.get("wav"):
            continue
        for e in v["meta"].get("edits", []):
            if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                out.append(dict(id=i, wav=v["wav"], t=RC.joint_of(e), fold=int(v["fold"]), fade=float(e.get("fade_ms") or 0), ky=v["kind"].endswith("_ky")))
    return out


def trich(a) -> None:
    from experts.P4 import common as C
    from experts.P4.n1126.b1.b1 import ranh
    os.makedirs(CD, exist_ok=True)
    it = C.items_nat(); S = json.load(open(os.path.join(B1, "sinh.json"))); T = pickle.load(open(os.path.join(B1, "tam_b1.pkl"), "rb"))
    H = {}
    for p in HOST:
        for line in open(p, encoding="utf-8"):
            h = json.loads(line); H[h["file"]] = h.get("words") or []
    rows = []
    for r in S:                                                            # P1 / N1
        rows.append(dict(src="b1", wav=r["wav"], t=r["tc"], y=1, fold=r["fold"], id=r["id"]))
        rows.append(dict(src="doi", wav=r["host_wav"], t=r["tc_host"], y=0, fold=r["fold"], id=r["host"]))
    for h in {r["host"]: r for r in S}.values():                          # N2: <= 2 khe trong loi / host
        dur = sf.info(h["host_wav"]).frames / SR; g = [p for p, _ in ranh(H.get(h["host"], [])) if 0.5 <= p <= dur - 0.5]
        random.Random(h["host"]).shuffle(g)
        rows += [dict(src="khe", wav=h["host_wav"], t=p, y=0, fold=h["fold"], id=h["host"]) for p in g[:2]]
    rows += [dict(src="nat", wav=r["wav"], t=r["t"], y=1, fold=r["fold"], id=r["id"]) for r in _xoa(it, ("v6natvi", "v6naten"))]   # P2
    m = (T["nhom"] != "e") & T["real"] & ~T["vss"] & (T["y"] == 0)          # N3
    rows += [dict(src="that", wav=T["wav"][i], t=float(t), y=0, fold=int(f), id=i) for i, t, f in zip(T["id"][m], T["tc"][m], T["fold"][m]) if T["wav"].get(i)]
    print("hoc:", collections.Counter((r["src"], r["y"]) for r in rows), "fold", collections.Counter(r["fold"] for r in rows), flush=True)
    _luu("hoc", rows, ("src", "y", "fold", "id", "t"))
    U = pickle.load(open(UNG, "rb")); rows = []
    for k in np.where(U["vi"] & ~U["vss"])[0]:
        i = U["id"][k]; w = (it.get(i) or {}).get("wav") or U["wav"][i]
        rows.append(dict(loai="u", id=i, wav=w, t=float(U["t"][k]) * 0.02, fold=int(U["fold"][k]), real=bool(U["real"][k]), fade=np.nan, ky=False, ui=int(k)))   # cua so luu o t x 0,02; cham doi +10 ms (tam khung)
    rows += [dict(loai="x", real=False, ui=-1, **r) for r in _xoa(it, ("v6natvi",))]
    print("cham:", collections.Counter((r["loai"], r["fold"]) for r in rows), flush=True)
    _luu("cham", rows, ("loai", "id", "t", "fold", "real", "fade", "ky", "ui"))


def mo_hinh():
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__(); L, c = [], 1
            for co, k, s in ((32, 7, 1), (64, 5, 2), (64, 5, 2), (128, 5, 2), (128, 5, 2), (192, 5, 2), (256, 5, 2)):
                L += [nn.Conv1d(c, co, k, s, k // 2), nn.BatchNorm1d(co), nn.GELU()]; c = co
            L += [nn.Conv1d(256, 64, 1), nn.GELU(), nn.Flatten(), nn.Linear(64 * 75, 128), nn.GELU(), nn.Linear(128, 1)]
            self.f = nn.Sequential(*L)

        def forward(self, x):                                              # x: [B, 4800] float
            x = x / (x.std(-1, keepdim=True) + 1e-3)
            return self.f(x[:, None]).squeeze(1)
    return Net()


def hieu_chuan(k: int) -> set:
    """Tep that vi khong VSS co dinh H6 o cac fold hoc: bo khoi hoc, dung lam tap z."""
    U = pickle.load(open(UNG, "rb")); m = U["vi"] & ~U["vss"] & U["real"] & (U["fold"] != k)
    return set(U["id"][m].tolist())


def hoc(a) -> None:
    import torch
    torch.manual_seed(0); np.random.seed(0); dev = "cuda:0"
    D = np.load(os.path.join(CD, "hoc.npz")); bo = hieu_chuan(a.k)
    m = (D["fold"] != a.k) & ~np.isin(D["id"], list(bo))
    print(f"hoc fold {a.k}: {m.sum()} cua so (bo {np.isin(D['id'], list(bo)).sum()} cua so tep hieu chuan); "
          f"{collections.Counter(zip(D['src'][m].tolist(), D['y'][m].tolist()))}", flush=True)
    X = torch.from_numpy(D["X"][m]).to(dev); y = torch.from_numpy(D["y"][m].astype(np.float32)).to(dev); N = len(y)
    net = mo_hinh().to(dev); print("tham so", sum(p.numel() for p in net.parameters()), flush=True)
    EP, BS = 12, 256; steps = EP * ((N + BS - 1) // BS)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    sc = torch.amp.GradScaler(); pw = (y == 0).sum() / (y == 1).sum()
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw); ar = torch.arange(W, device=dev)
    for ep in range(EP):
        net.train(); perm = torch.randperm(N, device=dev); tot = 0.0
        for b in range(0, N, BS):
            i = perm[b:b + BS]; o = torch.randint(-J, J + 1, (len(i),), device=dev)
            x = X[i[:, None], (HW - W // 2 + o)[:, None] + ar].float() / 32768
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(net(x).float(), y[i])
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step(); tot += loss.item() * len(i)
        print(f"ep {ep}: loss {tot / N:.4f}", flush=True)
    torch.save(net.state_dict(), os.path.join(CD, f"ck_f{a.k}.pt")); del X
    E = np.load(os.path.join(CD, "cham.npz")); sh = np.where(E["loai"] == "u", SR // 100, 0)    # dinh H6: tam khung = (t + 0,5) x 20 ms, cua so luu o t x 20 ms
    np.save(os.path.join(CD, f"cham_f{a.k}.npy"), cham(net, E["X"], dev, sh))
    print("xong", flush=True)


def cham(net, X: np.ndarray, dev: str, sh: np.ndarray) -> np.ndarray:
    import torch
    net.eval(); out = []; ar = torch.arange(W, device=dev); off = torch.from_numpy(HW - W // 2 + LECH[None] + sh[:, None]).to(dev)   # [N, 9]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, len(X), 128):
            x = torch.from_numpy(X[b:b + 128]).to(dev); o = off[b:b + 128]
            w = x[:, None, :].expand(-1, len(LECH), -1).gather(2, o[:, :, None] + ar).float() / 32768
            out.append(net(w.reshape(-1, W)).float().reshape(len(x), -1).max(1).values.cpu().numpy())
    return np.concatenate(out)


def auc(p: np.ndarray, n: np.ndarray) -> float:
    from scipy.stats import rankdata
    if not len(p) or not len(n):
        return float("nan")
    r = rankdata(np.r_[p, n])[:len(p)]
    return float((r.sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n)))


def bat(dinh: list, xoa: list, that: set, s: np.ndarray) -> tuple:
    """dinh: [(id, t)]; xoa: [(id, moc)]; that: id tep that; s: diem tung dinh. -> (nguong, so tep that >= nguong, mang bool bat tung moi)."""
    mx = collections.defaultdict(lambda: -np.inf)
    for (i, _), v in zip(dinh, s):
        if i in that:
            mx[i] = max(mx[i], v)
    thr = sorted(mx.values(), reverse=True)[2]; nt = sum(v >= thr for v in mx.values())
    by = collections.defaultdict(list)
    for (i, t), v in zip(dinh, s):
        by[i].append((t, v))
    return thr, nt, np.array([any(abs(t - j) <= TOL and v >= thr for t, v in by[i]) for i, j in xoa])


def nhom_fade(f: float) -> str:
    return "0" if f == 0 else "5" if f <= 5 else "20" if f <= 20 else "30–50"


def do(a) -> None:
    from experts.P4.n1111.q03_xoa_tvien.x0 import lg
    D = np.load(os.path.join(CD, "cham.npz")); s = np.load(os.path.join(CD, f"cham_f{a.k}.npy")); O = pickle.load(open(COT.format(s=a.s), "rb"))
    L, ids, t, fold, real = D["loai"], D["id"], D["t"], D["fold"], D["real"]

    def cot(i, tt, w):                                                     # max cot 1 trong +-w khung quanh tt
        P = O.get(i)
        if P is None:
            return np.nan
        f = int(tt / 0.02 + 1e-6); return float(np.asarray(P[max(0, f - w):f + w + 1, 1], np.float32).max(initial=0.0))
    c = np.array([cot(i, tt, 0 if l == "u" else 2) for l, i, tt in zip(L, ids, t)])
    lc = lg(c); u, x = L == "u", L == "x"
    hc = u & real & (fold != a.k); mu = {"c": (np.nanmean(lc[hc]), np.nanstd(lc[hc])), "w": (s[hc].mean(), s[hc].std())}
    zc, zw = (lc - mu["c"][0]) / mu["c"][1], (s - mu["w"][0]) / mu["w"][1]
    out = [f"## C1W fold {a.k} — cột hiện hành h6w6b2m3_{a.s}", "",
           f"- Hiệu chuẩn z ({hc.sum()} đỉnh / {len(set(ids[hc]))} tệp thật vi fold học): logit cột hiện hành TB {mu['c'][0]:.3f} sd {mu['c'][1]:.3f}; CNN TB {mu['w'][0]:.3f} sd {mu['w'][1]:.3f}.",
           f"- Cột hiện hành thiếu (nan) tại {np.isnan(c[(fold == a.k)]).sum()} vị trí fold {a.k}.", ""]
    goc = np.isin(ids, list(O))                                            # natvi do = cfg goc (ban app_* khong co trong cot / bang H6)
    out.insert(3, f"- Bỏ {(x & (fold == a.k) & ~goc).sum()} mối xoá fold {a.k} thuộc bản `app_*` (không nằm trong bộ đo / cột / bảng H6).")
    ku, kx = u & (fold == a.k), x & (fold == a.k) & goc; neg = ku & real
    fx = np.array([nhom_fade(f) for f in D["fade"]])
    out += ["### AUC: mối xoá vi (dương) so với đỉnh ứng viên trên tệp thật vi (âm), fold " + str(a.k), "",
            f"Âm: {neg.sum()} đỉnh / {len(set(ids[neg]))} tệp thật.", "", "| nhóm | n mối | AUC CNN | AUC cột hiện hành | AUC z gộp |", "|---|---|---|---|---|"]
    gs = [("fade ≥ 20 ms (cổng i)", kx & (D["fade"] >= 20))] + [(f"fade {g}", kx & (fx == g)) for g in ("0", "5", "20", "30–50")] + \
         [("kỹ", kx & D["ky"]), ("không kỹ", kx & ~D["ky"]), ("tất cả", kx)]
    zg = zc + zw
    for name, m in gs:
        out.append(f"| {name} | {m.sum()} | {auc(s[m], s[neg]):.4f} | {auc(np.nan_to_num(lc[m], nan=-99), np.nan_to_num(lc[neg], nan=-99)):.4f} | "
                   f"{auc(np.nan_to_num(zg[m], nan=-99), np.nan_to_num(zg[neg], nan=-99)):.4f} |")
    g1 = auc(s[gs[0][1]], s[neg])
    dinh = list(zip(ids[ku], t[ku] + 0.01)); xoa = list(zip(ids[kx], t[kx])); that = set(ids[ku & real].tolist())
    R = {}
    for name, v in (("hiện hành", np.nan_to_num(zc[ku], nan=-99)), ("gộp z + 1,0 × z_CNN", np.nan_to_num(zg[ku], nan=-99)), ("chỉ CNN (báo thêm)", zw[ku])):
        R[name] = bat(dinh, xoa, that, v)
    out += ["", f"### Bắt mối xoá vi fold {a.k} ({kx.sum()} mối) tại ngưỡng = max-theo-tệp cao thứ 3 trong {len(that)} tệp thật vi", "",
            "| cột | ngưỡng | tệp thật ≥ ngưỡng | bắt | fade 0 | 5 | 20 | 30–50 | kỹ |", "|---|---|---|---|---|---|---|---|---|"]
    fk, kk = fx[kx], D["ky"][kx]
    for name, (thr, nt, b) in R.items():
        out.append(f"| {name} | {thr:.3f} | {nt} | {b.sum()} | " + " | ".join(str(b[fk == g].sum()) for g in ("0", "5", "20", "30–50")) + f" | {b[kk].sum()} |")
    d = R["gộp z + 1,0 × z_CNN"][2].sum() - R["hiện hành"][2].sum(); nt = R["gộp z + 1,0 × z_CNN"][1]
    q1, q2 = g1 >= 0.93, d >= 8 and nt == 3
    out += ["", f"- **Cổng (i)** AUC fade ≥ 20 ms = {g1:.4f} (cần ≥ 0,93) ⇒ {'QUA' if q1 else 'TRƯỢT'}",
            f"- **Cổng (ii)** gộp − hiện hành = {d:+d} mối (cần ≥ +8), tệp thật vượt ngưỡng {nt} (cần 3) ⇒ {'QUA' if q2 else 'TRƯỢT'}",
            f"- **Pilot: {'QUA' if q1 or q2 else 'TRƯỢT'}**", ""]
    print("\n".join(out))


def chan(a) -> None:
    """Bao them (KHONG dat truoc, khong duoc chon): AUC tren bang hoc (do dich 0), fold k (ngoai mau) va fold hoc (trong mau)."""
    import torch
    dev = "cuda:0"; net = mo_hinh().to(dev); net.load_state_dict(torch.load(os.path.join(CD, f"ck_f{a.k}.pt"), map_location=dev))
    D = dict(np.load(os.path.join(CD, "hoc.npz"))); net.eval(); out = []                  # dict: doc X MOT lan (npz doc lai moi lan truy cap)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for b in range(0, len(D["y"]), 512):
            x = torch.from_numpy(D["X"][b:b + 512, HW - W // 2:HW + W // 2]).to(dev).float() / 32768
            out.append(net(x).float().cpu().numpy())
    s = np.concatenate(out); np.save(os.path.join(CD, f"chan_f{a.k}.npy"), s); src, f = D["src"], D["fold"]
    print(f"| cặp (dương vs âm) | fold {a.k} (ngoài mẫu) | fold học (trong mẫu) |", "|---|---|---|", sep="\n")
    for p_, n_ in (("b1", "doi"), ("b1", "khe"), ("b1", "that"), ("nat", "that"), ("nat", "doi")):
        r = [auc(s[(src == p_) & m], s[(src == n_) & m]) for m in (f == a.k, f != a.k)]
        print(f"| {p_} vs {n_} | {r[0]:.4f} | {r[1]:.4f} |")


def selftest() -> None:
    dinh = [("a", 1.0), ("b", 1.0), ("c", 1.0), ("d", 1.0), ("x", 2.0), ("x", 5.0)]
    thr, nt, b = bat(dinh, [("x", 2.3), ("x", 4.0), ("x", 5.6)], {"a", "b", "c", "d"}, np.array([4, 3, 2, 1, 2.5, 1.5]))
    assert thr == 2 and nt == 3 and b.tolist() == [True, False, False], (thr, nt, b)
    assert abs(auc(np.array([3, 4]), np.array([1, 2])) - 1) < 1e-9 and abs(auc(np.array([1.0]), np.array([1.0])) - 0.5) < 1e-9
    assert nhom_fade(0) == "0" and nhom_fade(20) == "20" and nhom_fade(30) == "30–50"
    print("selftest dat")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["trich", "hoc", "do", "chan", "selftest"])
    ap.add_argument("--k", type=int, default=0); ap.add_argument("--s", default="vft4v"); a = ap.parse_args()
    {"trich": trich, "hoc": hoc, "do": do, "chan": chan, "selftest": lambda a: selftest()}[a.cmd](a)
