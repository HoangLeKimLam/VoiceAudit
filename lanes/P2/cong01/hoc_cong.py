# -*- coding: utf-8 -*-
"""P2 — CONG 01 ban 1 (thu nghiem, GPU fp32). Hoc xac suat ca tep «co dau vet sua» (02 / 03) so voi tep that (01).

Thong tin moi so voi tham do 12/11 (AUC 0,78 / 0,89, chi dung diem kenh tren tap tu nhien):
  * tep that NGOAI DOI lam mau am, ban sua ngoai doi lam mau duong (scrapevi / scrapeen / p2x_caovi / p2x_caovisua, tru nhom giu rieng);
  * vector gop XLS-R ba tang (8 / 12 / 16, 6144 chieu) cung voi thong ke quy dao diem 6 kenh + 3 dau ca tep.
Chia fold: tap tu nhien theo nguoi noi (Ctx9.fold), ngoai doi theo nhom kenh (crc32(person) % 5, giong dinh tuyen san pham).
Mo hinh fold k khong thay fold k cua ca hai quan the. Nhom giu rieng (tap do chung) khong vao hoc, khong vao danh gia.

Luat cam (P0 cau 8, luat tam): nguong cong = phan vi 90 % diem cong cua tep that cung ngon ngu o fold khac;
tep duoi nguong ma dang bi gan 02 / 03 -> 01, bo dong; tep 04 giu nguyen.

Ra: lanes/P2/cong01/KET_QUA_CONG01.md, .tmp_v6/cache/p2_cong01_oof.pkl
Chay: PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cong01/hoc_cong.py
      ... hoc_cong.py selftest"""
from __future__ import annotations

import os
import pickle
import sys
from collections import Counter
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "nguong_gop"))
import numpy as np  # noqa: E402

CACHE = os.path.join(BASE, ".tmp_v6", "cache")
OUT_PKL = os.path.join(CACHE, "p2_cong01_oof.pkl")
OUT_MD = os.path.join(HERE, "KET_QUA_CONG01.md")
NGUONG_GOP_PKL = os.path.join(CACHE, "p2_nguong_gop.pkl")
EPS = 1e-4
Q_CONG = 0.90                    # luat P0: <= 10 % tep that bi cong bao
DT = 0.02
ED = ("02", "03")
NS = {"ns3": dict(f03=0.005, freg=0.005, fh=0.0025, ftts=0.0), "F": dict(f03=0.01, freg=0.03, fh=0.005, ftts=0.0)}
# bien the: (dac trung, du lieu hoc, mo hinh)
BIEN_THE = {
    "A_kenh_tn_lr": ("kenh", "tn", "lr"),            # gan baseline tai lieu (LR tren diem kenh, chi tap tu nhien)
    "B_kenhgop_tn_mlp": ("kenhgop", "tn", "mlp"),
    "C_kenh_tnngoai_mlp": ("kenh", "tnngoai", "mlp"),
    "D_kenhgop_tnngoai_mlp": ("kenhgop", "tnngoai", "mlp"),
}
SEEDS = (0, 1, 2)
EPOCHS = 30
BATCH = 256


# ------------------------------------------------------------------ dac trung
def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float32), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def dac_trung_kenh(P: np.ndarray, hp: np.ndarray) -> np.ndarray:
    """P (T, 6) diem khung 6 kenh (ghep, xoa | den, voi, ...), hp (3,) diem dau ca tep -> vector 4*6 + 1 + 3. Ham thuan."""
    k = max(1, int(0.25 / DT))
    srt = np.sort(P, 0)[::-1]
    return np.concatenate([logit(srt[0]), logit(srt[:k].mean(0)), logit(np.median(P, 0)), (P > 0.5).mean(0),
                           [np.log(max(len(P), 1) * DT)], logit(hp)]).astype(np.float32)


@dataclass
class Bo:
    ids: list
    Xk: np.ndarray          # dac trung kenh
    Xg: np.ndarray          # vector gop 6144
    y: np.ndarray           # 1 = sua
    fold: np.ndarray
    lang: np.ndarray
    nguon: str              # "tn" | "ngoai"


def nap_tu_nhien(ctx) -> Bo:
    from v6.boundary import heads2 as H2
    ids = [i for i in ctx.ids if not ctx.k1_04[i]]          # K1 04 khong vao hoc / nguong cong (nhu phia ngoai doi)
    full =np.load(os.path.join(CACHE, "p2_gop_tunhien_full.npz"))
    pos = {str(i): n for n, i in enumerate(full["ids"])}
    XF = full["X"]                                      # doc mot lan (npz doc lai moi lan truy cap)
    Xg = np.stack([XF[pos[i]] if i in pos else np.load(os.path.join(H2.POOL, i + ".npy")).astype(np.float32) for i in ids])
    Xk = np.stack([dac_trung_kenh(np.concatenate([ctx.PB[i][:, :2], ctx.PR[i][:, 2:]], 1), np.asarray(ctx.HP[i])) for i in ids])
    real = set(ctx.real)
    y = np.array([0 if i in real else 1 for i in ids])
    return Bo(ids, Xk, Xg.astype(np.float32), y, np.array([ctx.fold[i] for i in ids]), np.array([ctx.lang[i] for i in ids]), "tn")


def nap_ngoai(teps) -> tuple[Bo, Counter]:
    """Tep ngoai doi khong giu rieng, khong K1 04, nhan 01 / 02 / 03, co vector gop. Kenh am thanh nhieu kenh: max tung dac trung."""
    vec = {}
    for bo in ("scrapevi", "scrapeen", "p2x_caovi", "p2x_caovisua"):
        z = np.load(os.path.join(CACHE, f"p2_gop_{bo}.npz"))
        vec.update({str(i): x for i, x in zip(z["ids"], z["X"])})
    out, bo_qua = [], Counter()
    for t in teps:
        if t.giu or t.k1_04 or t.exp not in ("01",) + ED:
            bo_qua["giu_rieng" if t.giu else ("k1_04" if t.k1_04 else "nhan_khac")] += 1
            continue
        if t.id not in vec:
            bo_qua["khong_vector"] += 1
            continue
        fk = np.max(np.stack([dac_trung_kenh(np.concatenate([c["pb"][:, :2], c["pr"][:, 2:]], 1),
                                             np.array([c["head"]["nen"], c["head"]["giong"], c["head"].get("ttsf", 0.0)])) for c in t.kenh]), 0)
        out.append((t.id, fk, vec[t.id], int(t.exp != "01"), t.fold, t.lang))
    ids, Xk, Xg, y, f, lg = map(list, zip(*out))
    return Bo(ids, np.stack(Xk), np.stack(Xg).astype(np.float32), np.array(y), np.array(f), np.array(lg), "ngoai"), bo_qua


# ------------------------------------------------------------------ mo hinh (GPU)
def trong_so(y: np.ndarray, nhom: np.ndarray) -> np.ndarray:
    """Tong trong so moi o (nhom, lop) ti le sqrt(so tep) (o nho khong ap dao: moi tep nang 1/sqrt(n)); trung binh 1. Ham thuan."""
    key = np.array([f"{g}|{c}" for g, c in zip(nhom, y)])
    cnt = Counter(key)
    w = np.array([1.0 / np.sqrt(cnt[k]) for k in key])
    return (w * len(w) / w.sum()).astype(np.float32)


def hoc_du_doan(Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray, Xte: np.ndarray, n_kenh: int, kieu: str, seed: int) -> np.ndarray:
    """Logit du doan cho Xte. Cot [:n_kenh] la dac trung kenh, phan con lai (neu co) la vector gop."""
    import torch
    m, mu, sd = hoc_mo_hinh(Xtr, ytr, wtr, n_kenh, kieu, seed)
    te = torch.tensor((Xte - mu) / sd, device=next(m.parameters()).device)
    with torch.no_grad():
        return m(te).reshape(-1).cpu().numpy()


def hoc_mo_hinh(Xtr: np.ndarray, ytr: np.ndarray, wtr: np.ndarray, n_kenh: int, kieu: str, seed: int):
    """Hoc tren GPU -> (mo hinh o che do eval, mu, sd chuan hoa). Dung chung cho OOF (hoc_du_doan) va dong goi."""
    import torch
    from torch import nn
    dev = torch.device("cuda")
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    tr = torch.tensor((Xtr - mu) / sd, device=dev)
    yt, wt = torch.tensor(ytr, dtype=torch.float32, device=dev), torch.tensor(wtr, device=dev)
    d, dg = Xtr.shape[1], Xtr.shape[1] - n_kenh

    class Cong(nn.Module):
        def __init__(self):
            super().__init__()
            self.gop = nn.Sequential(nn.Dropout(0.1), nn.Linear(dg, 64), nn.GELU(), nn.Dropout(0.3)) if dg else None
            self.dau = nn.Sequential(nn.Linear(n_kenh + (64 if dg else 0), 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

        def forward(self, x):
            h = x[:, :n_kenh] if self.gop is None else torch.cat([x[:, :n_kenh], self.gop(x[:, n_kenh:])], 1)
            return self.dau(h).squeeze(1)

    m = nn.Linear(d, 1).to(dev) if kieu == "lr" else Cong().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(EPOCHS):
        m.train()
        for b in torch.randperm(len(tr), generator=g).split(BATCH):
            b = b.to(dev)
            out = m(tr[b]).reshape(-1)
            loss = (nn.functional.binary_cross_entropy_with_logits(out, yt[b], reduction="none") * wt[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m, mu, sd


def oof(bos: list[Bo], dt: str, data: str, kieu: str) -> list[np.ndarray]:
    """Logit OOF cho tung bo trong bos. Fold k: hoc tren fold != k cua cac bo duoc phep (tn; hoac tn + ngoai)."""
    X = [b.Xk if dt == "kenh" else np.concatenate([b.Xk, b.Xg], 1) for b in bos]
    n_kenh = bos[0].Xk.shape[1]
    out = [np.zeros(len(b.ids), np.float32) for b in bos]
    dung = [b.nguon == "tn" or data == "tnngoai" for b in bos]
    for k in range(5):
        tr = [(x[b.fold != k], b.y[b.fold != k], np.array([f"{b.nguon}|{l}" for l in b.lang[b.fold != k]])) for x, b, ok in zip(X, bos, dung) if ok]
        Xtr, ytr, ntr = (np.concatenate(v) for v in zip(*tr))
        wtr = trong_so(ytr, ntr)
        Xte = np.concatenate([x[b.fold == k] for x, b in zip(X, bos)])
        p = np.mean([hoc_du_doan(Xtr, ytr, wtr, Xte, n_kenh, kieu, s) for s in SEEDS], 0)
        o = 0
        for b, arr in zip(bos, out):
            n = int((b.fold == k).sum())
            arr[b.fold == k] = p[o:o + n]
            o += n
    return out


# ------------------------------------------------------------------ cong + danh gia
def nguong_cong(tn: Bo, s_tn: np.ndarray, ngoai: Bo | None = None, s_ng: np.ndarray | None = None) -> dict:
    """{(lang, fold): nguong} = phan vi Q_CONG diem tep that cung ngon ngu o fold khac (tu nhien; them ngoai doi neu dua vao)."""
    th = {}
    for lg in sorted(set(tn.lang)):
        for f in range(5):
            v = [s_tn[(tn.y == 0) & (tn.lang == lg) & (tn.fold != f)]]
            if ngoai is not None:
                v.append(s_ng[(ngoai.y == 0) & (ngoai.lang == lg) & (ngoai.fold != f)])
            th[(lg, f)] = float(np.quantile(np.concatenate(v), Q_CONG))
    return th


def bao(b: Bo, s: np.ndarray, th: dict) -> dict[str, bool]:
    """{id: cong bao «co dau vet»}."""
    return {i: bool(x >= th[(lg, f)]) for i, x, lg, f in zip(b.ids, s, b.lang, b.fold)}


def auc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


_RECS: dict = {}


def he_thong_tn(ctx, gate: dict | None, ns: dict) -> dict:
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    out = {}
    key = tuple(sorted(ns.items()))
    if key not in _RECS:
        _RECS[key] = ctx.records(**ns)
    recs = _RECS[key]
    for s in ("v6natvi", "v6naten"):
        rs = []
        for r in recs:
            if r["set"] != s:
                continue
            if gate is not None and not gate.get(r["id"], True) and r["final"] in ED:
                r = F.make_record(r["id"], ctx.items[r["id"]], [], "01", [])
            rs.append(r)
        m = RC.metrics(rs)
        out[s[-2:]] = (float(m["2"]), float(m["4"]))
    return out


def ap_cong_nhan(nhan: dict, gate: dict | None) -> dict:
    """nhan {id: (nhan, l2)} -> ban sao da cam cong. Tep khong co diem cong (khong vector) giu nguyen. Ham thuan."""
    if gate is None:
        return dict(nhan)
    return {i: (("01", []) if (v[0] in ED and not gate.get(i, True)) else v) for i, v in nhan.items()}


# ------------------------------------------------------------------ bao cao
def pct(x: float) -> str:
    return f"{100 * x:.1f} %"


def lap_bao_cao(tn: Bo, ng: Bo, S: dict, ctx, teps, bo_qua: Counter) -> list[str]:
    import mo_phong as MP
    with open(NGUONG_GOP_PKL, "rb") as fh:
        KQ = pickle.load(fh)
    L = ["# Cổng 01 bản 1 — THỬ NGHIỆM (GPU fp32, OOF)", "",
         "Sinh bởi `lanes/P2/cong01/hoc_cong.py`. Cổng học «tệp có dấu vết sửa (02 / 03)» so với «tệp thật (01)».",
         f"Tập tự nhiên natvi / naten {len(tn.ids)} tệp (OOF theo người nói). Ghi âm ngoài đời {len(ng.ids)} tệp (OOF theo nhóm kênh); bỏ: {dict(bo_qua)}.",
         "Nhóm giữ riêng (tập đo chung) không vào học, không vào đánh giá. Mọi số ở đây là OOF / dev, chưa phải số nộp (số nộp theo int8 trên CPU).", "",
         "Luật cắm (P0 câu 8): ngưỡng cổng = phân vị 90 % điểm cổng của tệp thật tự nhiên cùng ngôn ngữ ở fold khác; tệp dưới ngưỡng đang bị gán 02 / 03 → 01.",
         "Cột «ngưỡng gộp»: phân vị 90 % lấy trên tệp thật tự nhiên **và** ngoài đời (fold khác).", "",
         "Biến thể: A = điểm kênh, chỉ tập tự nhiên, hồi quy logistic (gần baseline tài liệu) · B = điểm kênh + vector XLS-R ba tầng, chỉ tự nhiên · "
         "C = điểm kênh, tự nhiên + ngoài đời · D = điểm kênh + vector XLS-R, tự nhiên + ngoài đời. B–D: mạng hai lớp, 3 hạt giống.", "",
         "## 1. Khả năng tách và tỉ lệ tệp bị cổng báo", "",
         "| Biến thể | AUC tự nhiên vi / en | AUC ngoài đời vi / en | Tệp thật tự nhiên bị báo vi / en | Tệp thật ngoài đời bị báo vi / en (ngưỡng tự nhiên) | (ngưỡng gộp) |",
         "|---|---|---|---|---|---|"]
    G = {}
    for ten, (s_tn, s_ng) in S.items():
        th, thg = nguong_cong(tn, s_tn), nguong_cong(tn, s_tn, ng, s_ng)
        G[ten] = {"tn": {**bao(tn, s_tn, th), **bao(ng, s_ng, th)}, "gop": {**bao(tn, s_tn, thg), **bao(ng, s_ng, thg)}}
        c = []
        for b, s in ((tn, s_tn), (ng, s_ng)):
            c.append(" / ".join(f"{auc(b.y[b.lang == lg], s[b.lang == lg]):.3f}" for lg in ("vi", "en")))
        for b, g in ((tn, "tn"), (ng, "tn"), (ng, "gop")):
            c.append(" / ".join(pct(np.mean([G[ten][g][i] for i, yy, lg in zip(b.ids, b.y, b.lang) if yy == 0 and lg == L_])) for L_ in ("vi", "en")))
        L.append(f"| {ten} | " + " | ".join(c) + " |")
    L += ["", "## 2. Tập tự nhiên trước / sau khi cắm cổng (OOF; Req 2 = bắt sửa, Req 4 = vu oan)", "",
          "| Biến thể | ngân sách | vi Req 2 | vi Req 4 | en Req 2 | en Req 4 |", "|---|---|---|---|---|---|"]
    for ten_ns, ns in NS.items():
        for ten in ("không cổng",) + tuple(S):
            m = he_thong_tn(ctx, None if ten == "không cổng" else G[ten]["tn"], ns)
            L.append(f"| {ten} | {ten_ns} | {m['vi'][0]:.3f} | {pct(m['vi'][1])} | {m['en'][0]:.3f} | {pct(m['en'][1])} |")
    L += ["", "## 3. Ghi âm ngoài đời trước / sau khi cắm cổng (giải mã lại điểm e2e GPU, nhóm không giữ riêng)", "",
          "Hai cách đặt ngưỡng kênh: `tn_hc` ≈ sản phẩm hiện tại; `max_diem` = cách «max» đề nghị P0 (`KET_QUA_NGUONG_GOP.md`). Ngưỡng cổng: tự nhiên.", "",
          "| Bộ | ngân sách / ngưỡng kênh | Cổng | Req 2 bắt sửa | Req 4 vu oan |", "|---|---|---|---|---|"]
    tc = MP.tap_con(teps, False)
    for ten_ns in NS:
        for cd in ("tn_hc", "max_diem"):
            for ten in ("không cổng",) + tuple(S):
                nh = ap_cong_nhan(KQ[ten_ns]["nhan"][cd], None if ten == "không cổng" else G[ten]["tn"])
                for bo, ts in tc.items():
                    m = MP.chi_tieu(ts, nh)["m"]
                    L.append(f"| {bo} | {ten_ns} / `{cd}` | {ten} | {MP.ti_le(*m['req2'])} | **{MP.ti_le(*m['req4'])}** |")
    return L


# ------------------------------------------------------------------ chay
def chay() -> None:
    import mo_phong as MP
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    sys.stdout.reconfigure(encoding="utf-8")
    ctx = F9.Ctx9("fuse1", "fuse1", "h2", F.NAT_SETS)
    tn = nap_tu_nhien(ctx)
    teps, _ = MP.nap_cao()
    ng, bo_qua = nap_ngoai(teps)
    if bo_qua["khong_vector"]:
        raise SystemExit(f"{bo_qua['khong_vector']} tep ngoai doi khong co vector gop - cong chi ap tren mot phan, trich them truoc")
    print(f"tu nhien {len(tn.ids)} (sua {tn.y.sum()}) · ngoai doi {len(ng.ids)} (sua {ng.y.sum()}) · bo qua {dict(bo_qua)}", flush=True)
    S = {}
    for ten, (dt, data, kieu) in BIEN_THE.items():
        S[ten] = tuple(oof([tn, ng], dt, data, kieu))
        print(ten, "xong", flush=True)
    with open(OUT_PKL, "wb") as fh:
        pickle.dump({"tn": tn, "ngoai": ng, "S": S, "bien_the": BIEN_THE}, fh)
    L = lap_bao_cao(tn, ng, S, ctx, teps, bo_qua)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("->", OUT_MD)


def selftest() -> None:
    P = np.zeros((100, 6), np.float32)
    P[10:20, 0] = 0.9
    v = dac_trung_kenh(P, np.array([0.1, 0.2, 0.3]))
    assert v.shape == (4 * 6 + 1 + 3,) and v[0] > 2 and abs(v[4 * 6] - np.log(2.0)) < 1e-5
    w = trong_so(np.array([0, 0, 0, 1]), np.array(["a", "a", "a", "a"]))
    assert abs(w[:3].sum() / w[3] - np.sqrt(3)) < 1e-5 and abs(w.mean() - 1) < 1e-5
    b = Bo(["x", "y", "z", "t"], np.zeros((4, 1)), np.zeros((4, 1)), np.array([0, 0, 1, 0]), np.array([0, 1, 1, 2]), np.array(["vi"] * 4), "tn")
    th = nguong_cong(b, np.array([0.1, 0.2, 0.9, 0.3]))
    assert th[("vi", 1)] == np.quantile([0.1, 0.3], Q_CONG)                # tep sua va tep fold 1 khong vao nguong fold 1
    g = bao(b, np.array([0.1, 0.2, 0.9, 0.3]), th)
    nh = ap_cong_nhan({"x": ("02", ["a"]), "z": ("03", ["b"]), "q": ("02", [])}, g)
    assert nh["x"] == ("01", []) and nh["z"] == ("03", ["b"]) and nh["q"] == ("02", [])
    print("hoc_cong selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        chay()
