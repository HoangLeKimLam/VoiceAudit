# -*- coding: utf-8 -*-
"""m03 / huong 4: DAU CTC tieng Viet tu hoc tren XLS-R Gustking DONG BANG (Apache-2.0; dung khung ma pipeline da tinh, encoder cat 16 tang
nhu v6/product/pipeline.py) -> entropy posterior tai moi lam cot HGB kenh xoa. RTF ~ +0 (chi them dau nho tren hidden state co san).
Du lieu hoc (giay phep mo): FOSD (CC BY 4.0, 25 917 cau) + Common Voice 17 vi train + other (CC0). Giu lai CV vi test de chon tang (CER).
  selftest
  hoc                 (GPU) 3 dau CTC song song tren hs[8] / hs[12] / hs[16]; chon tang theo CER CV test (KHONG nhin nhan xoa) -> ctc_heads.pt, ctc_chon.json
  trich               (GPU) posterior ca tep (khuc 20 s) cho moi tep natvi / naten co ung vien xoa (3 nen) -> dac trung tai ung vien -> ctc_viet_nat.pkl
                      roi BUOC 0 (cong nhu m03.s0: vi Δ dai cao >= +0,02, P > 0,95; en >= 0) -> N1111_M03_CTC.md; DAT -> xep 10_m03ctc_c_cong
  cong                (CPU) cong §8 3 seed @0,5 % (= m03.cong, doi cache / bang / ten OOF) -> DAT: 30_m03ctc_chinhthuc
Bien moi truong: M03C_LIM (smoke: so cau / tep)."""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import re
import sys
import tarfile
import time
import unicodedata

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m03 as M  # noqa: E402  (m03.py cung thu muc: nap_F, buoc0_so, dat0, cong, ghi_context ...)

C = M.C
CD = M.CD
RAW = "/data/work/longvnm/local/VoiceAudit_dl/e4_ngoai/raw"
NAME = "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"
LAYERS = (8, 12, 16)
SR, DT = 16000, 0.02
HEADS = os.path.join(CD, "ctc_heads.pt")
CHON = os.path.join(CD, "ctc_chon.json")
CACHE = os.path.join(CD, "ctc_viet_nat.pkl")
MD = os.path.join(C.DEM, "N1111_M03_CTC.md")
LIM = int(os.environ.get("M03C_LIM", "0"))
CHU = "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệfghiìíỉĩịjklmnoòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvwxyỳýỷỹỵz'"
VOCAB = ["_", " "] + list(CHU)                                        # 0 = blank
IDX = {c: k for k, c in enumerate(VOCAB)}


# ---------------------------------------------------------------- du lieu
def chuan(s: str) -> str | None:
    """NFC, chu thuong, bo dau cau; cau co chu so -> None (khong biet cach doc)."""
    s = unicodedata.normalize("NFC", s).lower()
    if re.search(r"\d", s):
        return None
    s = "".join(ch if ch in IDX else " " for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def ve16k(x: np.ndarray, sr: int) -> np.ndarray:
    from math import gcd
    from scipy.signal import resample_poly
    x = x.mean(1) if x.ndim > 1 else x
    g = gcd(SR, sr)
    return (resample_poly(x, SR // g, sr // g) if sr != SR else x).astype(np.float32)


def doc_mp3(b: bytes) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(b), dtype="float32")
    return ve16k(x, sr)


def nguon(phan: str):
    """yield (am thanh 16 kHz, chuoi) — phan 'hoc' (FOSD + CV train + other) hoac 'thu' (CV test)."""
    import pyarrow.parquet as pq
    if phan == "hoc":
        for f in ("fosd_0.parquet", "fosd_1.parquet"):
            for b in pq.ParquetFile(os.path.join(RAW, f)).iter_batches(batch_size=64, columns=["audio", "transcription"]):
                for r in b.to_pylist():
                    yield r["audio"]["bytes"], r["transcription"]
    for sp in (("train", "other") if phan == "hoc" else ("test",)):
        ref = {}
        for ln in open(os.path.join(RAW, f"cv_vi_{sp}.tsv"), encoding="utf-8").read().split("\n")[1:]:
            c = ln.split("\t")
            if len(c) > 3:
                ref[c[1]] = c[3]
        with tarfile.open(os.path.join(RAW, f"cv_vi_{sp}_0.tar")) as t:
            for m in t:
                n = os.path.basename(m.name)
                if m.isfile() and n in ref:
                    yield t.extractfile(m).read(), ref[n]


def mau(phan: str, lim: int = 0):
    """yield (x, ids) da loc: 1-15 s, chuoi hop le."""
    n = 0
    for b, s in nguon(phan):
        s = chuan(s or "")
        if s is None:
            continue
        try:
            x = doc_mp3(b)
        except Exception:                                             # mp3 hong -> bo
            continue
        if not SR <= len(x) <= 15 * SR:
            continue
        yield x, [IDX[ch] for ch in s]
        n += 1
        if lim and n >= lim:
            return


# ---------------------------------------------------------------- mo hinh
def encoder(dev: str):
    from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
    fx = AutoFeatureExtractor.from_pretrained(NAME)
    full = AutoModelForAudioClassification.from_pretrained(NAME)
    m = full.wav2vec2.eval()
    m.encoder.layers = m.encoder.layers[:max(LAYERS)]                 # = pipeline.py: hs[16] co layer_norm cuoi nhu ban nop
    for p in m.parameters():
        p.requires_grad_(False)
    return fx, m.to(dev)


def head(V: int = len(VOCAB)):
    import torch.nn as nn

    class H(nn.Module):
        def __init__(s):
            super().__init__()
            s.ln, s.a = nn.LayerNorm(1024), nn.Linear(1024, 256)
            s.c1, s.c2 = nn.Conv1d(256, 256, 5, padding=2), nn.Conv1d(256, 256, 5, padding=2)
            s.o, s.g = nn.Linear(256, V), nn.GELU()

        def forward(s, h):                                            # (B, T, 1024) -> log-prob (B, T, V)
            z = s.g(s.a(s.ln(h))).transpose(1, 2)
            z = s.g(s.c2(s.g(s.c1(z)))).transpose(1, 2)
            return s.o(z).log_softmax(-1)
    return H()


def hs(fx, m, xs: list, dev: str):
    """hidden states (dict tang -> (B, T, 1024) float32) + so khung moi cau."""
    import torch
    iv = fx([x for x in xs], sampling_rate=SR, return_tensors="pt", padding=True, return_attention_mask=True)
    x, am = iv.input_values.to(dev), iv.attention_mask.to(dev)
    with torch.no_grad(), torch.autocast("cuda", enabled=dev.startswith("cuda")):
        h = m(x, attention_mask=am, output_hidden_states=True).hidden_states
    n = m._get_feat_extract_output_lengths(am.sum(1)).long()
    return {k: h[k].float() for k in LAYERS}, n


def lo(batch_iter, toi_da_s: float = 120.0, toi_da_n: int = 12):
    B, s = [], 0.0
    for x, y in batch_iter:
        B.append((x, y)); s += len(x) / SR
        if s >= toi_da_s or len(B) >= toi_da_n:
            yield B; B, s = [], 0.0
    if B:
        yield B


def tron(it, n: int = 256, seed: int = 0):
    rng = np.random.default_rng(seed); buf = []
    for v in it:
        buf.append(v)
        if len(buf) >= n:
            yield buf.pop(int(rng.integers(len(buf))))
    rng.shuffle(buf)
    yield from buf


def cer(a: list, b: list) -> int:
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def tham(lp: np.ndarray) -> list:
    """giai ma tham CTC."""
    a = lp.argmax(-1); out, prev = [], 0
    for k in a:
        if k != prev and k != 0:
            out.append(int(k))
        prev = k
    return out


def hoc(epochs: int = 2) -> None:
    import torch
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(CD, exist_ok=True)
    fx, m = encoder(dev)
    H = {k: head().to(dev) for k in LAYERS}
    opt = torch.optim.AdamW([p for h in H.values() for p in h.parameters()], lr=1e-3, weight_decay=1e-2)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    t0, step = time.time(), 0
    for ep in range(epochs):
        for g in opt.param_groups:
            g["lr"] = 1e-3 if ep == 0 else 3e-4
        tong = {k: 0.0 for k in LAYERS}; nb = 0
        for B in lo(tron(mau("hoc", LIM), seed=ep)):
            h, n = hs(fx, m, [b[0] for b in B], dev)
            y = torch.tensor([c for b in B for c in b[1]], device=dev); yl = torch.tensor([len(b[1]) for b in B], device=dev)
            loss = 0
            for k in LAYERS:
                l = ctc(H[k](h[k]).transpose(0, 1), y, n, yl); loss = loss + l; tong[k] += float(l)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; nb += 1
            if step % 200 == 0 or (LIM and step % 5 == 0):
                print(f"ep {ep} buoc {step} " + " ".join(f"L{k} {tong[k] / nb:.3f}" for k in LAYERS) + f" ({time.time() - t0:.0f}s)", flush=True)
                tong = {k: 0.0 for k in LAYERS}; nb = 0
    torch.save({k: H[k].state_dict() for k in LAYERS}, HEADS)
    # chon tang theo CER tren CV vi test (tap giu lai, khong lien quan nhan xoa)
    e, n_ = {k: 0 for k in LAYERS}, 0
    for B in lo(mau("thu", LIM)):
        h, n = hs(fx, m, [b[0] for b in B], dev)
        for k in LAYERS:
            lp = H[k](h[k]).detach().cpu().numpy()
            for j, b in enumerate(B):
                e[k] += cer(tham(lp[j, :int(n[j])]), b[1])
        n_ += sum(len(b[1]) for b in B)
    r = {f"L{k}": e[k] / max(n_, 1) for k in LAYERS}
    L = min(LAYERS, key=lambda k: e[k])
    json.dump({"layer": L, "cer": r, "buoc": step, "giay": round(time.time() - t0)}, open(CHON, "w"))
    print("CER CV vi test:", r, "-> chon L", L, flush=True)


# ---------------------------------------------------------------- trich + buoc 0
def dac_trung(P: np.ndarray, k: int) -> dict:
    """P posterior (n, V) cua cua so +-1 s, ung vien o khung k (nhu ban do NC: entropy +-2 khung - trung vi cua so, JS 80 ms, tut do tin)."""
    ent = -(P * np.log(P + 1e-9)).sum(1)
    L, R = P[max(0, k - 4):k].mean(0), P[k + 1:k + 5].mean(0)
    Mx = (L + R) / 2
    js = 0.5 * ((L * np.log((L + 1e-9) / (Mx + 1e-9))).sum() + (R * np.log((R + 1e-9) / (Mx + 1e-9))).sum())
    loc = slice(max(0, k - 2), k + 3); mx = P.max(1)
    return {"B_ent": float(ent[loc].mean() - np.median(ent)), "B_js": float(js), "B_conf_dip": float(np.median(mx) - mx[loc].min())}


def hau_nghiem(fx, m, Hd, L: int, x: np.ndarray, dev: str) -> np.ndarray:
    """posterior ca tep (khuc 20 s, khong chong) -> (T, V)."""
    out = []
    for s in range(0, max(1, len(x)), 20 * SR):
        seg = x[s:s + 20 * SR]
        if len(seg) < SR // 2:
            break
        h, n = hs(fx, m, [seg], dev)
        out.append(Hd(h[L])[0, :int(n[0])].exp().detach().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((1, len(VOCAB)), np.float32)


def trich() -> None:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = json.load(open(CHON))["layer"]
    fx, m = encoder(dev)
    Hd = head().to(dev); Hd.load_state_dict(torch.load(HEADS, map_location=dev)[L]); Hd.eval()
    items = C.items_nat()
    can = {}
    for n in [n for n in M.NEN if not LIM or n != "ft4vs2"]:          # smoke: khong dung feat ft4vs2 (job f2 tinh)
        for i, o in M.nap_F(n, items).items():
            for t, c in zip(o["t"], o["c"]):
                if c == 1:
                    can.setdefault(i, set()).add(int(t))
    ids = sorted(can)[:LIM or None]
    cache, t0 = {}, time.time()
    for j, i in enumerate(ids):
        P = hau_nghiem(fx, m, Hd, L, M.doc_wav(items[i]["wav"]), dev)
        for t in can[i]:
            a = max(0, t - 50)
            cache[(i, t)] = dac_trung(P[a:t + 51], min(t, len(P) - 1) - a)
        if j % 1000 == 0:
            print(j, len(ids), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(cache, open(CACHE + ".tmp", "wb")); os.replace(CACHE + ".tmp", CACHE)
    print(f"trich L{L}: {len(ids)} tep, {len(cache)} ung vien, {time.time() - t0:.0f}s", flush=True)
    if not LIM:
        buoc0(items, cache, L)


def buoc0(items: dict, cache: dict, L: int) -> None:
    F = M.nap_F("ft4v", items)
    g = pickle.load(open(os.path.join(C.OOF_DIR, "vft4v.pkl"), "rb"))
    ch = json.load(open(CHON))
    R, out = {}, [f"# N1111 M03_CTC — đầu CTC tiếng Việt tự học (FOSD CC BY 4.0 + CV vi CC0) trên XLS-R Gustking đóng băng (Apache-2.0), entropy tại mối → cột HGB kênh xoá ({time.strftime('%d/%m %H:%M')}, tự ghi)", "",
                  f"Tầng chọn theo CER CV vi test (không nhìn nhãn xoá): **L{L}** — CER {', '.join(f'{k} {v:.3f}' for k, v in ch['cer'].items())}; {ch['buoc']} bước, {ch['giay']} s.", "",
                  "## Bước 0 — AUC mức ứng viên (nền ft4v; dương = ứng viên xoá y = 1, âm = ứng viên trên tệp thật; vi bỏ VSS; LR theo fold [logit s] → [+3 cột]; bootstrap người nói 300)", "",
                  "| ngôn ngữ | n (dương / âm) | AUC riêng B_ent / B_js / B_conf_dip | AUC s → s+CTC | ΔAUC (SE, P>0) | Δ dải cao (SE, P>0) |", "|---|---|---|---|---|---|"]
    for lang in ("vi", "en"):
        rows, X = [], []
        for i, o in F.items():
            it = items[i]; mt = it["meta"]
            if mt.get("lang") != lang or (lang == "vi" and str(mt.get("source")) == "vss"):
                continue
            P = np.asarray(g[i], np.float32)
            for t, c, y in zip(o["t"], o["c"], o["y"]):
                if c == 1 and (y == 1 or it["real"]):
                    rows.append(dict(y=int(y), s=float(P[min(int(t), len(P) - 1), 1]), fold=it["fold"], person=mt.get("person")))
                    X.append([cache[(i, int(t))][k] for k in M.COLS])
        r = R[lang] = M.buoc0_so(rows, np.array(X, float))
        out.append(f"| {lang} | {r['n']} ({r['duong']} / {r['am']}) | " + " / ".join(f"{r['rieng'][k]:.3f}" for k in M.COLS)
                   + f" | {r['auc0']:.3f} → {r['auc1']:.3f} | {r['d']:+.4f} ({r['se']:.4f}, {r['p']:.2f}) | {r['dh']:+.4f} ({r['seh']:.4f}, {r['ph']:.2f}) |")
        print(out[-1], flush=True)
    out.append("\nĐối chiếu: mô hình vi NC (wav2vec2-base-vietnamese-250h, chỉ đo) vi ΔAUC +0,0067, Δ dải cao +0,0404 (P 0,99); espeak Apache (cổng 0 m03 trượt) +0,0055 (P 0,81).\n")
    ok, s = M.dat0(R)
    out += [f"**Cổng 0: {'ĐẠT' if ok else 'TRƯỢT'}** — {s}", ""]
    if ok:
        open(os.path.join(M.CHO, "10_m03ctc_c_cong.job"), "w").write(
            "# ETA: 60\n# GPU: 0\n# m03ctc cong §8 (tu tao boi cong 0 DAT): 3 seed @0,5 % + dai -> N1111_M03_CTC.md\nset -euo pipefail\n"
            "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\nnice -n 19 .venv/bin/python -X utf8 -B experts/P4/n1111/m03_xoa_tinhieu/ctc.py cong\n")
        out.append("→ đã xếp `10_m03ctc_c_cong` (cổng §8).")
    open(MD, "w", encoding="utf-8").write("\n".join(out) + "\n")
    if not ok:
        M.ghi_context("§34 m03 đầu CTC tiếng Việt cổng 0 TRƯỢT (tự ghi)", "đầu CTC FOSD+CV trên XLS-R đóng băng, entropy tại mối kênh xoá: bước 0 trượt — xem N1111_M03_CTC.md",
                      "\n".join(out[-8:]))
    print("\n".join(out[-3:]), flush=True)


# ---------------------------------------------------------------- cong §8 (dung lai m03.cong, doi cache / bang / ten OOF / RTF)
def rtf_dau(F: dict, items: dict) -> tuple[float, float, float]:
    """RTF phan THEM = chi dau CTC tren hidden state pipeline da tinh (CPU 1 luong, 10 s khung). Tra (cpu-s / s am thanh, 1, RTF)."""
    import torch
    torch.set_num_threads(1)
    L = json.load(open(CHON))["layer"]
    Hd = head(); Hd.load_state_dict(torch.load(HEADS, map_location="cpu")[L]); Hd.eval()
    h = torch.randn(1, 500, 1024)
    with torch.no_grad():
        Hd(h); t0 = time.process_time()
        for _ in range(10):
            Hd(h)
    per = (time.process_time() - t0) / 10 / 10.0
    return per, 1.0, per


def cong() -> None:
    # ponytail: dung lai m03.cong bang cach doi bien module (cache / bang / ten OOF / RTF / job 30_) thay vi chep 60 dong
    M.CACHE, M.MD, M.K, M.rtf = CACHE, MD, "m03ctc", rtf_dau
    M.JOB30 = M.JOB30.replace("m03_xoa_tinhieu chinh thuc", "m03ctc chinh thuc").replace("chinh_thuc.sh", "chinh_thuc_ctc.sh")
    goc = M.ghi_context
    M.ghi_context = lambda muc, tom, noi: goc(muc.replace("m03_xoa_tinhieu", "m03 đầu CTC tiếng Việt"), tom.replace("entropy CTC espeak", "entropy đầu CTC FOSD+CV").replace("N1111_M03_XOA_TINHIEU.md", "N1111_M03_CTC.md"), noi)
    cho, tam = M.CHO, os.path.join(CD, "_cho_tam")                   # job 30_ do M.cong tao: viet vao thu muc tam roi doi ten -> hang doi khong phat nham ten cu
    os.makedirs(tam, exist_ok=True); M.CHO = tam
    M.cong()
    open(MD, "a", encoding="utf-8").write("(RTF ở bảng trên = cpu-s đầu CTC / giây âm thanh × 1: đầu chạy cả tệp trên hidden state pipeline đã tính; encoder +0.)\n")
    p = os.path.join(tam, "30_m03_xoa_tinhieu_chinhthuc.job")
    if os.path.exists(p):
        os.replace(p, os.path.join(cho, "30_m03ctc_chinhthuc.job"))
        open(MD, "a", encoding="utf-8").write("(job 30_ đổi tên thành `30_m03ctc_chinhthuc`.)\n")


def selftest() -> None:
    assert chuan("Xin chào, Việt Nam!") == "xin chào việt nam" and chuan("năm 2024") is None
    assert cer(list("abc"), list("abd")) == 1 and cer([], list("ab")) == 2
    lp = np.log(np.eye(len(VOCAB))[[0, 3, 3, 0, 3, 1, 1, 4]] * 0.9 + 0.1 / len(VOCAB))
    assert tham(lp) == [3, 3, 1, 4]
    import torch
    H = head(); o = H(torch.randn(2, 30, 1024)); assert o.shape == (2, 30, len(VOCAB)) and torch.allclose(o.exp().sum(-1), torch.ones(2, 30), atol=1e-4)
    P = np.full((101, len(VOCAB)), 1e-3); P[:, 0] = 1; P /= P.sum(1, keepdims=True)
    Q = P.copy(); Q[48:53] = 1 / len(VOCAB)
    assert dac_trung(Q, 50)["B_ent"] > 1 and abs(dac_trung(P, 50)["B_ent"]) < 1e-9
    assert set(dac_trung(P, 50)) == set(M.COLS)
    print("ctc selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("buoc", choices=["selftest", "hoc", "trich", "cong", "dem"])
    ap.add_argument("--epochs", type=int, default=2)
    a = ap.parse_args()
    if a.buoc == "dem":                                              # dem du lieu hoc (smoke)
        n = s = 0
        for x, y in mau("hoc", LIM):
            n += 1; s += len(x) / SR
        print(f"hoc: {n} cau, {s / 3600:.2f} h")
    elif a.buoc == "hoc":
        hoc(a.epochs)
    else:
        {"selftest": selftest, "trich": trich, "cong": cong}[a.buoc]()
