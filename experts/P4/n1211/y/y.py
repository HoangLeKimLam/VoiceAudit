# -*- coding: utf-8 -*-
"""Luong Y (lanes/P4/moi_0612/BAO_Y.md, huong D1): vang TRUOC roi moi xoa -> mau hoc moi, HOC TIEP LoRA cot xoa W6B2.
  sinh                 (CPU) host tep that natvi/naten (tap HOC) -> vang (RIR C2 + k02) -> xoa bang e2_sua_thuoc._span/sua
                       -> cache/n1211_y/{wav/, tam_y.pkl (= tam_b2 + nhom y o CUOI), thu.json (bo THU fold 0)}
  hoc --fold f         (GPU) hoc tiep tu m_w6b2{SFX}_f{f}.pt, 600 buoc, lo 28 tam_b2 + 4 y -> cache/n1211_y/m_w6b2y{SFX}_f{f}.pt
  day --tag T [--bo thu]  (GPU) = ssl_ft8.day voi CD = cache/n1211_y -> day_ft{T}[_thu].pkl
  cong                 (CPU) cong buoc 0 -> experts/P4/dem/N1211_Y.md
  selftest
Moi truong: FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2 (cau hinh W6), FT_SEED."""
import argparse, hashlib, json, os, pickle, random, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"
for p in ("", "experts/P4/n1116/vong_1118", "experts/P4/n1118/b2"):
    sys.path.insert(0, os.path.join(KHO, p))
from experts.P4 import common as C  # noqa: E402
from experts.P4 import e2_sua_thuoc as E2  # noqa: E402

CD = os.path.join(KHO, "experts", "P4", "cache", "n1211_y"); WAV = os.path.join(CD, "wav")
TAM_B2 = os.path.join(KHO, "experts", "P4", "cache", "n1120_b2", "tam_b2.pkl"); TAM_Y = os.path.join(CD, "tam_y.pkl"); THU = os.path.join(CD, "thu.json")
FT8 = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong", "ft8")
SR = 16000; KIEU = ("S1", "S2", "S3", "S4", "F"); HW = 25


# ---------------- sinh ----------------
def rir():
    """(phan HOC, phan THU): rir_bank_day (C2) noi rir_k02 (k02); chi so % 5 == 0 -> THU."""
    H = []
    for p in ("rir_bank_day.npz", "n1011_k02_vang/rir_k02.npz"):
        H += [np.asarray(h, np.float32) for h in np.load(os.path.join(KHO, "experts", "P4", "cache", p), allow_pickle=True)["h"]]
    return [h for k, h in enumerate(H) if k % 5], [h for k, h in enumerate(H) if k % 5 == 0]


def vang(z, h):
    """= ham vang cua e2_sua_thuoc.sinh (p4_vangtruoc): chap RIR cat tu dinh |h|, chuan dinh ve dinh ban kho."""
    from scipy.signal import fftconvolve
    k0 = int(np.argmax(np.abs(h))); w = fftconvolve(z, h[k0:])[:len(z)].astype(np.float32)
    return (w / (np.abs(w).max() + 1e-9) * max(np.abs(z).max(), 1e-3)).astype(np.float32)


def lang_nl(x, min_s=0.08):
    """[(a, b, im)] giay: chuoi khung 10 ms < E2.nguong_lang dai >= min_s, cach dau / cuoi >= 0,3 s; im = tam khung im nhat."""
    e = E2.db10(x); thr = E2.nguong_lang(e); out = []; j = 0; n = len(e)
    while j < n:
        if e[j] >= thr:
            j += 1; continue
        k = j
        while k < n and e[k] < thr:
            k += 1
        if (k - j) / 100 >= min_s and j >= 30 and k <= n - 30:
            out.append((j / 100, k / 100, (j + int(np.argmin(e[j:k])) + 0.5) / 100))
        j = k
    return out


def mot(x, P, h, rng):
    """1 bien the: cho lang P tim tren ban KHO; doan loi giua hai cho lang = 'tu'. -> (y, joint, t_cat_a, t_cat_b, xr) | None."""
    px = {k + 1: p for k, p in enumerate(P)}; sp = E2._span(px, len(P) + 2, rng, "xoa")
    if not sp:
        return None
    xr = vang(x, h); kieu = rng.choice(KIEU); o = E2.sua(xr, px, "xoa", sp[0], sp[1], kieu)
    if o is None:
        return None
    return o[0], o[1]["joint"], E2.diem(xr, px[sp[0]], kieu) / SR, E2.diem(xr, px[sp[1] + 1], kieu) / SR, xr


def hosts():
    import b2
    from v6.data.lockbox import Guard
    items = C.items_nat(); cam = b2.host_cam()
    for r in json.load(open(os.path.join(KHO, "data_labels", "v6", "p4_xacnhan_ngoai", "manifest.json"), encoding="utf-8")):
        m = r.get("meta") or {}; cam |= {str(x) for x in (r.get("src"), m.get("host_file"), m.get("src"), m.get("goc")) if x}
    g = Guard(set_name="p4_y_hoc", allow_unknown_ids=True)
    return {i: it for i, it in items.items() if it["set"] in C.NAT and it.get("cfg") == "goc" and it.get("real") and it.get("wav")
            and not (it["set"] == "v6natvi" and str(it["meta"].get("source")) == "vss") and not it["meta"].get("giu_kin") and i not in cam
            and g.why({"id": i, "meta": it["meta"]}) is None}


def ghi(ten, y):
    import soundfile as sf
    p = os.path.join(WAV, ten + ".wav"); sf.write(p + ".tmp.wav", np.clip(y, -1, 1), SR, subtype="PCM_16"); os.replace(p + ".tmp.wav", p); return p


def sinh(a):
    import soundfile as sf
    os.makedirs(WAV, exist_ok=True); Hh, Ht = rir(); H = hosts(); rows, thu, bo = [], [], 0; t0 = time.time()
    for n, i in enumerate(sorted(H)):
        it = H[i]; x = sf.read(it["wav"], dtype="float32")[0]; x = x.mean(1) if x.ndim > 1 else x
        P = lang_nl(x); f = int(it["fold"]); vi = it["set"] == "v6natvi"
        for phan, bank in (("h", Hh),) + ((("t", Ht),) if f == 0 else ()):
            rng = random.Random(int(hashlib.md5(f"{i}|{phan}".encode()).hexdigest()[:8], 16))
            for v in range(3):
                o = None
                for _ in range(5):
                    o = mot(x, P, bank[rng.randrange(len(bank))], rng)
                    if o:
                        break
                if not o:
                    bo += 1; continue
                y, tj, ta, tb, xr = o; k = f"{i}_{phan}{v}"; py = ghi(k, y)
                if phan == "h":
                    pr = ghi(k + "r", xr)
                    rows += [(k, tj, 1, f, vi, py), (k + "r", ta, 0, f, vi, pr), (k + "r", tb, 0, f, vi, pr)]
                else:
                    thu.append({"id": k, "wav": py, "joint": tj, "fold": f, "lang": "vi" if vi else "en", "real": False})
            if phan == "t":
                thu.append({"id": f"{i}_tr", "wav": ghi(f"{i}_tr", vang(x, Ht[rng.randrange(len(Ht))])), "joint": None, "fold": f, "lang": "vi" if vi else "en", "real": True})
        if n % 50 == 0:
            print(f"  {n}/{len(H)} host, {len(rows)} hang, {len(thu)} thu, {time.time() - t0:.0f}s", flush=True)
    T = pickle.load(open(TAM_B2, "rb")); n0 = len(T["id"]); m = len(rows); yy = np.array([r[2] for r in rows])
    new = {"id": np.array([r[0] for r in rows]), "tc": np.array([r[1] for r in rows]), "nhom": np.array(["y"] * m), "y": yy.astype(T["y"].dtype),
           "x1": np.full(m, np.nan), "fold": np.array([r[3] for r in rows], T["fold"].dtype), "vi": np.array([r[4] for r in rows]),
           "real": yy == 0, "vss": np.zeros(m, bool), "kind": np.where(yy == 1, "vt_xoa", "vt_that"), "fade": np.full(m, np.nan),
           "h6": np.full(m, np.nan), "h6m": np.full(m, np.nan)}
    T2 = {k: (np.concatenate([T[k], new[k]]) if k != "wav" else {**T["wav"], **{r[0]: r[5] for r in rows}}) for k in T}
    assert (T2["id"][:n0] == T["id"]).all() and set(T2) == set(T)
    pickle.dump(T2, open(TAM_Y + ".tmp", "wb")); os.replace(TAM_Y + ".tmp", TAM_Y)
    json.dump(thu, open(THU, "w"), ensure_ascii=False)
    from collections import Counter
    print(f"sinh: {len(H)} host, bo {bo} bien the; tam_y = {n0} + y {m} (duong {int(yy.sum())}); fold {dict(Counter(new['fold'].tolist()))}; "
          f"thu {Counter((r['lang'], r['real']) for r in thu)}; {time.time() - t0:.0f}s", flush=True)


# ---------------- hoc tiep ----------------
def hoc(a):
    import torch
    import ssl_ft8 as M
    assert M.ONLINE and M.DOAN == 6 and M.K == 6, "phai chay cau hinh W6"
    torch.set_num_threads(2); dev = "cuda"; f = a.fold
    giu = int(os.environ.get("FT8_GIU_MB", "0"))
    if giu:
        x = torch.empty(giu << 20, dtype=torch.uint8, device=dev); del x
    T = pickle.load(open(TAM_Y, "rb")); N, P, lay = M.truc_tuyen(T, 0, dev)
    layers, head = M.mo_hinh(dev, torch.float16); W = M.trainable(layers, head)
    S = torch.load(os.path.join(FT8, f"m_w6b2{M.SFX}_f{f}.pt"), map_location=dev); assert set(S) == set(W)
    for k, v in S.items():
        W[k].data.copy_(v)
    Y = T["y"].astype(np.float32); isy = T["nhom"] == "y"
    tr0, tr1 = np.where((T["fold"] != f) & ~isy)[0], np.where((T["fold"] != f) & isy)[0]
    lr = (1e-4, 2e-2 / 3, 1e-3 / 3)
    opt = torch.optim.AdamW([{"params": [p for n, p in W.items() if n.startswith("L.")], "lr": lr[0]},
                             {"params": [head.w], "lr": lr[1], "weight_decay": 0},
                             {"params": [p for n, p in W.items() if n.startswith("H.") and n != "H.w"], "lr": lr[2]}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, list(lr), total_steps=a.steps, pct_start=0.1); sc = torch.amp.GradScaler()
    rng = np.random.default_rng(1211 + 1000 * f + 100000 * M.SEED); layers.train(); head.train(); t0 = time.time()
    print(f"hoc tiep fold {f} seed {M.SEED}: tam_b2 hoc {len(tr0)}, y hoc {len(tr1)} (duong {int(Y[tr1].sum())}), {a.steps} buoc, lo 28 + 4", flush=True)
    for st in range(a.steps):
        b = np.sort(np.r_[rng.choice(tr0, 28, replace=False), rng.choice(tr1, 4, replace=False)])
        x = lay(b); y = torch.from_numpy(Y[b]).to(dev)
        with torch.autocast(dev, torch.float16):
            lo = torch.nn.functional.binary_cross_entropy_with_logits(head(M.cua_so(M.chay_tren(layers, x), P[b]).float()), y)
        opt.zero_grad(set_to_none=True); sc.scale(lo).backward(); sc.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(W.values()), 1.0); sc.step(opt); sc.update(); sch.step()
        if st % 50 == 0:
            print(f"  buoc {st} loss {lo.item():.4f} {time.time() - t0:.0f}s VRAM dinh {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)
    p = os.path.join(CD, f"m_w6b2y{M.SFX}_f{f}.pt"); torch.save({n: q.detach().cpu() for n, q in W.items()}, p + ".tmp"); os.replace(p + ".tmp", p)
    print(f"XONG {time.time() - t0:.0f}s -> {p}; VRAM dinh {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)


# ---------------- cham day ----------------
def day(a):
    import ssl_ft8 as M
    for s in ("", "_s1", "_s2"):                                       # mo hinh nen: lien ket (chi doc) vao CD
        for f in range(5):
            q = os.path.join(CD, f"m_w6b2{s}_f{f}.pt")
            if not os.path.lexists(q):
                os.symlink(os.path.join(FT8, f"m_w6b2{s}_f{f}.pt"), q)
    M.CD = CD
    if a.bo == "thu":
        M.tap_day = lambda _a: {r["id"]: {"wav": r["wav"], "fold": r["fold"]} for r in json.load(open(THU))}
    M.day(argparse.Namespace(tag=a.tag, bo=a.bo, lim=0))


# ---------------- cong buoc 0 ----------------
def cong(a):
    items = C.items_nat(); thu = json.load(open(THU)); A = ("_w6b2", "_w6b2y"); R = {}
    nap = lambda t, bo="": pickle.load(open(os.path.join(CD, f"day_ft{t}{'_' + bo if bo else ''}.pkl"), "rb"))  # noqa: E731
    bat = lambda c, t, tau: float(np.asarray(c, np.float32)[max(int(t / C.DT) - HW, 0):int(t / C.DT) + HW + 1].max()) >= tau  # noqa: E731
    for t in A:
        P, Q = nap(t), nap(t, "thu")
        for lg in ("vi", "en"):
            real = [i for i in P if items[i]["real"] and items[i]["meta"]["lang"] == lg and not (lg == "vi" and items[i]["meta"].get("source") == "vss")]
            mx = {i: float(np.asarray(P[i], np.float32).max()) for i in real}
            tau = sorted((mx[i] for i in real if items[i]["fold"] != 0), reverse=True)[2]
            fa = [i for i in real if items[i]["fold"] == 0 and mx[i] >= tau]
            th = [bat(Q[r["id"]], r["joint"], tau) for r in thu if r["lang"] == lg and not r["real"]]
            tv = [float(np.asarray(Q[r["id"]], np.float32).max()) >= tau for r in thu if r["lang"] == lg and r["real"]]
            nat = [bat(P[i], j, tau) for i in P if not items[i]["real"] and items[i]["fold"] == 0 and items[i]["meta"]["lang"] == lg
                   for j in C.joints2(items[i]["meta"])[1]]
            R[(t, lg)] = {"tau": tau, "fa": len(fa), "n_real0": sum(items[i]["fold"] == 0 for i in real), "fa_ids": fa,
                          "thu": (sum(th), len(th)), "that_vang": (sum(tv), len(tv)), "nat": (sum(nat), len(nat))}
    pct = lambda k, n: 100 * k / max(n, 1)  # noqa: E731
    L = ["# N1211 Y — cổng bước 0 (fold 0, seed 0): W6B2 nền vs học tiếp vang-trước-rồi-xoá", "",
         "Cổng đặt trước: `lanes/P4/moi_0612/BAO_Y.md` §2. Ngưỡng = max-tệp hạng 3 tệp thật fold 1–4 (vi bỏ VSS), mỗi mô hình ngưỡng riêng.", "",
         "| lg | mô hình | ngưỡng (logit) | bắt xoá bộ THỬ | % | vu oan tệp thật fold 0 | bắt xoá tự nhiên fold 0 (báo) | bản thật đã vang bị báo (báo) |",
         "|---|---|---|---|---|---|---|---|"]
    for lg in ("vi", "en"):
        for t in A:
            r = R[(t, lg)]
            L.append(f"| {lg} | {t} | {r['tau']:.3f} | {r['thu'][0]} / {r['thu'][1]} | {pct(*r['thu']):.1f} | {r['fa']} / {r['n_real0']} | "
                     f"{r['nat'][0]} / {r['nat'][1]} ({pct(*r['nat']):.1f} %) | {r['that_vang'][0]} / {r['that_vang'][1]} |")
    g = {t: [sum(R[(t, lg)]["thu"][q] for lg in ("vi", "en")) for q in (0, 1)] for t in A}
    d = pct(*g["_w6b2y"]) - pct(*g["_w6b2"])
    c0a = d >= 5.0; c0b = all(R[("_w6b2y", lg)]["fa"] <= R[("_w6b2", lg)]["fa"] for lg in ("vi", "en"))
    L += ["", f"- C0a bắt xoá bộ THỬ gộp vi + en: nền {g['_w6b2'][0]} / {g['_w6b2'][1]} ({pct(*g['_w6b2']):.1f} %) → học tiếp {g['_w6b2y'][0]} / {g['_w6b2y'][1]} "
          f"({pct(*g['_w6b2y']):.1f} %), Δ {d:+.1f} điểm % (cần ≥ +5,0): **{'ĐẠT' if c0a else 'TRƯỢT'}**",
          f"- C0b vu oan tệp thật fold 0: vi {R[('_w6b2', 'vi')]['fa']} → {R[('_w6b2y', 'vi')]['fa']}, en {R[('_w6b2', 'en')]['fa']} → {R[('_w6b2y', 'en')]['fa']} "
          f"(không tăng): **{'ĐẠT' if c0b else 'TRƯỢT'}**", "", f"⇒ **Cổng bước 0: {'QUA' if c0a and c0b else 'TRƯỢT'}**", "",
          "Tệp thật fold 0 bị báo: " + "; ".join(f"{t} {lg}: {', '.join(R[(t, lg)]['fa_ids']) or '—'}" for t in A for lg in ("vi", "en"))]
    s = "\n".join(L); print(s); open(a.md, "w", encoding="utf-8").write(s + "\n")
    json.dump({f"{t}|{lg}": {k: v for k, v in r.items()} for (t, lg), r in R.items()} | {"QUA": bool(c0a and c0b)}, open(os.path.join(CD, "cong0.json"), "w"), indent=1)
    if c0a and c0b:
        open(os.path.join(CD, "cong0.qua"), "w").write(s)


def selftest():
    rng = np.random.default_rng(0); x = np.zeros(SR * 6, np.float32)
    for k in range(6):                                                  # 6 cum "loi" 0,6 s, cach nhau lang 0,4 s
        a0 = int((0.4 + k * 0.9) * SR); x[a0:a0 + int(0.6 * SR)] = rng.normal(0, 0.3, int(0.6 * SR))
    P = lang_nl(x); assert len(P) == 5 and all(0.25 <= b - a <= 0.45 for a, b, _ in P), P
    h = np.zeros(4000, np.float32); h[10] = 1; h[200:] = rng.normal(0, 0.01, 3800)
    o = None; r = random.Random(1)
    for _ in range(20):
        o = mot(x, P, h, r)
        if o:
            break
    y, tj, ta, tb, xr = o
    assert len(xr) == len(x) and 0.6 <= tj <= len(y) / SR - 0.6 and tb > ta and abs((len(x) - len(y)) / SR - (tb - ta)) < 0.02, (len(x), len(y), ta, tb)
    print(f"selftest dat: {len(P)} cho lang, joint {tj:.2f} s, cat {ta:.2f}-{tb:.2f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["sinh", "hoc", "day", "cong", "selftest"]); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=600); ap.add_argument("--tag", default="_w6b2y"); ap.add_argument("--bo", default="")
    ap.add_argument("--md", default=os.path.join(KHO, "experts", "P4", "dem", "N1211_Y.md"))
    a = ap.parse_args(); os.makedirs(CD, exist_ok=True)
    {"sinh": sinh, "hoc": hoc, "day": day, "cong": cong, "selftest": lambda a: selftest()}[a.cmd](a)
