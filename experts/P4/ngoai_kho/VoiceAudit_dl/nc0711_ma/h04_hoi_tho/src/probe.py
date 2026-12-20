"""h04 tham do: dac trung khoang ngung / hoi tho (proxy quy tac, khong mo hinh ngoai) tai moi noi vs khoang ngung tu nhien.
Bo: tep that nguyen_ban natvi/naten (goc); xoa/chen tu sinh kieu nguoi (cat o diem nang luong thap nhat trong khoang ngung);
xoa_loi(_ky) natvi/naten; p4_xoakhop_mophong. KHONG dung p4_suatay_claude."""
import json, os, pickle, sys
import numpy as np, soundfile as sf
from scipy.signal import stft

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")
SR, HOP = 16000, 160
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def env(x):
    """E: dB nang luong 100-7000 Hz moi 10 ms; H: dB 2-6 kHz."""
    f, _, Z = stft(x, SR, nperseg=400, noverlap=400 - HOP, boundary=None, padded=False)
    P = np.abs(Z) ** 2
    E = 10 * np.log10(P[(f >= 100) & (f <= 7000)].sum(0) + 1e-10)
    H = 10 * np.log10(P[(f >= 2000) & (f <= 6000)].sum(0) + 1e-10)
    return E, H


def pauses(E, min_fr=8):
    """khoang ngung = chuoi khung duoi nguong thich nghi >= 80 ms, khong cham dau / cuoi tep."""
    fl, top = np.percentile(E, 10), np.percentile(E, 95)
    sp = E > fl + 0.4 * (top - fl)
    out, k, n = [], 0, len(E)
    while k < n:
        if not sp[k]:
            j = k
            while j < n and not sp[j]:
                j += 1
            if j - k >= min_fr and k > 0 and j < n:
                out.append((k, j))
            k = j
        else:
            k += 1
    return out, fl


def stepmax(A, s, e):
    """buoc nhay lon nhat cua duong bao (trung binh 40 ms trai vs phai) ben trong khoang ngung."""
    a = A[s:e]
    if len(a) < 12:
        return 0.0
    c = np.cumsum(np.r_[0, a])
    t = np.arange(6, len(a) - 6)
    return float(np.abs((c[t] - c[t - 4]) / 4 - (c[t + 4] - c[t]) / 4).max()) if len(t) else 0.0


def file_pauses(x):
    E, H = env(x)
    P, fl = pauses(E)
    durs = np.array([(e - s) * 0.01 for s, e in P])
    rows = []
    for k, (s, e) in enumerate(P):
        d = durs[k]
        inn = E[s + 2:e - 2] if e - s > 6 else E[s:e]
        sm = np.convolve(inn, np.ones(5) / 5, "same") if len(inn) >= 5 else inn
        oth = np.delete(durs, k)
        rows.append(dict(s=s * 0.01, e=e * 0.01, dur=d, ldur=float(np.log(d)),
                         pct=float(np.mean(oth < d)) if len(oth) else 0.5,                          # phan vi do dai trong CHINH tep
                         zl=float((np.log(d) - np.log(oth).mean()) / (np.log(oth).std() + 0.1)) if len(oth) >= 2 else 0.0,
                         nP=len(P), exc=float(sm.max() - fl), frac=float((inn > fl + 6).mean()),    # proxy hoi tho / am mieng
                         stepE=stepmax(E, s, e), stepH=stepmax(H, s, e),
                         cut=(s + 2 + int(np.argmin(E[s + 2:e - 2]))) * 0.01 if e - s > 6 else (s + e) / 2 * 0.01))
    return rows


def at_joint(rows, j, tol=0.03):
    for r in rows:
        if r["s"] - tol <= j <= r["e"] + tol:
            return r
    return None


def load(setname):
    return json.load(open(os.path.join(BASE, "data_labels", "v6", setname, "manifest.json"), encoding="utf-8"))


def rd(e):
    x, sr = sf.read(os.path.normpath(os.path.join(V4, e["wav"])), dtype="float32")
    assert sr == SR
    return x if x.ndim == 1 else x.mean(1)


def main():
    from experts.P4.mo_phong_tay import noi_khop
    rng = np.random.default_rng(0)
    res = {"neg": [], "pos": [], "gen_nopause": 0}
    nmax = int(os.environ.get("NMAX", "300"))
    for lang, s in (("vi", "natvi"), ("en", "naten")):
        man = [e for e in load(s) if e["cfg"] == "goc"]
        real = [e for e in man if e["kind"] == "nguyen_ban" and not e["meta"].get("lockbox")]
        rng.shuffle(real)
        for e in real[:nmax]:
            x = rd(e)
            src = e["meta"]["source"]
            rows = file_pauses(x)
            for r in rows:
                res["neg"].append(dict(r, lang=lang, src=src, id=e["id"], kind="that"))
            if src == "vss" or len(rows) < 3 or len(x) / SR < 4:
                continue
            cuts = [r["cut"] for r in rows]
            pairs = [(a, b) for a in cuts for b in cuts if 0.3 <= b - a <= 3.0]       # xoa kieu nguoi
            if pairs:
                a, b = pairs[rng.integers(len(pairs))]
                ia, ib = int(a * SR), int(b * SR)
                for var in ("cung", "fade10", "khop"):
                    if var == "khop":
                        y, j, _ = noi_khop(x[:ia], x[max(0, ib - int(SR * 0.02)):], rng, SR)
                    else:
                        l, r_ = x[:ia].copy(), x[ib:].copy()
                        if var == "fade10":
                            l[-160:] *= np.linspace(1, 0, 160); r_[:160] *= np.linspace(0, 1, 160)
                        y, j = np.concatenate([l, r_]), a
                    p = at_joint(file_pauses(y), j)
                    res["gen_nopause"] += p is None
                    res["pos"].append(dict(p or {}, lang=lang, src=src, id=e["id"], kind=f"xoa_nguoi_{var}", deleted=b - a, inpause=p is not None))
            tri = [(c, d, i_) for c in cuts for d in cuts for i_ in cuts if 0.3 <= d - c <= 3.0 and (i_ < c - 0.2 or i_ > d + 0.2)]
            if tri:                                                                         # chen cung tep kieu nguoi
                c, d, i_ = tri[rng.integers(len(tri))]
                seg = x[int(c * SR):int(d * SR)]
                ii = int(i_ * SR)
                ry = file_pauses(np.concatenate([x[:ii], seg, x[ii:]]))
                for j in (i_, i_ + len(seg) / SR):
                    p = at_joint(ry, j)
                    res["gen_nopause"] += p is None
                    res["pos"].append(dict(p or {}, lang=lang, src=src, id=e["id"], kind="chen_nguoi", inpause=p is not None))
        for e in [e for e in man if e["kind"] in ("xoa_loi", "xoa_loi_ky")][:nmax]:     # xoa cua bo sinh nhom
            rows = file_pauses(rd(e))
            for ed in e["meta"]["edits"]:
                if "joint" in ed:
                    p = at_joint(rows, ed["joint"])
                    res["pos"].append(dict(p or {}, lang=lang, src=e["meta"]["source"], id=e["id"], kind="nhom_" + e["kind"], inpause=p is not None, joint=ed["joint"]))
    for e in load("p4_xoakhop_mophong"):                                               # noi khop dang song
        rows = file_pauses(rd(e))
        for ed in e["meta"]["edits"]:
            for j in ([ed["joint"]] if "joint" in ed else [ed["start"], ed["end"]]):
                p = at_joint(rows, j)
                res["pos"].append(dict(p or {}, lang=e["meta"]["lang"], src=e["meta"]["source"], id=e["id"], kind="khop_" + e["kind"], inpause=p is not None, joint=j))
    pickle.dump(res, open(os.path.join(OUT, f"probe_n{nmax}.pkl"), "wb"))
    print("neg", len(res["neg"]), "pos", len(res["pos"]), "gen_nopause", res["gen_nopause"])


if __name__ == "__main__":
    main()
