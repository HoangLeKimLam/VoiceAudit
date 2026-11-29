# -*- coding: utf-8 -*-
"""r2_xoa B1: nhan moi noi xoa co dung vi tri khong? So tep xoa_loi* (cfg goc) voi nguyen_ban cung host_file (cfg goc):
xoa = goc[:a] + (fade) + goc[b:]  ->  moi noi that ~ a (giay, truc tep xoa). Bao |joint_meta - a|, do dai doan bi cat (b - a) so voi 'deleted'.
python kiem_nhan.py"""
import json, os, sys
import numpy as np
import soundfile as sf

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
TOLA = 2e-3   # bien do sai so mau (float16 / pcm16 lam tron)


def doc(p):
    x, sr = sf.read(os.path.normpath(os.path.join(V4, p)), dtype="float32")
    return (x if x.ndim == 1 else x.mean(1)), sr


def ab(o, d):
    """a = do dai tien to trung; k = do dai hau to trung. Tra (a, b) tren truc goc: d = o[:a] + ... + o[b:]."""
    n = min(len(o), len(d))
    diff = np.abs(o[:n] - d[:n]) > TOLA
    a = int(np.argmax(diff)) if diff.any() else n
    dr = np.abs(o[::-1][:n] - d[::-1][:n]) > TOLA
    k = int(np.argmax(dr)) if dr.any() else n
    return a, len(o) - k, len(d) - k


def main():
    rows = []
    for s in ("natvi", "naten"):
        m = json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json"))
        nb = {e["meta"].get("host_file"): e for e in m if e["kind"] == "nguyen_ban" and e["cfg"] == "goc"}
        for e in m:
            if not e["kind"].startswith("xoa_loi") or e["cfg"] != "goc" or e["meta"].get("host_file") not in nb:
                continue
            ed = [x for x in e["meta"]["edits"] if x.get("sub") == "cat_bo"]
            if len(ed) != 1:
                continue
            o, sr = doc(nb[e["meta"]["host_file"]]["wav"]); d, sr2 = doc(e["wav"])
            if sr != sr2:
                continue
            a, b, bd = ab(o, d)
            print(len(rows), file=sys.stderr, flush=True) if len(rows) % 50 == 0 else None
            rows.append((s, e["kind"], ed[0]["fade_ms"], ed[0]["joint"], a / sr, (b - a) / sr, (bd - a) / sr, len(o) - len(d), ed[0]["n_words"]))
    R = np.array([r[3:] for r in rows], float)
    print(f"n = {len(rows)}  (cot: joint_meta, a_that, b-a (goc), vung khac trong tep xoa, len_o - len_d)")
    for s in ("natvi", "naten"):
        for fd in sorted({r[2] for r in rows}):
            k = np.array([r[0] == s and r[2] == fd for r in rows])
            if not k.any():
                continue
            err = R[k, 0] - R[k, 1]
            print(f"{s} fade {fd:>4}: n {k.sum():3d} | joint - a: tv {np.median(err) * 1e3:+7.1f} ms, p10 {np.percentile(err, 10) * 1e3:+7.1f}, p90 {np.percentile(err, 90) * 1e3:+7.1f}, "
                  f"|.|>0,1 s {np.mean(np.abs(err) > 0.1):.2f}, >0,25 s {np.mean(np.abs(err) > 0.25):.2f} | vung khac tep xoa tv {np.median(R[k, 3]) * 1e3:.0f} ms | cat tv {np.median(R[k, 4]) / 1:.0f} mau")
    err = R[:, 0] - R[:, 1]
    print("toan bo |joint - a| > 0,5 s:", int((np.abs(err) > 0.5).sum()), "/", len(err))
    for r, e_ in zip(rows, err):
        if abs(e_) > 0.25:
            print("  lech", r[:3], f"joint {r[3]:.3f} a {r[4]:.3f} vung {r[6]:.3f}")




def ab_corr(o, d, w=320):
    """Ban cho tep 'ky' (xu ly toan tep -> khong khop mau): tuong quan theo cua so 20 ms, can dau / can cuoi; a = cua so dau tien corr < 0,9."""
    n = min(len(o), len(d)) // w * w
    def c(x, y):
        x = x[:n].reshape(-1, w); y = y[:n].reshape(-1, w); x = x - x.mean(1, keepdims=True); y = y - y.mean(1, keepdims=True)
        return (x * y).sum(1) / (np.sqrt((x * x).sum(1) * (y * y).sum(1)) + 1e-9), np.sqrt((x * x).mean(1))
    cf, ef = c(o, d); cb, eb = c(o[::-1], d[::-1])
    def dau(cc):                                            # cua so dau tien ma TB 10 cua so (0,2 s) tiep theo < 0,5 (room tone / mp3 lam corr < 1)
        r = np.convolve(cc, np.ones(10) / 10, "valid"); return int(np.argmax(r < 0.5)) if (r < 0.5).any() else len(cc)
    a = dau(cf) * w; k = dau(cb) * w
    return a, len(o) - k, len(d) - k


def ky():
    rows = []
    for s in ("natvi", "naten"):
        m = json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json"))
        nb = {e["meta"].get("host_file"): e for e in m if e["kind"] == "nguyen_ban" and e["cfg"] == "goc"}
        for e in m:
            if e["cfg"] != "goc" or not e["kind"].startswith("xoa_loi") or e["meta"].get("host_file") not in nb:
                continue
            ed = [x for x in e["meta"]["edits"] if x.get("sub") == "cat_bo"]
            o, sr = doc(nb[e["meta"]["host_file"]]["wav"]); d, _ = doc(e["wav"])
            a, b, bd = ab_corr(o, d)
            rows.append((s, e["kind"], ed[0]["fade_ms"], ed[0]["joint"] - a / sr, (bd - a) / sr))
    for s in ("natvi", "naten"):
        for kd in ("xoa_loi", "xoa_loi_ky", "xoa_loi_vung"):
            E = np.array([r[3] for r in rows if r[0] == s and r[1] == kd]); V = np.array([r[4] for r in rows if r[0] == s and r[1] == kd])
            if len(E):
                print(f"   lech > 0,25 s: a TRUOC moi noi {int((E > 0.25).sum())}, a SAU {int((E < -0.25).sum())}")
                print(f"{s} {kd:13s} n {len(E):3d} | joint - a(corr): tv {np.median(E) * 1e3:+6.0f} ms, p90|.| {np.percentile(np.abs(E), 90) * 1e3:5.0f} ms, |.|>0,25 s {np.mean(np.abs(E) > 0.25):.2f}, >0,5 s {np.mean(np.abs(E) > 0.5):.2f} | vung khac tv {np.median(V) * 1e3:.0f} ms")


if __name__ == "__main__":
    ky() if sys.argv[1:] == ["ky"] else main()
