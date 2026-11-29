# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: sinh bo sua HOI THOAI (B7 vi) tu data/scrape/cao_vi_hoithoai/hosts.jsonl (ban chep y tuong cua experts/P4/sinh_tep_dai.py,
noi lai cho hoi thoai; khong gioi han 31-120 s). Nhan den tu chinh buoc sua (loai 1, PHU_DU_LIEU_5_LANE §2.2).
Moi khuc host -> (a) 1 tep GHEP LOI NGUOI KHAC VAO LUOT: cum 1-6 tu (0,25-2,5 s) cua nguoi B (cung ban ghi) chen vao giua luot cua nguoi A
  (luan phien chen / thay 1-4 tu cua A), cat tai khe giua hai tu (diem nang luong thap nhat trong khe), khop RMS +-1 dB voi +-1 s quanh cho dan,
  fade 10-30 ms o moi moi; (b) 1 tep XOA TRON MOT LUOT NGAN: luot 1-12 tu (0,3-5 s) cua B nam giua hai luot cua nguoi khac, khong chong,
  cat tu khe truoc tu dau toi khe sau tu cuoi; (c) 1 ban ghi tep that (tro thang wav host, khong chep) de do vu oan.
  Vi tri luan phien dau / giua / cuoi (1/3 tep); khuc >= 300 s them 1 cap ghep + xoa nam SAU 300 s (vi_tri = sau_5_phut).
Chi dung tu co nguoi noi ro (word_spk khac None: mot nguoi phu >= 80 % tu, khong ai khac > 10 %).
  python -X utf8 -B -m experts.P4.cao_1113.cao_vi_hoithoai.sinh_hoithoai [--ten p4_cao_vi_hoithoai] [--seed 0]
  python -X utf8 -B -m experts.P4.cao_1113.cao_vi_hoithoai.sinh_hoithoai selftest"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np
import soundfile as sf

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = __import__("os").environ.get("CVH_S", f"{R}/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)
SR = 16000
TOOL = "p4_cao_vi_hoithoai"
COS_MAX = [0.5]   # dat lai trong main tu --cos-max (hieu chinh DataHive: meta/kiem_giong.json)


def cos_luot(x, A, B):
    """cosine ECAPA giua hai luot (s, e) — cat moi luot <= 6 s quanh tam; None neu khong co kiem_giong (selftest)."""
    if COS_MAX[0] is None:
        return None
    from kiem_giong import cos_doan
    f = lambda t: (max(t[0], (t[0] + t[1]) / 2 - 3), min(t[1], (t[0] + t[1]) / 2 + 3))  # noqa: E731
    return round(cos_doan(x, f(A), f(B)), 4)
V4 = f"{R}/data_labels/realistic_v4"


def diem_khe(x: np.ndarray, t0: float, t1: float) -> float:
    """diem cat trong khe [t0, t1]: tam khung 10 ms nang luong thap nhat; hoa thi lay khung gan giua khe nhat (ham thuan)."""
    a, b = int(t0 * SR), int(t1 * SR)
    n = SR // 100
    if b - a < n:
        return (t0 + t1) / 2
    seg = x[a:a + (b - a) // n * n].reshape(-1, n)
    e = (seg ** 2).mean(1)
    k = int(np.argmin(e + 1e-10 * np.abs(np.arange(len(e)) - (len(e) - 1) / 2)))
    return (a + k * n + n // 2) / SR


KHE = 0.10        # 13/11 (kiem pho): khe >= 0,10 s giua hai tu moi duoc cat (0,03 s de cat vao duoi tu vi moc CTC ket thuc som)
YEN_DB = -15.0    # diem cat phai yen: RMS 20 ms quanh diem <= RMS +-1 s xung quanh - 15 dB


def yen(x, t):
    """diem cat t co nam o cho yen khong (ham thuan)."""
    a = x[max(0, int((t - 0.01) * SR)):int((t + 0.01) * SR)]
    b = x[max(0, int((t - 1) * SR)):int((t + 1) * SR)]
    ea = 10 * np.log10((a ** 2).mean() + 1e-12)
    return ea <= -60.0 or ea <= 10 * np.log10((b ** 2).mean() + 1e-12) + YEN_DB


def luot(words, spk, min_gap=0.08):
    """chuoi luot = cac tu LIEN TIEP cung mot nguoi ro: [(nguoi, i0, i1)] (i1 bao gom); tu None cat luot (ham thuan)."""
    out, cur = [], None
    for i, s in enumerate(spk):
        if s is not None and cur and cur[0] == s and cur[2] == i - 1:
            cur[2] = i
        else:
            if cur:
                out.append(tuple(cur))
            cur = [s, i, i] if s is not None else None
    if cur:
        out.append(tuple(cur))
    return out


def fade(y: np.ndarray, n: int, head: bool, tail: bool) -> np.ndarray:
    y = y.copy()
    n = min(n, len(y) // 2)
    if n:
        r = np.linspace(0, 1, n, dtype=np.float32)
        if head:
            y[:n] *= r
        if tail:
            y[-n:] *= r[::-1]
    return y


def vung(dur: float, pos: str) -> tuple[float, float]:
    return {"dau": (0.0, dur / 3), "giua": (dur / 3, 2 * dur / 3), "cuoi": (2 * dur / 3, dur), "sau_5_phut": (300.0, dur)}[pos]


def nguoi_chinh(h, min_share=0.10):
    """word_spk chi giu nguoi chiem >= min_share thoi gian noi cua khuc (cum nho thuong la mot nguoi bi tach doi khi gom cum) (ham thuan)."""
    tot = {}
    for k, a, b in h["turns"]:
        tot[k] = tot.get(k, 0) + b - a
    sp = sum(tot.values()) or 1e-9
    return [s if s is not None and tot.get(s, 0) / sp >= min_share else None for s in h["word_spk"]]


def ghep(x, h, rng, pos, thay):
    """dan cum tu cua nguoi B vao giua luot cua nguoi A (cung ban ghi). -> (y, edit) | None."""
    W, sp = h["words"], nguoi_chinh(h)
    T = luot(W, sp)
    lo, hi = vung(h["dur"], pos)
    # cho dan: khe giua tu k va k+1 cua luot A, cach mep luot >= 1 tu, nam trong vung vi tri
    cho = [(a, k, i0, i1) for a, i0, i1 in T for k in range(i0 + 1, i1 - 1) if W[k + 1][1] - W[k][2] >= KHE and lo <= W[k][2] <= hi]
    if not cho:
        return None
    for _ in range(80):
        A, k, t0, t1 = cho[int(rng.integers(len(cho)))]
        donors = [(b, i0, i1) for b, i0, i1 in T if b != A]
        if not donors:
            return None
        B, d0, d1 = donors[int(rng.integers(len(donors)))]
        n = int(rng.integers(1, 7))
        j0 = int(rng.integers(d0, d1 + 1))
        j1 = min(d1, j0 + n - 1)
        if j0 == 0 or j1 >= len(W) - 1:
            continue
        g0, g1 = W[j0][1] - W[j0 - 1][2], W[j1 + 1][1] - W[j1][2]          # khe truoc / sau cum cho
        c = diem_khe(x, W[j0 - 1][2], W[j0][1]) if g0 >= KHE else None
        d = diem_khe(x, W[j1][2], W[j1 + 1][1]) if g1 >= KHE else None
        if c is None or d is None or not 0.25 <= d - c <= 2.5:
            continue
        a = diem_khe(x, W[k][2], W[k + 1][1])
        b = a
        if thay:   # thay 1-4 tu cua A ngay sau cho dan, van trong luot A
            m = int(rng.integers(1, 5))
            e = k + m
            i1 = next(i1 for aa, i0, i1 in T if i0 <= k <= i1)
            if e >= i1 or W[e + 1][1] - W[e][2] < KHE:
                continue
            b = diem_khe(x, W[e][2], W[e + 1][1])
            if not 0.15 <= b - a <= 2.0:
                continue
        if not (d + 2.0 <= a or c >= b + 2.0):   # cum cho cach cho dan >= 2 s
            continue
        if not all(yen(x, t) for t in {a, b, c, d}):
            continue
        cs = cos_luot(x, (W[t0][1], W[t1][2]), (W[d0][1], W[d1][2]))
        if cs is not None and cs >= COS_MAX[0]:      # ECAPA bao luot A va luot cho B co the cung mot nguoi -> bo
            continue
        seg = x[int(c * SR):int(d * SR)].copy()
        ref = x[max(0, int((a - 1) * SR)):int((a + 1) * SR)]
        gdb = float(rng.uniform(-1, 1))
        seg *= np.sqrt(np.mean(ref ** 2) + 1e-12) / np.sqrt(np.mean(seg ** 2) + 1e-12) * 10 ** (gdb / 20)
        fm = float(rng.uniform(10, 30))
        nf = int(SR * fm / 1000)
        ia, ib = int(a * SR), int(b * SR)
        y = np.concatenate([fade(x[:ia], nf, False, True), fade(seg, nf, True, True), fade(x[ib:], nf, True, False)])
        y = np.clip(y, -1, 1).astype(np.float32)
        st, en = ia / SR, (ia + len(seg)) / SR
        return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "ghep_thay" if thay else "ghep_chen",
                   "sub": "thay_that" if thay else "chen_that", "start": round(st, 4), "end": round(en, 4),
                   "donor_file": h["file"], "donor_where": "cung_ban_ghi_khac_nguoi", "donor_start": round(c, 4), "donor_end": round(d, 4),
                   "donor_spk": B, "target_spk": A, "cos_ecapa_A_B": cs, "n_tu_chen": j1 - j0 + 1, "replaced_s": round(b - a, 4) if thay else 0.0,
                   "fade_ms": round(fm, 1), "gain_rel_db": round(gdb, 2), "cat": "khe_giua_tu_nang_luong_min", "vi_tri": pos,
                   "thao_tac_hoi_thoai": "ghep_loi_nguoi_khac_vao_luot", "tool": TOOL, "nguoi_sua": "may"}
    return None


def xoa_luot(x, h, rng, pos):
    """xoa tron mot luot ngan (1-12 tu, 0,3-5 s) cua B nam giua hai luot cua nguoi khac. -> (y, edit) | None."""
    W, sp = h["words"], nguoi_chinh(h)
    T = luot(W, sp)
    lo, hi = vung(h["dur"], pos)
    ok = []
    for j in range(1, len(T) - 1):
        B, i0, i1 = T[j]
        (P, _, p1), (N, n0, _) = T[j - 1], T[j + 1]
        if P == B or N == B or p1 != i0 - 1 or n0 != i1 + 1:   # luot truoc / sau phai cua nguoi khac va lien ngay (khong tu khong ro xen giua)
            continue
        if not (1 <= i1 - i0 + 1 <= 12 and 0.3 <= W[i1][2] - W[i0][1] <= 5.0):
            continue
        if W[i0][1] - W[i0 - 1][2] < KHE or W[i1 + 1][1] - W[i1][2] < KHE or not lo <= W[i0][1] <= hi:
            continue
        if sum(max(0.0, min(q, W[i1][2]) - max(p, W[i0][1])) for kk, p, q in h["turns"] if kk != B) > 0.05:   # khong ai khac noi trong luot bi xoa
            continue
        ok.append((B, i0, i1))
    rng.shuffle(ok)
    ok = [o for o in ok if yen(x, diem_khe(x, W[o[1] - 1][2], W[o[1]][1])) and yen(x, diem_khe(x, W[o[2]][2], W[o[2] + 1][1]))]
    for B, i0, i1 in ok[:15]:
        P = next(t for t in T if t[2] == i0 - 1)
        cs = cos_luot(x, (W[i0][1], W[i1][2]), (W[P[1]][1], W[P[2]][2]))
        if cs is None or cs < COS_MAX[0]:
            break
    else:
        return None
    a = diem_khe(x, W[i0 - 1][2], W[i0][1])
    b = diem_khe(x, W[i1][2], W[i1 + 1][1])
    fm = float(rng.uniform(10, 30))
    nf = int(SR * fm / 1000)
    ia, ib = int(a * SR), int(b * SR)
    y = np.concatenate([fade(x[:ia], nf, False, True), fade(x[ib:], nf, True, False)]).astype(np.float32)
    j = ia / SR
    return y, {"level2": "03_ghep_giong_that", "kind": "segment", "op": "xoa_loi", "sub": "cat_bo", "start": round(max(0.0, j - 0.25), 4),
               "end": round(j + 0.25, 4), "joint": round(j, 4), "deleted_s": round(b - a, 4), "deleted_spk": B, "cos_ecapa_luot_truoc": cs, "n_tu_xoa": i1 - i0 + 1,
               "fade_ms": round(fm, 1), "cat": "khe_giua_tu_nang_luong_min", "vi_tri": pos, "thao_tac_hoi_thoai": "xoa_tron_luot_ngan",
               "tool": TOOL, "nguoi_sua": "may"}


def main():
    sys.path.insert(0, R)
    from v6.data.lockbox import Guard
    ap = argparse.ArgumentParser()
    ap.add_argument("--ten", default="p4_cao_vi_hoithoai")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tien-to", dest="tien_to", default="p4cvh")
    ap.add_argument("--cos-max", dest="cos_max", type=float, default=0.5, help="nguong cosine ECAPA 'khac nguoi' (kiem_giong calib)")
    ap.add_argument("--nguon", choices=("cc", "khong_cc"), default="cc",
                    help="cc: chi ban ghi CC BY / DataHive; khong_cc: chi ban ghi theo ngoai le P0 13/11 (meta.giay_phep_ngoai_le = P0_1311), bo rieng de tach duoc")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    COS_MAX[0] = a.cos_max
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    hosts = [h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8")) if bool(h.get("giay_phep_ngoai_le")) == (a.nguon == "khong_cc")]
    g = Guard(set_name=a.ten, allow_unknown_ids=True)
    root = f"{R}/data_labels/v6/{a.ten}"
    recs, bo_khoa, hong = [], 0, []
    POS = ("dau", "giua", "cuoi")
    for n, h in enumerate(hosts):
        w = f"{S}/{h['source']}/{h['file']}.wav"
        meta0 = {"lang": "vi", "source": h["source"], "person": h["person"], "speaker": h["cluster"], "host_file": h["file"],
                 "recording": h["video_id"], "channel_id": h.get("channel_id"), "url": h["url"], "license": h["license"], "title": h.get("title"),
                 "channel": h.get("channel"), "ngay_cao": h.get("retrieved_at"), "tier": "hoithoai", "so_nguoi_noi": h["so_nguoi_noi"],
                 "ti_le_noi_chong": h["ti_le_noi_chong"], "noi_chong_le_10": h["ti_le_noi_chong"] <= 0.10, "turn_src": h["turn_src"],
                 "hai_kenh": False, "cho_noi": [], "thiet_bi": None, "ung_dung": h.get("ung_dung"), "kenh": h["kenh"],
                 "codec_goc": h["codec"], "khuc_goc": [h["start"], h["end"]], "ban_goc": "01_co_kha_nang (cao ve)",
                 **({"giay_phep_ngoai_le": h["giay_phep_ngoai_le"]} if h.get("giay_phep_ngoai_le") else {})}
        if g.why({"id": f"{a.tien_to}_{h['file']}", "meta": meta0}) is not None:
            bo_khoa += 1
            continue
        x, sr = sf.read(w, dtype="float32")
        hk = zlib.crc32(h["file"].encode())        # 13/11 dot 3: hat giong + vi tri theo TEN khuc (on dinh khi them / bot khuc)
        jobs = [("ghep", POS[hk % 3]), ("xoa", POS[(hk + 1) % 3]), ("xoa", POS[(hk + 2) % 3])] + \
            ([("ghep", "sau_5_phut"), ("xoa", "sau_5_phut"), ("ghep", "sau_5_phut"), ("xoa", "sau_5_phut")] if h["dur"] >= 300 else [])
        dung = set()
        made = 0
        for q, (op, pos) in enumerate(jobs):
            thu = [pos] if pos == "sau_5_phut" else [pos] + [p for p in POS if p != pos]   # vi tri chi dinh truoc, khong co thi vi tri khac
            out = None
            for p in thu:
                rj = np.random.default_rng([a.seed, hk, q])        # rng rieng moi viec: doi mot viec khong keo theo viec khac
                out = ghep(x, h, rj, p, thay=bool((hk + q) % 2)) if op == "ghep" else xoa_luot(x, h, rj, p)
                if out is not None:
                    pos = p
                    break
            if out is None:
                hong.append((h["file"], op, pos))
                continue
            y, e = out
            kind = {"ghep_thay": "ghep_thay", "ghep_chen": "ghep_chen", "xoa_loi": "xoa_loi"}[e["op"]]
            khoa = (op, round(e.get("joint", e["start"]), 2))
            if khoa in dung:                                         # trung cho sua da sinh tren khuc nay -> bo
                hong.append((h["file"], op, pos + ":trung"))
                continue
            dung.add(khoa)
            rid = f"{a.tien_to}_{op}_{pos}_{h['file']}"
            if any(r["id"] == rid for r in recs[-6:]):
                rid += f"_{q}"
            os.makedirs(f"{root}/{kind}", exist_ok=True)
            sf.write(f"{root}/{kind}/{rid}.wav", y, SR, subtype="PCM_16")
            recs.append({"id": rid, "kind": kind, "cfg": "goc", "src": rid, "wav": f"../v6/{a.ten}/{kind}/{rid}.wav",
                         "meta": {**meta0, "level1": ["03_ghep_chen"], "level2": ["03_ghep_giong_that"], "source_edit": "may",
                                  "thu_thuat": ["cat_tai_khe_giua_tu", "khop_rms", "fade"], "edits": [e]}})
            made += 1
        if made:
            recs.append({"id": f"{a.tien_to}_that_{h['file']}", "kind": "nguyen_ban", "cfg": "goc", "src": f"{a.tien_to}_that_{h['file']}",
                         "wav": os.path.relpath(w, V4), "meta": {**meta0, "level1": ["01_nguyen_ban"], "level2": [], "edits": []}})
    os.makedirs(root, exist_ok=True)
    json.dump(recs, open(f"{root}/manifest.json", "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(hong, open(f"{root}/khong_sinh_duoc.json", "w", encoding="utf-8"))
    ns = sum(r["kind"] != "nguyen_ban" for r in recs)
    print(f"{len(recs)} ban ghi ({ns} sua + {len(recs) - ns} that), bo khoa {bo_khoa}, khong sinh duoc {len(hong)} -> {root}/manifest.json")


def selftest():
    COS_MAX[0] = None
    rng = np.random.default_rng(0)
    # hoi thoai gia: A noi 0-6 s (6 tu), B 6.5-7.5 (2 tu), A 8-14 (6 tu), B 14.5-16 ; tu cach nhau 0.1 s, khe = im lang
    W, spk = [], []
    for who, t0, n in [("A", 0.2, 6), ("B", 6.5, 2), ("A", 8.0, 8), ("B", 14.5, 3)]:
        for i in range(n):
            W.append([f"{who}{i}", round(t0 + i * 0.5, 2), round(t0 + i * 0.5 + 0.35, 2)])
            spk.append(who)
    x = np.zeros(17 * SR, np.float32)
    for w in W:
        x[int(w[1] * SR):int(w[2] * SR)] = 0.1 * np.sin(np.arange(int(w[2] * SR) - int(w[1] * SR)) * 0.05)
    turns = [["A", 0.2, 2.8], ["B", 6.5, 7.4], ["A", 8.0, 11.9], ["B", 14.5, 15.9]]
    h = {"file": "t", "words": W, "word_spk": spk, "turns": turns, "dur": 17.0}
    assert luot(W, spk) == [("A", 0, 5), ("B", 6, 7), ("A", 8, 15), ("B", 16, 18)]
    y, e = xoa_luot(x, h, rng, "giua")
    assert e["deleted_spk"] == "B" and abs(len(x) - len(y) - e["deleted_s"] * SR) < 2 and 4.5 < e["joint"] < 4.9, e
    y, e = ghep(x, h, rng, "giua", thay=False)
    assert e["donor_spk"] != e["target_spk"] and abs(len(y) - len(x) - (e["end"] - e["start"]) * SR) < 2, e
    s0 = int(e["start"] * SR)
    assert np.allclose(y[:s0 - SR // 10], x[:s0 - SR // 10])                       # ngoai vung sua giu nguyen tung mau
    print("sinh_hoithoai selftest dat")


if __name__ == "__main__":
    selftest() if sys.argv[1:2] == ["selftest"] else main()
