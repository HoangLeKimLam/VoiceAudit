# -*- coding: utf-8 -*-
"""Sinh bo `p3dai` — TEP DAI 1-10 PHUT (co tep >= 5 phut) va HOI THOAI 2-4 NGUOI NOI (vi: VietMed, en: AMI sdm).
Phu hai o lon con thieu trong PHU_DU_LIEU_5_LANE muc 1.3, 1.5, 6:
  1. Hoi thoai nhieu nguoi noi (10-25 s, 2-4 nguoi, ghi that): am cung 01 chong vu oan `voi` do doi luot nguoi noi + thao tac 02.
  2. Tep dai 1-10 phut (co >= 10 tep >= 5 phut moi ngon ngu): 01 goc + 02 ca tep + 02 mot doan (co doan o dau, giua, va cuoi > 5 phut).

Nguon (hop chinh sach DU_LIEU.md muc 6.6 & quyet dinh 20):
  - vi: leduckhai/VietMed (kho nghien cuu hoi thoai bac si - benh nhan, dung noi bo), cac phien audio_name rieng biet, noi cac luot lien tiep cung ban ghi.
  - en: edinburghcstr/ami sdm (CC BY 4.0, phong hop 4 nguoi), loai 4 phien da co trong naten (EN2002, ES2004, IS1009, TS3003).
KHONG dung kenh Phu luc A, KHONG dung cong cu tap khoa.
Ra: data_labels/v6/p3dai/manifest.json + <kind>/<id>.wav.
CLI: python experts/P3/sinh/sinh_dai_nhieu_nguoi.py [--seed 5] [--out data_labels/v6/p3dai]   |   selftest"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zlib
from collections import defaultdict

os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), ".hf_cache"))

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import sinh_doi_chung_nen as G  # noqa: E402

SR = 16000
PREFIX = "v6p3dai"
AMI_SKIP_PREFIX = ("EN2002", "ES2004", "IS1009", "TS3003")


def decode_audio_bytes(aud_dict: dict) -> np.ndarray:
    """Giai ma audio bytes (decode=False) ve float32 mono 16 kHz."""
    from scipy.signal import resample_poly
    b = aud_dict.get("bytes")
    if b is not None:
        x, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
    else:
        x, sr = sf.read(aud_dict["path"], dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        g = int(np.gcd(sr, SR))
        x = resample_poly(x.astype(np.float64), SR // g, sr // g).astype(np.float32)
    return x.astype(np.float32)


def concat_turns(utts: list[tuple[np.ndarray, str]], target_s: float, rng: np.random.Generator, require_multi: bool = True) -> tuple[np.ndarray, int] | None:
    """Ghep cac luot noi lien tiep cua CUNG MOT ban ghi (chen khoang lang mem 80-200 ms) dat do dai ~target_s (ham thuan)."""
    parts = []
    spks = set()
    tot = 0
    tgt_n = int(target_s * SR)
    for x, spk in utts:
        if len(x) < int(0.3 * SR):
            continue
        parts.append(x)
        spks.add(spk)
        tot += len(x)
        if tot >= tgt_n:
            break
        gap = int(rng.uniform(0.08, 0.22) * SR)
        # Noi khoang lang nen rat nhe (khong so 0 tuyet doi de khong bi K1 mat tin hieu)
        nz = rng.normal(0, 1e-4, gap).astype(np.float32)
        parts.append(nz)
        tot += gap
    if not parts or tot < int(min(target_s * 0.7, 8.0) * SR):
        return None
    if require_multi and len(spks) < 2:
        return None
    y = np.concatenate(parts)[: int(min(len(np.concatenate(parts)), max(tgt_n + 2 * SR, int(target_s * 1.05 * SR))))]
    pk = float(np.abs(y).max())
    if pk > 0.95:
        y = y * (0.95 / pk)
    return y.astype(np.float32), len(spks)


def collect_vietmed(n_sessions: int = 12) -> dict[str, list[tuple[np.ndarray, str]]]:
    """Tai luot noi cua >= n_sessions phien VietMed (train + dev + test), nhom theo audio_name."""
    from datasets import Audio, load_dataset
    sess: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
    durs: dict[str, float] = defaultdict(float)
    target_per_sess = 420.0  # du cho 1 tep dai >= 5 phut + nhieu clip 15 s
    for spl in ("dev", "test", "train"):
        ds = load_dataset("leduckhai/VietMed", split=spl, streaming=True).cast_column("audio", Audio(decode=False))
        for row in ds:
            an = str(row.get("audio_name") or "")
            if not an:
                continue
            if len(sess) >= n_sessions and an not in sess:
                if all(durs[k] >= target_per_sess for k in sess):
                    break
                continue
            if durs[an] >= target_per_sess:
                continue
            try:
                x = decode_audio_bytes(row["audio"])
            except Exception:  # noqa: BLE001
                continue
            spk = str(row.get("speaker_name") or row.get("role") or "u")
            sess[an].append((x, spk))
            durs[an] += len(x) / SR
        if len(sess) >= n_sessions and sum(v >= 320.0 for v in durs.values()) >= min(n_sessions, 10):
            break
    print(f"VietMed: {len(sess)} phien, tong {sum(durs.values())/60:.1f} phut (phien >=320s: {sum(v>=320 for v in durs.values())})", flush=True)
    return dict(sess)


def collect_ami(n_sessions: int = 12) -> dict[str, list[tuple[np.ndarray, str]]]:
    """Tai luot noi cua >= n_sessions cuoc hop AMI sdm (CC BY 4.0), bo 4 cuoc hop da dung trong naten."""
    from datasets import Audio, load_dataset
    sess: dict[str, list[tuple[np.ndarray, str]]] = defaultdict(list)
    durs: dict[str, float] = defaultdict(float)
    target_per_sess = 420.0
    for spl in ("validation", "test", "train"):
        ds = load_dataset("edinburghcstr/ami", "sdm", split=spl, streaming=True).cast_column("audio", Audio(decode=False))
        for row in ds:
            mid = str(row.get("meeting_id") or "")
            if not mid or mid.startswith(AMI_SKIP_PREFIX):
                continue
            if len(sess) >= n_sessions and mid not in sess:
                if all(durs[k] >= target_per_sess for k in sess):
                    break
                continue
            if durs[mid] >= target_per_sess:
                continue
            try:
                x = decode_audio_bytes(row["audio"])
            except Exception:  # noqa: BLE001
                continue
            spk = str(row.get("speaker_id") or "u")
            sess[mid].append((x, spk))
            durs[mid] += len(x) / SR
        if len(sess) >= n_sessions and sum(v >= 320.0 for v in durs.values()) >= min(n_sessions, 10):
            break
    print(f"AMI sdm: {len(sess)} cuoc hop, tong {sum(durs.values())/60:.1f} phut (hop >=320s: {sum(v>=320 for v in durs.values())})", flush=True)
    return dict(sess)


def pitch_shift_fast(x: np.ndarray, st: float, tool: str) -> tuple[np.ndarray, str]:
    """Dich cao do nhanh (dung duoc cho ca tep dai 5-6 phut)."""
    if tool == "pedalboard":
        from pedalboard import Pedalboard, PitchShift
        y = Pedalboard([PitchShift(semitones=float(st))])(x[None, :].astype(np.float32), SR)[0]
        return y[:len(x)].astype(np.float32), "pedalboard PitchShift"
    if tool == "signalsmith":
        from python_stretch.Signalsmith import Stretch
        s = Stretch()
        s.preset(1, SR, True)
        s.setTransposeSemitones(float(st))
        y = np.asarray(s.process(x[None, :].astype(np.float32))[0], np.float32).ravel()
        return (y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))), "python-stretch (Signalsmith)"
    if tool == "rubberband":
        f = 2.0 ** (st / 12.0)
        return G.ffmpeg_af(x, f"rubberband=pitch={f:.5f}:formant=preserved"), "ffmpeg rubberband"
    # asetrate + atempo (giu kin)
    f = 2.0 ** (st / 12.0)
    return G.ffmpeg_af(x, f"asetrate={int(round(SR * f))},aresample={SR},atempo={1.0/f:.5f}"), "ffmpeg asetrate+atempo"


def denoise_fast(x: np.ndarray, tool: str, rng: np.random.Generator) -> tuple[np.ndarray, str, bool]:
    """Khu on nhanh cho tep ngan va tep dai."""
    if tool == "rnnoise":
        y, _ = G.apply_tool("rnnoise", x, rng)
        return y, "pyrnnoise (xiph rnnoise)", False
    if tool == "afftdn":
        y, _ = G.apply_tool("afftdn", x, rng)
        return y, "ffmpeg afftdn", False
    if tool == "nr_dung":
        y, _ = G.apply_tool("nr_dung", x, rng)
        return y, "noisereduce dung", False
    y, _ = G.apply_tool("afwtdn", x, rng)
    return y, "ffmpeg afwtdn", True


def long_segments(dur: float, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Chon 2-3 doan sua 1,5-5 s trai o DAU (10-30 s), GIUA, va CUOI (ke ca > 300 s khi tep >= 5 phut) (ham thuan)."""
    segs = []
    # Dau tep
    a0 = float(rng.uniform(5.0, min(25.0, max(6.0, dur * 0.15))))
    L0 = float(rng.uniform(1.5, 4.5))
    segs.append((round(a0, 3), round(min(a0 + L0, dur - 2.0), 3)))
    # Giua tep
    am = float(rng.uniform(dur * 0.40, dur * 0.55))
    Lm = float(rng.uniform(1.5, 5.0))
    segs.append((round(am, 3), round(min(am + Lm, dur - 2.0), 3)))
    # Cuoi tep (> 5 phut neu tep >= 315 s)
    if dur >= 315.0:
        ae = float(rng.uniform(302.0, min(dur - 6.0, 330.0)))
    else:
        ae = float(rng.uniform(dur * 0.78, max(dur * 0.79, dur - 8.0)))
    Le = float(rng.uniform(1.5, 4.5))
    if ae + Le < dur - 0.5:
        segs.append((round(ae, 3), round(ae + Le, 3)))
    return sorted(segs)


def make_rec(rid: str, kind: str, lang: str, src: str, sess_id: str, edits: list, n_spk: int, dur_s: float, is_long: bool, extra: dict | None = None) -> dict:
    l2 = sorted({e["level2"] for e in edits})
    per = f"{src}:{sess_id}"
    meta = {
        "lang": lang, "source": src, "person": per, "speaker": per, "recording": sess_id,
        "level1": ["02_ai_hau_ky"] if l2 else ["01_nguyen_ban"], "level2": l2, "edits": edits,
        "kenh": "goc", "so_nguoi_noi": int(n_spk), "do_dai_s": round(float(dur_s), 2),
        "nhom_do_dai": "1-10ph" if is_long else "3-16s" if dur_s <= 16 else "16-64s",
        "nguon_noi_lien_tiep": True, "tao_boi": "P3 sinh_dai_nhieu_nguoi v1",
        "giu_kin": any(e.get("giu_kin") for e in edits),
    }
    if extra:
        meta.update(extra)
    return {"id": rid, "kind": kind, "cfg": "goc", "src": sess_id, "wav": f"../v6/p3dai/{kind}/{rid}.wav", "meta": meta}


def build_lang(lang: str, src: str, sessions: dict, out_dir: str, seed: int) -> list[dict]:
    recs = []
    skeys = sorted(sessions.keys())
    long_durs = [90.0, 150.0, 240.0, 315.0, 335.0, 355.0]  # 50 % >= 5 phut (300 s)!
    den_tools = ["rnnoise", "afftdn", "nr_dung", "afwtdn"]
    voi_tools = ["pedalboard", "signalsmith", "rubberband", "asetrate"]

    for idx, sid in enumerate(skeys):
        utts = sessions[sid]
        rng = np.random.default_rng(zlib.crc32(f"dai{seed}:{lang}:{sid}".encode()))
        # A. 8 short multi-speaker clips (10-22 s) per session (5 clean 01 hard neg + 3 with 02 edits)
        n_u = len(utts)
        for c in range(8):
            start_i = (c * max(1, n_u // 9)) % max(1, n_u - 1)
            tgt = float(rng.uniform(11.0, 21.0))
            res = concat_turns(utts[start_i:], tgt, rng, require_multi=True)
            if res is None:
                res = concat_turns(utts[start_i:], tgt, rng, require_multi=False)
            if res is None:
                continue
            x, n_spk = res
            dur = len(x) / SR
            tag = f"{lang}_{sid}_m{c:02d}"
            if c < 5:
                # 01 multi-speaker hard negative
                rid = f"{PREFIX}_ms01_{tag}"
                G.write_wav(os.path.join(out_dir, "nguyen_ban_nhieu_nguoi", rid + ".wav"), x)
                recs.append(make_rec(rid, "nguyen_ban_nhieu_nguoi", lang, src, sid, [], n_spk, dur, False))
            elif c == 5:
                # 02_nen_cuc_bo on multi-speaker
                dt = den_tools[(idx + c) % len(den_tools)]
                y_full, tname, held = denoise_fast(x, dt, rng)
                segs = G.choose_segments(dur, rng, G.frame_db(x), snap=True)
                if segs:
                    y = G.splice(x, y_full, segs, 30.0)
                    rid = f"{PREFIX}_msnc_{tag}"
                    G.write_wav(os.path.join(out_dir, "nen_cuc_bo", rid + ".wav"), y)
                    eds = [{"level2": "02_nen_cuc_bo", "kind": "segment", "start": a, "end": b, "tool": tname, "tool_group": dt, "giu_kin": held, **G.qc(x, y, [(a, b)])} for a, b in segs]
                    recs.append(make_rec(rid, "nen_cuc_bo", lang, src, sid, eds, n_spk, dur, False))
            elif c == 6:
                # 02_giong_cuc_bo on multi-speaker
                vt = voi_tools[(idx + c) % len(voi_tools)]
                st = float(rng.choice([-3.0, -2.5, 2.5, 3.0, 4.0]))
                y_full, tname = pitch_shift_fast(x, st, vt)
                segs = G.choose_segments(dur, rng, G.frame_db(x), snap=True)
                if segs:
                    y = G.splice(x, y_full, segs, 30.0)
                    rid = f"{PREFIX}_msgc_{tag}"
                    G.write_wav(os.path.join(out_dir, "giong_cuc_bo", rid + ".wav"), y)
                    eds = [{"level2": "02_giong_cuc_bo", "kind": "segment", "start": a, "end": b, "tool": tname, "tool_group": vt, "f0_shift_st": st, "giu_kin": vt == "asetrate"} for a, b in segs]
                    recs.append(make_rec(rid, "giong_cuc_bo", lang, src, sid, eds, n_spk, dur, False))
            else:
                # 02 global (alternate nen / giong)
                if idx % 2 == 0:
                    dt = den_tools[idx % len(den_tools)]
                    y, tname, held = denoise_fast(x, dt, rng)
                    rid = f"{PREFIX}_msnt_{tag}"
                    G.write_wav(os.path.join(out_dir, "nen_toan_cuc", rid + ".wav"), y)
                    eds = [{"level2": "02_nen_toan_cuc", "kind": "global", "tool": tname, "tool_group": dt, "giu_kin": held, **G.qc(x, y)}]
                    recs.append(make_rec(rid, "nen_toan_cuc", lang, src, sid, eds, n_spk, dur, False))
                else:
                    vt = voi_tools[idx % len(voi_tools)]
                    st = float(rng.choice([-3.0, 2.5, 3.0, 4.0]))
                    y, tname = pitch_shift_fast(x, st, vt)
                    rid = f"{PREFIX}_msgt_{tag}"
                    G.write_wav(os.path.join(out_dir, "giong_toan_cuc", rid + ".wav"), y)
                    eds = [{"level2": "02_giong_toan_cuc", "kind": "global", "tool": tname, "tool_group": vt, "f0_shift_st": st, "giu_kin": vt == "asetrate"}]
                    recs.append(make_rec(rid, "giong_toan_cuc", lang, src, sid, eds, n_spk, dur, False))

        # B. Long 1-10 minute recording (including >= 5 min for half of sessions!)
        tgt_long = long_durs[idx % len(long_durs)]
        resL = concat_turns(utts, tgt_long, rng, require_multi=False)
        if resL is None or len(resL[0]) < 65 * SR:
            continue
        xL, n_spkL = resL
        durL = len(xL) / SR
        ltag = f"{lang}_{sid}_L"
        # 1) Long 01 real
        rid0 = f"{PREFIX}_l01_{ltag}"
        G.write_wav(os.path.join(out_dir, "nguyen_ban_dai", rid0 + ".wav"), xL)
        recs.append(make_rec(rid0, "nguyen_ban_dai", lang, src, sid, [], n_spkL, durL, True))

        # 2) Long 02_nen_cuc_bo (only process the 3 edited windows + margin for speed!)
        dt = den_tools[idx % len(den_tools)]
        segs_n = long_segments(durL, rng)
        y_nc = xL.copy()
        eds_n = []
        for a, b in segs_n:
            p0, p1 = max(0, int((a - 2.0) * SR)), min(len(xL), int((b + 2.0) * SR))
            proc_w, tname, held = denoise_fast(xL[p0:p1], dt, rng)
            sub_segs = [(a - p0 / SR, b - p0 / SR)]
            y_nc[p0:p1] = G.splice(xL[p0:p1], proc_w, sub_segs, 35.0)
            eds_n.append({"level2": "02_nen_cuc_bo", "kind": "segment", "start": a, "end": b, "tool": tname, "tool_group": dt, "giu_kin": held, **G.qc(xL[p0:p1], y_nc[p0:p1], sub_segs)})
        rid_nc = f"{PREFIX}_lnc_{ltag}"
        G.write_wav(os.path.join(out_dir, "nen_cuc_bo", rid_nc + ".wav"), y_nc)
        recs.append(make_rec(rid_nc, "nen_cuc_bo", lang, src, sid, eds_n, n_spkL, durL, True))

        # 3) Long 02_giong_cuc_bo
        vt = voi_tools[idx % len(voi_tools)]
        st = float(rng.choice([-3.0, 2.5, 3.0, 4.0]))
        segs_g = long_segments(durL, rng)
        y_gc = xL.copy()
        eds_g = []
        for a, b in segs_g:
            p0, p1 = max(0, int((a - 1.0) * SR)), min(len(xL), int((b + 1.0) * SR))
            proc_w, tname = pitch_shift_fast(xL[p0:p1], st, vt)
            sub_segs = [(a - p0 / SR, b - p0 / SR)]
            y_gc[p0:p1] = G.splice(xL[p0:p1], proc_w, sub_segs, 35.0)
            eds_g.append({"level2": "02_giong_cuc_bo", "kind": "segment", "start": a, "end": b, "tool": tname, "tool_group": vt, "f0_shift_st": st, "giu_kin": vt == "asetrate"})
        rid_gc = f"{PREFIX}_lgc_{ltag}"
        G.write_wav(os.path.join(out_dir, "giong_cuc_bo", rid_gc + ".wav"), y_gc)
        recs.append(make_rec(rid_gc, "giong_cuc_bo", lang, src, sid, eds_g, n_spkL, durL, True))

        # 4) Long global 02_nen_toan_cuc
        y_nt, tname_n, held_n = denoise_fast(xL, dt, rng)
        rid_nt = f"{PREFIX}_lnt_{ltag}"
        G.write_wav(os.path.join(out_dir, "nen_toan_cuc", rid_nt + ".wav"), y_nt)
        eds_nt = [{"level2": "02_nen_toan_cuc", "kind": "global", "tool": tname_n, "tool_group": dt, "giu_kin": held_n, **G.qc(xL, y_nt)}]
        recs.append(make_rec(rid_nt, "nen_toan_cuc", lang, src, sid, eds_nt, n_spkL, durL, True))

        # 5) Long global 02_giong_toan_cuc
        y_gt, tname_g = pitch_shift_fast(xL, st, vt)
        rid_gt = f"{PREFIX}_lgt_{ltag}"
        G.write_wav(os.path.join(out_dir, "giong_toan_cuc", rid_gt + ".wav"), y_gt)
        eds_gt = [{"level2": "02_giong_toan_cuc", "kind": "global", "tool": tname_g, "tool_group": vt, "f0_shift_st": st, "giu_kin": vt == "asetrate"}]
        recs.append(make_rec(rid_gt, "giong_toan_cuc", lang, src, sid, eds_gt, n_spkL, durL, True))

        print(f"  [{lang}] {idx + 1}/{len(skeys)} {sid}: long={durL:.0f}s n_spk={n_spkL} total_recs={len(recs)}", flush=True)
    return recs


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-sess", type=int, default=12)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(BASE, "data_labels", "v6", "p3dai"))
    a = ap.parse_args()
    t0 = time.time()
    vm = collect_vietmed(a.n_sess)
    ami = collect_ami(a.n_sess)
    recs = build_lang("vi", "vietmed", vm, a.out, a.seed) + build_lang("en", "ami", ami, a.out, a.seed)
    recs.sort(key=lambda r: r["id"])
    os.makedirs(a.out, exist_ok=True)
    mp = os.path.join(a.out, "manifest.json")
    json.dump(recs, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"xong: {len(recs)} ban ghi -> {mp} ({time.time() - t0:.0f}s)")


def selftest() -> None:
    rng = np.random.default_rng(0)
    utts = [(rng.normal(0, 0.1, SR * 4).astype(np.float32), f"s{k % 2}") for k in range(5)]
    y, ns = concat_turns(utts, 12.0, rng, True)
    assert ns == 2 and 10 * SR <= len(y) <= 15 * SR
    segs = long_segments(340.0, rng)
    assert len(segs) == 3 and segs[-1][0] >= 300.0
    print("sinh_dai_nhieu_nguoi selftest dat")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        selftest()
    else:
        main()
