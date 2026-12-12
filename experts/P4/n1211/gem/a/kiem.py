# -*- coding: utf-8 -*-
"""11/12 GEM-A buoc 0 — KIEM TOAN (PHAN_TICH_DE_XUAT_P4_1112 §3) tren OOF that cua nen MULCQG + LEN (vi LEN7V-R1, en LEN2), A2X + A1R, f03 0,5 %, 3 nen.
Noi du lieu kho vao manifest cua Gemini (goc/audit_oof_p4.py, goi NGUYEN ham audit_oof) + so do theo dinh nghia P0 (req_check) ben canh.
Dien giai (ghi trong bao cao):
  - pred_events_ghep = dong ghep song (live_rows) cua records cuoi (ke ca dong ghep LEN); pred_events_xoa_pre_len = dong xoa cua records truoc LEN
    (VA_i8du n1206_bac1/rec_mulcqg); pred_events_len_added = dong xoa co o records cuoi ma khong co o truoc LEN.
  - stage1_windows_xoa = cua so 6 s quanh moi de cu cua bang H6 (cache/n1113_h6i8/ung.pkl, LoRA W6B2 doan 6 s co dinh o giua; MULCQG +-0,5 s).
  - is_crossfade = fade_ms > 5; is_copy_move = donor_where == 'cung_ban_ghi'; has_codec_grid = tep co trong cache luoi MULCQG (vi) / LEN zg >= 10.
  - Q2a «cat trong lang»: ham lang cua Gemini (khung 20 ms, p85 - 22 dB) nhung cua so = moc +-60 ms (span start/end cua nhan xoa la moc +-0,25 s nhan tao).
Chi doc; ghi experts/P4/n1211/gem/a/out/kiem_*.{json,md}. CPU vai phut."""
import collections, importlib.util, json, os, pickle, sys
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
from v6.natural import req_check as RC  # noqa: E402
from experts.P4 import common as C  # noqa: E402
VA = "/data/work/longvnm/local/VA_i8du/experts/P4"
S3 = ("vft4v", "vft4vs1", "vft4vs2"); RR = {"vi": "R1", "en": "R0"}; DT = 0.02
OUT = os.path.join(KHO, "experts/P4/n1211/gem/a/out")
sp = importlib.util.spec_from_file_location("ga", os.path.join(KHO, "experts/P4/n1211/gem/goc/audit_oof_p4.py")); GA = importlib.util.module_from_spec(sp); sp.loader.exec_module(GA)


def nap(p):
    return pickle.load(open(p, "rb"))


def recs(lg, s):
    fin = nap(os.path.join(KHO, f"experts/P4/cache/n1210_chac/rec_{lg}_f5_{RR[lg]}_{s}.pkl"))
    pre = {r["id"]: r for r in nap(os.path.join(VA, f"cache/n1206_bac1/rec_mulcqg_{s}.pkl"))[lg]}
    nen = {r["id"]: r for r in nap(os.path.join(VA, f"cache/n1206_bac1/rec_nen_{s}.pkl"))[lg]}
    return fin, pre, nen


def seg(rows, t):
    return [x for x in rows if RC.row_type(x) == t and RC.is_segment(x)]


def key(x):
    return (RC.row_type(x), round(float(x["start"]), 3), round(float(x["end"]), 3)) if RC.is_segment(x) else (RC.row_type(x), x.get("level2"))


def p4ed(r):
    return [(e, t) for e in (r.get("_m") or {}).get("edits") or [] for t in [RC.edit_type(e)] if t in ("ghep", "xoa") and RC.is_segment(e)]


def ung():
    u = nap(os.path.join(VA, "cache/n1113_h6i8/ung.pkl")); n = len(u["id"])
    ft = np.load(os.path.join(VA, "cache/n1118_vong/ft8/oof_ft_w6b2m3.npy"))[:n]
    U = collections.defaultdict(list)
    for k in range(n):
        U[u["id"][k]].append((int(u["t"][k]), float(ft[k])))
    return U, u, ft


def luoi_ids():
    g = set(nap(os.path.join(KHO, "experts/P4/cache/n1205_luoimu/all.pkl")).keys())
    for p in ("n1209_len7/q_vi.pkl", "n1209_len2/q_en.pkl"):
        g |= {i for i, q in nap(os.path.join(KHO, "experts/P4/cache", p)).items() if q[0] >= 10.0}
    return g


def manifest(lg, s, it, U, G):
    fin, pre, _ = recs(lg, s); M = []
    import soundfile as sf
    for r in fin:
        i = r["id"]; rows = RC.live_rows(r); p0 = RC.live_rows(pre[i]); k0 = {key(x) for x in p0}
        ev = [{"start": float(e["start"]), "end": float(e["end"]), "type": t, "is_crossfade": float(e.get("fade_ms") or 0) > 5,
               "is_copy_move": e.get("donor_where") == "cung_ban_ghi"} for e, t in p4ed(r)]
        M.append({"utt_id": i, "lang": lg, "fold": it[i]["fold"], "label": r["expected"], "source_tag": str((it[i]["meta"] or {}).get("source")),
                  "duration_s": sf.info(it[i]["wav"]).duration, "has_codec_grid": i in G, "wav_path": it[i]["wav"], "gt_events": ev,
                  "pred_events_ghep": [{"start": float(x["start"]), "end": float(x["end"]), "score": 1.0} for x in seg(rows, "ghep")],
                  "pred_events_xoa_pre_len": [{"start": float(x["start"]), "end": float(x["end"]), "score": 1.0} for x in seg(p0, "xoa")],
                  "pred_events_len_added": [{"start": float(x["start"]), "end": float(x["end"]), "score": 1.0} for x in seg(rows, "xoa") if key(x) not in k0],
                  "stage1_windows_xoa": [{"start": t * DT + DT / 2 - 3.0, "end": t * DT + DT / 2 + 3.0} for t, _ in U.get(i, [])]})
    return M


def im_lang(wav, j):
    m = GA.compute_vad_silence_flags(wav); a, b = max(0, int((j - 0.06) / DT)), min(len(m), int((j + 0.06) / DT) + 1)
    return bool(b > a and m[a:b].all())


def p0(lg, s, it, U, u, ft):
    """So theo dinh nghia P0 (req_check): Q1 (vi), Q2, Q3, Q4."""
    fin, pre, nen = recs(lg, s); o = collections.Counter(); ftm, ft01 = [], []
    lgm = u["vi"] if lg == "vi" else ~u["vi"]; ft01 = ft[lgm & u["real"] & ~u["vss"]]
    fl = {"ghep": 0, "xoa": 0, "len": 0}; nf = 0; lst = []
    for r in fin:
        i = r["id"]; rows = RC.live_rows(r); k0 = {key(x) for x in RC.live_rows(pre[i])}; kn = {key(x) for x in RC.live_rows(nen[i])}
        X = seg(rows, "xoa"); G = seg(rows, "ghep"); cand = U.get(i, [])
        for e, t in p4ed(r):
            j = RC.joint_of(e) if t == "xoa" else None
            if t == "xoa":
                hit = [x for x in X if RC.seg_match(e, x, "xoa")]; o["x_n"] += 1; o["x_tp"] += bool(hit)
                w6 = any(abs(tc * DT + DT / 2 - j) <= 3.0 for tc, _ in cand); w05 = [f for tc, f in cand if abs(tc * DT + DT / 2 - j) <= 0.5]
                o["x_w6"] += w6; o["x_w05"] += bool(w05)
                if not hit:
                    o["x_miss"] += 1; o["x_miss_w6"] += w6; o["x_miss_w05"] += bool(w05)
                    if w05:
                        ftm.append(max(w05))
                else:
                    o["x_tp_nen"] += any(key(x) in kn for x in hit); o["x_tp_pre"] += any(key(x) in k0 for x in hit)
                    o["x_tp_fade0"] += float(e.get("fade_ms") or 0) == 0; o["x_tp_fade5"] += float(e.get("fade_ms") or 0) > 5
                    o["x_tp_lang"] += im_lang(it[i]["wav"], j)
                if not hit:
                    o["x_miss_fade0"] += float(e.get("fade_ms") or 0) == 0; o["x_miss_fade5"] += float(e.get("fade_ms") or 0) > 5
                    o["x_miss_lang"] += im_lang(it[i]["wav"], j)
                if not any(RC.edge_ok(e, x, "xoa") for x in X):
                    o["r10_x_sai"] += 1
                    if any(RC.joint_dist(j, x) <= 1.0 for x in X):
                        o["r10_x_lech"] += 1
                    elif any(RC.joint_dist(j, x) <= 0.5 for x in G):
                        o["r10_x_thanh_ghep"] += 1
                    else:
                        o["r10_x_bosot"] += 1
            else:
                o["g_n"] += 1
                if not any(RC.edge_ok(e, x, "ghep") for x in G):
                    o["r10_g_sai"] += 1; a0, a1 = float(e["start"]), float(e["end"])
                    if [x for x in G if RC.iou((x["start"], x["end"]), (a0, a1)) > 0]:
                        o["r10_g_lech"] += 1
                    elif any(float(x["end"]) >= a0 - 0.5 and float(x["start"]) <= a1 + 0.5 for x in X):
                        o["r10_g_thanh_xoa"] += 1; o["r10_g_thanh_xoa_cm"] += e.get("donor_where") == "cung_ban_ghi"
                    else:
                        o["r10_g_bosot"] += 1
        tx = [e for e, t in p4ed(r) if t == "xoa"]; tg = [e for e, t in p4ed(r) if t == "ghep"]
        for x in X:                                                  # FP dong xoa (seg_match)
            if any(RC.seg_match(e, x, "xoa") for e in tx):
                continue
            o["fpx"] += 1; c = (float(x["start"]) + float(x["end"])) / 2
            if r["expected"] == "02":
                o["fpx_02"] += 1
            elif any(min(abs(c - float(e["start"])), abs(c - float(e["end"]))) <= 0.25 for e in tg):
                o["fpx_megghep"] += 1
            elif any(float(e["start"]) - 0.25 <= c <= float(e["end"]) + 0.25 for e in tg):
                o["fpx_tronghep"] += 1
            elif r["expected"] == "01":
                o["fpx_01"] += 1
            else:
                o["fpx_03khac"] += 1
            o["fpx_len"] += key(x) not in k0
        if r["expected"] == "01" and RC.constraint_reasons(r) is None:
            nf += 1; c = RC.contrib(r)
            if c["k4"]:
                src = set()
                for x in rows:
                    if x.get("via") == "ranh_gioi_ghep" or (RC.row_type(x) == "ghep" and RC.is_segment(x)):
                        src.add("len" if key(x) not in k0 else "ghep")
                    elif RC.row_type(x) == "xoa" and RC.is_segment(x):
                        src.add("len" if key(x) not in k0 else "xoa")
                if not src:
                    src.add("khac")                                   # 02 / kenh lane khac
                o["r4_" + "+".join(sorted(src))] += 1; o["r4"] += 1
                d = C.items_nat()[i]; lst.append((i, sorted(src), str((d["meta"] or {}).get("source"))))
    o["n01"] = nf
    pc = {q: float(np.percentile(ft01, q)) for q in (50, 90, 95, 98, 99, 99.5)}
    ftm = np.asarray(ftm); rk = np.array([np.mean(ft01 < v) for v in ftm]) if len(ftm) else np.array([])
    return o, {"ft01_pc": pc, "ftm_n": len(ftm), "ftm_rank_med": float(np.median(rk)) if len(rk) else None,
               "ftm_rank_q": {q: float(np.mean(rk >= q / 100)) for q in (50, 90, 98, 99.5)} if len(rk) else {}}, lst


def main():
    os.makedirs(OUT, exist_ok=True); it = C.items_nat(); U, u, ft = ung(); G = luoi_ids(); R = {}
    for lg in ("vi", "en"):
        for s in S3:
            M = manifest(lg, s, it, U, G); ga = GA.audit_oof(M, lg); o, q1, lst = p0(lg, s, it, U, u, ft)
            R[f"{lg}|{s}"] = {"gemini": ga, "p0": dict(o), "q1b": q1, "r4_tep": lst}
            print(lg, s, json.dumps(ga, ensure_ascii=False), dict(o), q1, flush=True)
    json.dump(R, open(os.path.join(OUT, "kiem.json"), "w"), indent=1, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
