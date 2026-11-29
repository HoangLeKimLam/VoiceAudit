# -*- coding: utf-8 -*-
"""Kiem may THAY nghe tay (KHONG phai nguoi nghe) cho data_labels/v6/p4_cao_vi_dai (13/11). Chay tren GPU qua hang doi.
1. Tep sua (moi tep, moi cho sua): tim vi tri tren tep GOC bang tuong quan mau (ngoai cho sua tep sua trung tep goc tung mau),
   roi ASR doc lap (vinai/PhoWhisper-small) 3 doan:
     obs  = ASR(tep sua [s-3, e+3])            orig = ASR(tep goc [a-3, b+3])
     exp  = ASR(goc [a-3, a]) + ASR(doan chen = tep sua [s, e], neu ghep) + ASR(goc [b, b+3])
   WER(obs, exp) va WER(obs, orig). Cho sua DAT khi WER(obs, exp) <= WER(obs, orig) (ban sua giong 'du kien' hon 'ban goc');
   tep TRUOT khi >= 2 / 3 cho sua truot. Them: tu bi xoa (moc tu wav2vec2 cua host nam tron trong [a, b]) con xuat hien trong obs?
2. Tep that: ty le loi noi / nhac (mat na khung cua bo loc P2 tinh lai tren chinh wav), vet cat con lai (a-d + doi bang thong),
   so nguoi noi = gom cum ECAPA (speechbrain/spkrec-ecapa-voxceleb) tren cua so 3 s nhieu loi, nguong cosine 0,5, cum >= 10 % cua so.
3. So do mo ta cho moi tep that (de so Luan Sach voi kenh khac, KHONG ket luan giong may): F0 (pyin, 60 s giua tep) do lech chuan
   ban cung, ty le khung co thanh, toc do noi (tu / giay noi theo moc tu host), do lech chuan do dai khoang lang 0,2-2 s.
Ra data_labels/v6/p4_cao_vi_dai/kiem_may.jsonl (ghi them tung dong, bo qua id da co -> chay lai duoc).
  PYTHONPATH=experts/P4/cao_1113/cao_vi_dai/_pkg python experts/P4/cao_1113/cao_vi_dai/kiem_may.py [--cpu] [--chi id1,id2]"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
os.environ.setdefault("HF_HOME", os.path.join(BASE, "..", "VoiceAudit_dl", ".cache", "hf"))
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, os.path.join(HERE, "_pkg"))
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 16000
V4 = os.path.join(BASE, "data_labels", "realistic_v4")
SET = os.path.join(BASE, "data_labels", "v6", "p4_cao_vi_dai")


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    if not r:
        return float(len(h) > 0)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / len(r)


def tim(y: np.ndarray, x: np.ndarray, t_y: float, lo: float, hi: float) -> float:
    """vi tri (giay, tren x) cua 0,25 s cua y bat dau tai t_y, tim trong x[lo, hi] bang tuong quan chuan hoa (ham thuan)."""
    from scipy.signal import correlate
    q = y[int(t_y * SR):int(t_y * SR) + SR // 4]
    i0, i1 = max(0, int(lo * SR)), min(len(x), int(hi * SR) + len(q))
    seg = x[i0:i1]
    if len(q) < 100 or len(seg) <= len(q):
        return lo
    c = correlate(seg, q, mode="valid")
    e = np.sqrt(np.convolve(seg ** 2, np.ones(len(q)), mode="valid")) * np.linalg.norm(q) + 1e-9
    return (i0 + int(np.argmax(c / e))) / SR


def vi_tri_goc(y, x, eds):
    """[(s, e, a, b)]: s / e tren tep sua, a / b tren tep goc cho moi cho sua (cong don lech)."""
    out, shift = [], 0.0
    for ed in eds:
        s = ed["joint"] if ed["op"] == "xoa_loi" else ed["start"]
        e = ed["joint"] if ed["op"] == "xoa_loi" else ed["end"]
        a = s - shift
        p = tim(y, x, e + 0.06, a - 0.5, a + 6.0)        # 60 ms sau moi noi phai: van la am thanh goc
        b = p - 0.06
        out.append((s, e, a, b))
        shift = (e + 0.06) - p
    return out


def main():
    import torch
    from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor, pipeline
    dev = "cpu" if "--cpu" in sys.argv else "cuda:0"
    chi = set(sys.argv[sys.argv.index("--chi") + 1].split(",")) if "--chi" in sys.argv else None
    recs = json.load(open(os.path.join(SET, "manifest.json"), encoding="utf-8"))
    hosts = {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(BASE, "data", "scrape", "cao_vi_dai", "hosts.jsonl"), encoding="utf-8")}
    # ban cache PhoWhisper-small khong co tokenizer / generation_config -> dung cua openai/whisper-small (cung bo tu vung)
    pm = WhisperForConditionalGeneration.from_pretrained("vinai/PhoWhisper-small", torch_dtype=torch.float16 if dev != "cpu" else torch.float32)
    pm.generation_config = GenerationConfig.from_pretrained("openai/whisper-small")
    pp = WhisperProcessor.from_pretrained("openai/whisper-small")
    asr = pipeline("automatic-speech-recognition", model=pm, tokenizer=pp.tokenizer, feature_extractor=pp.feature_extractor, device=dev)

    def tx(clips):
        clips = [c if len(c) >= SR // 5 else np.pad(c, (0, SR // 5 - len(c))) for c in clips]
        r = asr([{"raw": c.astype(np.float32), "sampling_rate": SR} for c in clips], batch_size=16, generate_kwargs={"language": "vi", "task": "transcribe"})
        return [" ".join(o["text"].lower().replace(",", " ").replace(".", " ").replace("?", " ").split()) for o in r]

    def cut(z, t0, t1):
        return z[max(0, int(t0 * SR)):max(0, int(t1 * SR))]

    goc = {r["meta"]["host_file"]: r for r in recs if r["kind"] == "nguyen_ban"}
    out_p = os.path.join(SET, "kiem_may.jsonl")
    done = {json.loads(l)["id"] for l in open(out_p, encoding="utf-8")} if os.path.exists(out_p) else set()
    chi = (chi or {r["id"] for r in recs}) - done
    for r in recs:
        if r["kind"] == "nguyen_ban" or (chi and r["id"] not in chi):
            continue
        y, _ = sf.read(os.path.normpath(os.path.join(V4, r["wav"])), dtype="float32")
        x, _ = sf.read(os.path.normpath(os.path.join(V4, goc[r["meta"]["host_file"]]["wav"])), dtype="float32")
        eds = r["meta"]["edits"]
        vt = vi_tri_goc(y, x, eds)
        clips = []
        for (s, e, a, b), ed in zip(vt, eds):
            clips += [cut(y, s - 3, e + 3), cut(x, a - 3, b + 3), cut(x, a - 3, a), cut(x, b, b + 3)]
            if ed["op"] != "xoa_loi":
                clips.append(cut(y, s, e))
        T = tx(clips)
        k, per = 0, []
        words = hosts[r["meta"]["host_file"]]["words"]
        for (s, e, a, b), ed in zip(vt, eds):
            obs, orig, left, right = T[k:k + 4]
            k += 4
            ins = ""
            if ed["op"] != "xoa_loi":
                ins = T[k]
                k += 1
            exp = " ".join(w for w in (left, ins, right) if w)
            de, do = wer(exp, obs), wer(orig, obs)
            xoa_w = [w[0] for w in words if w[1] >= a - 0.02 and w[2] <= b + 0.02] if ed["op"] == "xoa_loi" else []
            per.append({"vi_tri": ed["vi_tri"], "s": round(s, 2), "e": round(e, 2), "a_goc": round(a, 2), "b_goc": round(b, 2),
                        "obs": obs, "exp": exp, "orig": orig, "wer_exp": round(de, 3), "wer_goc": round(do, 3), "dat": de <= do,
                        "tu_xoa_w2v": xoa_w, "tu_xoa_con_trong_obs": [w for w in xoa_w if w in obs.split()]})
        n_truot = sum(not p["dat"] for p in per)
        ghi(out_p, {"id": r["id"], "kind": r["kind"], "person": r["meta"]["person"], "loai": "sua", "cho_sua": per,
                     "wer_exp_tb": round(float(np.mean([p["wer_exp"] for p in per])), 3), "so_cho_truot": n_truot, "truot": n_truot >= 2})
        print(r["id"], "truot" if n_truot >= 2 else "dat", [p["wer_exp"] for p in per], [p["wer_goc"] for p in per], flush=True)
    del asr, pm
    torch.cuda.empty_cache()
    that(recs, hosts, chi, dev, out_p)
    s = [json.loads(l) for l in open(out_p, encoding="utf-8")]
    s = [r for r in s if r["loai"] == "sua"]
    print(f"tep sua {len(s)}: truot {sum(r['truot'] for r in s)}; cho sua {sum(len(r['cho_sua']) for r in s)}: "
          f"truot {sum(not p['dat'] for r in s for p in r['cho_sua'])}; WER(obs, exp) tb {np.mean([r['wer_exp_tb'] for r in s]):.3f}")


def ghi(p, row):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def that(recs, hosts, chi, dev, out_p):
    import librosa
    from sklearn.cluster import AgglomerativeClustering
    from speechbrain.inference.speaker import EncoderClassifier
    import torch
    sys.path.insert(0, os.path.join(BASE, "..", "VoiceAudit_dl", "he_thong_p2"))
    from v6.scrape import frames as FR  # bo loc P2 (chi doc)
    enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=os.path.join(HERE, "_pkg", "_ecapa"),
                                         run_opts={"device": dev})
    for r in recs:
        if r["kind"] != "nguyen_ban" or (chi and r["id"] not in chi):
            continue
        x, _ = sf.read(os.path.normpath(os.path.join(V4, r["wav"])), dtype="float32")
        F, speech, nf = FR.analyse_array(x)
        music = FR.music_mask(F, speech)
        cuts = FR.detect_cuts(F, speech, edge_s=1.0)
        sw = FR.bw_switches(F, speech)
        # ECAPA tren cua so 3 s co >= 70 % khung loi
        W = int(3 / FR.FR_S)
        wins = [i for i in range(0, len(speech) - W, W) if speech[i:i + W].mean() >= 0.7]
        emb = None
        if len(wins) >= 3:
            with torch.no_grad():
                b = np.stack([x[int(i * FR.FR_S * SR):int(i * FR.FR_S * SR) + 3 * SR] for i in wins])
                emb = np.concatenate([torch.nn.functional.normalize(enc.encode_batch(torch.tensor(b[j:j + 16])).squeeze(1), dim=-1).cpu().numpy()
                                      for j in range(0, len(b), 16)])
        if emb is not None:
            lab = AgglomerativeClustering(n_clusters=None, distance_threshold=0.5, metric="cosine", linkage="average").fit_predict(emb)
            cnt = np.bincount(lab)
            n_spk, dom = int((cnt >= max(2, 0.1 * len(lab))).sum()) or 1, float(cnt.max() / len(lab))
            sim = emb @ emb.mean(0) / np.linalg.norm(emb.mean(0))
        else:
            n_spk, dom, sim = None, None, np.array([np.nan])
        # mo ta giong (60 s giua tep)
        mid = len(x) // 2
        seg = x[max(0, mid - 30 * SR):mid + 30 * SR]
        f0, vf, _ = librosa.pyin(seg, fmin=60, fmax=400, sr=SR, frame_length=1024, hop_length=320)
        f0v = f0[vf & ~np.isnan(f0)]
        st = 12 * np.log2(f0v / np.median(f0v)) if len(f0v) > 10 else np.array([np.nan])
        h = hosts[r["meta"]["host_file"]]
        w = h["words"]
        gaps = np.array([w[i + 1][1] - w[i][2] for i in range(len(w) - 1)])
        pauses = gaps[(gaps >= 0.2) & (gaps <= 2.0)]
        speak = sum(t[2] - t[1] for t in w) or 1.0
        o = {"id": r["id"], "person": r["meta"]["person"], "loai": "that", "dur": round(len(x) / SR, 1),
             "ty_le_loi": round(float(speech.mean()), 3), "ty_le_nhac": round(float(music.mean()), 4),
             "vet_cat": len(cuts), "vet_cat_loai": sorted({c["type"] for c in cuts}), "doi_bang_thong": len(sw),
             "so_nguoi_ecapa": n_spk, "cum_chinh": round(dom, 3) if dom is not None else None,
             "cos_tb_voi_tam": round(float(np.nanmean(sim)), 3), "cos_p10_voi_tam": round(float(np.nanpercentile(sim, 10)), 3),
             "f0_std_ban_cung": round(float(np.nanstd(st)), 2), "ty_le_khung_co_thanh": round(float(np.mean(vf)), 3),
             "tu_moi_giay_noi": round(len(w) / speak, 2), "khoang_lang_tb": round(float(pauses.mean()), 3) if len(pauses) else None,
             "khoang_lang_cv": round(float(pauses.std() / pauses.mean()), 3) if len(pauses) > 3 else None}
        ghi(out_p, o)
        print(o["id"], {k: o[k] for k in ("ty_le_nhac", "vet_cat", "so_nguoi_ecapa", "cum_chinh", "f0_std_ban_cung")}, flush=True)


if __name__ == "__main__":
    assert abs(wer("a b c", "a c") - 1 / 3) < 1e-9 and wer("a b", "a b") == 0
    main()
