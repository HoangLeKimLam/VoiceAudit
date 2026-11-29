# -*- coding: utf-8 -*-
"""cao_en_dai: KIEM MAY THAY NGHE TAY (chua nghe tay nguoi). GPU qua hang doi P4 (whisper-large-v3-turbo + AST + WavLM-SV, < 4 GB).
(1) Moi ban SUA: ASR cua so +-3 s quanh cho sua tren tep sua (E) so voi loi KY VONG ghep tu ASR tung manh cua ban goc:
    xoa  : ky vong = ASR(goc[a-3, a]) + ASR(goc[b, b+3]);                   chua sua = ASR(goc[a-3, b+3])
    chen : ky vong = trai + ASR(doan cho) + ASR(goc[a, a+3]);                 chua sua = ASR(goc[a-3, a+3])
    thay : ky vong = trai + ASR(doan cho) + ASR(goc[b, b+3]);                 chua sua = ASR(goc[a-3, b+3])
    doan cho (ghep) tim lai bang tuong quan chuan hoa (FFT) cua ruot doan dan voi ban goc (ncc ~ 1 khi dung).
    Ghi: wer_ky_vong, wer_chua_sua, ti le tu doan cho / tu bi xoa co mat trong E, ngu canh trai / phai con nguyen.
    Cot `hong` luc chay (wer_ky_vong > 0,4 ...) qua nhieu vi whisper ao giac tren manh ngan; `ghi` dung luat cuoi:
    HONG khi loi E y het ban chua sua (wer_chua_sua == 0) hoac ncc doan cho < 0,9. wer_ky_vong chi de bao.
(2) Moi tep THAT: AST AudioSet P(Music) moi cua so 10 s; so nguoi uoc luong tu WavLM-SV x-vector cua so 3 s (phan cum cosine,
    nguong 0,3, cum >= 10 % cua so); vet cat con lai voi nguong CHAT hon kiem.py (nen 4 dB, muc 6 dB, so 0 >= 5 ms, click K 8).
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kiem_may chay <manifest>     (GPU) -> meta/kiem_may.jsonl
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kiem_may ghi <manifest>      (CPU) -> meta.kiem_may + tam_loai
  .venv/bin/python -X utf8 -B -m experts.P4.cao_1113.cao_en_dai.kiem_may selftest"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import soundfile as sf

from experts.P4 import common as C
from experts.P4.cao_1113.cao_en_dai.kham_pha import OUT

SR = 16000
RES = os.environ.get("KIEM_MAY_RES") or os.path.join(OUT, "kiem_may.jsonl")


def chuan(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def wer(ref: list[str], hyp: list[str]) -> float:
    """khoang cach soan thao tu / len(ref) (ham thuan)."""
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        p, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (r != h))
    return d[len(hyp)] / max(1, len(ref))


def co_mat(words: list[str], hyp: list[str]) -> float:
    """ti le tu cua `words` co trong `hyp` (dem theo multiset) (ham thuan)."""
    from collections import Counter
    h = Counter(hyp)
    k = 0
    for w in words:
        if h[w] > 0:
            h[w] -= 1; k += 1
    return k / max(1, len(words))


def cut_chat(x: np.ndarray) -> dict:
    """vet cat voi nguong chat hon kiem.py (ham thuan)."""
    n = len(x) // 320
    e = 10 * np.log10((x[:n * 320].reshape(n, 320).astype(np.float64) ** 2).mean(1) + 1e-12)
    z = np.concatenate([[0], (x == 0).astype(np.int8), [0]])
    st, en = np.flatnonzero(np.diff(z) == 1), np.flatnonzero(np.diff(z) == -1)
    nz = int(sum(t - s >= 80 for s, t in zip(st, en)))
    nn = nm = 0
    for i in range(750, n - 750 + 1, 250):
        a, b = e[i - 750:i], e[i:i + 750]
        nn += abs(np.percentile(a, 5) - np.percentile(b, 5)) > 4
        nm += abs(np.percentile(a, 90) - np.percentile(b, 90)) > 6
    fr = x[:n * 320].reshape(n, 320)
    dx = np.abs(np.diff(fr, axis=1))
    nk = int(((dx.max(1) > 0.05) & (dx.max(1) / (np.sqrt((dx ** 2).mean(1)) + 1e-9) > 8)).sum())
    return {"so0_5ms": nz, "nhay_nen_4db": int(nn), "nhay_muc_6db": int(nm), "click_k8": nk}


def chay(mf: str) -> None:
    import torch
    from transformers import (ASTFeatureExtractor, ASTForAudioClassification, AutoFeatureExtractor, AutoProcessor,
                              WavLMForXVector, WhisperForConditionalGeneration)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    wp = AutoProcessor.from_pretrained("openai/whisper-large-v3-turbo")
    wm = WhisperForConditionalGeneration.from_pretrained("openai/whisper-large-v3-turbo", torch_dtype=torch.float16,
                                                         attn_implementation="sdpa").to(dev).eval()

    def asr(clips: list[np.ndarray]) -> list[list[str]]:
        out = []
        for i in range(0, len(clips), 16):
            b = [c if len(c) >= SR // 10 else np.zeros(SR // 10, np.float32) for c in clips[i:i + 16]]
            f = wp.feature_extractor(b, sampling_rate=SR, return_tensors="pt").input_features.to(dev, torch.float16)
            with torch.no_grad():
                ids = wm.generate(f, language="en", task="transcribe", max_new_tokens=120)
            out += [chuan(t) for t in wp.batch_decode(ids, skip_special_tokens=True)]
        return out

    recs = json.load(open(mf, encoding="utf-8"))
    done = {json.loads(l)["id"] for l in open(RES, encoding="utf-8")} if os.path.exists(RES) else set()
    goc = {r["meta"]["host_file"]: r for r in recs if r["kind"] == "nguyen_ban"}
    wav = lambda r: os.path.normpath(os.path.join(C.D.V4, r["wav"]))
    by = {}
    for r in recs:
        if r["id"] not in done:
            by.setdefault(r["meta"]["host_file"], []).append(r)
    ast_fe = ASTFeatureExtractor.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593")
    ast = ASTForAudioClassification.from_pretrained("MIT/ast-finetuned-audioset-10-10-0.4593").to(dev).eval()
    i_music = ast.config.label2id["Music"]
    sv_fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(dev).eval()
    for hf, rs in by.items():
        x = sf.read(wav(goc[hf]), dtype="float32")[0]
        X, N2 = None, 1 << int(np.ceil(np.log2(len(x) + 5 * SR)))
        out = []
        for r in rs:
            if r["kind"] == "nguyen_ban":   # (2) tep that
                w10 = [x[s:s + 10 * SR] for s in range(0, len(x) - 5 * SR, 10 * SR)]
                pm = []
                for i in range(0, len(w10), 8):
                    f = ast_fe(w10[i:i + 8], sampling_rate=SR, return_tensors="pt").input_values.to(dev)
                    with torch.no_grad():
                        pm += torch.sigmoid(ast(f).logits[:, i_music]).tolist()
                n = len(x) // 320
                e = 10 * np.log10((x[:n * 320].reshape(n, 320).astype(np.float64) ** 2).mean(1) + 1e-12)
                thr = np.percentile(e, 10) + 12
                w3 = [x[s:s + 3 * SR] for s in range(0, len(x) - 3 * SR, 3 * SR) if (e[s // 320:(s + 3 * SR) // 320] > thr).mean() > 0.5]
                emb = []
                for i in range(0, len(w3), 16):
                    f = sv_fe(w3[i:i + 16], sampling_rate=SR, return_tensors="pt", padding=True).to(dev)
                    with torch.no_grad():
                        emb.append(torch.nn.functional.normalize(sv(**f).embeddings, dim=-1).cpu().numpy())
                emb = np.concatenate(emb) if emb else np.zeros((0, 512))
                from sklearn.cluster import AgglomerativeClustering
                if len(emb) >= 4:
                    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average", distance_threshold=0.3).fit_predict(emb)
                    cnt = np.bincount(lab)
                    big = int((cnt >= 0.1 * len(emb)).sum())
                    main = emb[lab == np.argmax(cnt)].mean(0)
                    sim = emb @ (main / np.linalg.norm(main))
                    phu = float((cnt.sum() - cnt.max()) / cnt.sum())
                else:
                    big, phu, sim = 1, 0.0, np.ones(1)
                out.append({"id": r["id"], "loai": "that", "p_music_tb": round(float(np.mean(pm)), 3),
                            "ti_le_cua_so_nhac": round(float(np.mean(np.array(pm) > 0.5)), 3), "so_cua_so_3s": len(emb),
                            "so_cum_giong_10pc": big, "ti_le_ngoai_cum_chinh": round(phu, 3),
                            "ti_le_sim_duoi_0_6": round(float((sim < 0.6).mean()), 3), **cut_chat(x)})
                continue
            # (1) tep sua
            y = sf.read(wav(r), dtype="float32")[0]
            e = r["meta"]["edits"][0]
            op, a = e["op"], float(e.get("joint", e["start"]))
            seg = None
            if op != "xoa_loi":
                a, ln = float(e["start"]), float(e["end"]) - float(e["start"])
                t0, t1 = int((a + 0.06) * SR), int((a + ln - 0.06) * SR)
                tm = y[t0:t1]
                if X is None:
                    X = torch.fft.rfft(torch.from_numpy(x).to(dev), n=N2)
                T = torch.fft.rfft(torch.from_numpy(tm[::-1].copy()).to(dev), n=N2)
                cor = torch.fft.irfft(X * T, n=N2)[len(tm) - 1:len(x)].cpu().numpy()
                cs = np.concatenate([[0], np.cumsum(x.astype(np.float64) ** 2)])
                en_loc = np.sqrt(cs[len(tm):len(tm) + len(cor)] - cs[:len(cor)]) * np.linalg.norm(tm) + 1e-9
                ncc = cor / en_loc
                p = int(np.argmax(ncc))
                c = p / SR - 0.06
                seg = (c, c + ln, float(ncc[p]))
                b = a + ln - (len(y) - len(x)) / SR if op == "ghep_thay" else a
                ewin = (a - 3, a + ln + 3)
            else:
                b = a + float(e["deleted_s"])
                ewin = (a - 3, a + 3)
            cl = lambda s, t, z: z[max(0, int(s * SR)):max(0, int(t * SR))]
            clips = [cl(*ewin, y), cl(a - 3, a, x), cl(b, b + 3, x), cl(a - 3, b + 3, x)] + ([cl(a, b, x)] if b > a else []) + \
                    ([cl(seg[0], seg[1], x)] if seg else [])
            T_ = asr(clips)
            E, L, R, U = T_[:4]
            D = T_[4] if b > a else []
            I = T_[-1] if seg else []
            K = L + I + R
            o = {"id": r["id"], "loai": op, "E": " ".join(E), "ky_vong": " ".join(K), "wer_ky_vong": round(wer(K, E), 3),
                 "wer_chua_sua": round(wer(U, E), 3), "trai_con": round(co_mat(L, E), 3), "phai_con": round(co_mat(R, E), 3)}
            if seg:
                o.update(ncc_doan_cho=round(seg[2], 3), tu_cho_co_mat=round(co_mat(I, E), 3), doan_cho_s=[round(seg[0], 3), round(seg[1], 3)])
            if D:
                o["tu_bi_bo"] = " ".join(D)
            o["hong"] = bool(o["wer_ky_vong"] > 0.4 or o["wer_chua_sua"] + 0.05 < o["wer_ky_vong"] or (seg and seg[2] < 0.9))
            out.append(o)
        with open(RES, "a", encoding="utf-8") as f:
            for o in out:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        print(hf, len(out), sum(o.get("hong", False) for o in out), flush=True)


def ghi(mf: str) -> None:
    """Ghi ket qua vao manifest: meta.kiem_may; sua HONG / that co dau hieu -> meta.tam_loai = ly do (khong xoa).
    Them ket qua kiem pho bang mat (meta/kiem_pho.tsv: id, dung_nhan|nghi|sai, ly do) neu co."""
    res = {}
    for l in open(RES, encoding="utf-8"):
        o = json.loads(l); res[o["id"]] = o
    pho = {}
    pp = os.path.join(OUT, "kiem_pho.tsv")
    if os.path.exists(pp):
        for l in open(pp, encoding="utf-8"):
            if l.strip() and not l.startswith("#"):
                i, v, *ly = l.rstrip("\n").split("\t"); pho[i] = (v, " ".join(ly))
    recs = json.load(open(mf, encoding="utf-8"))
    n = {"co_kq": 0, "tam_loai": 0}
    for r in recs:
        m = r["meta"]
        m.pop("tam_loai", None)
        ly = []
        o = res.get(r["id"])
        if o:
            n["co_kq"] += 1
            m["kiem_may"] = {k: v for k, v in o.items() if k not in ("id",)}
            if o["loai"] != "that":
                # luat cuoi (sau khi xem mau 13/11): wer_ky_vong nhieu vi whisper ao giac / bo tu tren manh ngan -> chi de bao.
                # HONG khi (a) loi E y het ban chua sua (cho sua khong doi tu nao: xoa / chen trung khoang lang) hoac
                # (b) doan cho khong tim lai duoc trong ban goc (ncc < 0,9 -> vi tri nhan khong khop mau)
                o["hong_cu"] = o.get("hong")
                o["hong"] = bool(o["wer_chua_sua"] == 0 or o.get("ncc_doan_cho", 1.0) < 0.9)
                m["kiem_may"] = {k: v for k, v in o.items() if k not in ("id",)}
            if o.get("hong"):
                ly.append(f"kiem_may_asr: loi cua so sua y het ban chua sua (wer_chua_sua {o['wer_chua_sua']})" + (f", ncc doan cho {o.get('ncc_doan_cho')}" if "ncc_doan_cho" in o else ""))
            if o["loai"] == "that" and (o["ti_le_cua_so_nhac"] > 0.2 or (o["so_cum_giong_10pc"] >= 2 and o["ti_le_sim_duoi_0_6"] > 0.15)
                                        or o["so0_5ms"] > 0):
                ly.append(f"kiem_may_that: nhac {o['ti_le_cua_so_nhac']}, cum giong {o['so_cum_giong_10pc']}, sim<0,6 {o['ti_le_sim_duoi_0_6']}, so0>=5ms {o['so0_5ms']}")
        if m.get("kenh") == "app_zoom":   # tap con cong on ung dung: loai khoi hoc toi khi co nguoi kiem (dieu phoi 13/11)
            ly.insert(0, "chua_nghe_cong_on")
        if r["id"] in pho:
            m["kiem_pho"] = {"ket_luan": pho[r["id"]][0], "ly_do": pho[r["id"]][1]}
            if pho[r["id"]][0] in ("nghi", "sai"):
                ly.append(f"kiem_pho_{pho[r['id']][0]}: {pho[r['id']][1]}")
        if ly:
            m["tam_loai"] = "; ".join(ly); n["tam_loai"] += 1
    json.dump(recs, open(mf, "w", encoding="utf-8"), ensure_ascii=False)
    print(n)


def selftest() -> None:
    assert wer("a b c".split(), "a c".split()) == 1 / 3 and co_mat(["a", "a", "b"], ["a", "b"]) == 2 / 3
    assert chuan("Hello, World! It's 3") == ["hello", "world", "it's", "3"]
    x = np.random.default_rng(0).standard_normal(SR * 40).astype(np.float32) * 0.1
    assert cut_chat(x)["so0_5ms"] == 0
    print("kiem_may selftest dat")


if __name__ == "__main__":
    {"chay": chay, "ghi": ghi}.get(sys.argv[1], lambda *_: selftest())(*sys.argv[2:])
