# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: KIEM MAY thay nghe tay (KHONG phai nghe tay nguoi). Chay qua hang doi GPU (<= 2000 MiB).
Moi tep SUA trong cac manifest:
  ASR (CTC wav2vec2 vi) quanh cho sua cua tep sua va doan tuong ung cua wav host (3 s truoc / sau; doan dan +-0,3 s; moi xoa +-1 s):
   - ghep: tu cua cum cho (ASR doan cho trong host) co mat trong cua so (recall ky tu >= 0,5); ASR 3 s truoc / sau cho sua cua tep sua
     giong ASR doan host tuong ung (ty le giong ky tu >= 0,8) = loi ngoai vung sua khong doi;
   - xoa: tu cua luot bi xoa (ASR doan xoa trong host) KHONG con trong +-1 s quanh moi noi (recall < 0,5 hoac thap hon host >= 0,5); 3 s truoc / sau khong doi.
  Nguoi noi (ghep): ECAPA cua doan da dan so voi giong nguoi cho B va nguoi nhan A, moi giong lay tu loi CUA HO o CHO KHAC trong khuc
   (bo +-0,5 s quanh doan cho / cho dan, toi da 8 s): dat khi cos(doan, B) > cos(doan, A).
Moi tep THAT: so nguoi, ty le noi chong (tu host), ty le nhac va vet cat con lai (bo loc C1-C8 he thong chay tren wav khuc).
Ra data/scrape/cao_vi_hoithoai/meta/kiem_may.jsonl (moi ban ghi 1 dong, `dat` + `ly_do`).
  python -X utf8 -B experts/P4/cao_1113/cao_vi_hoithoai/kiem_may.py <manifest.json> [manifest ...]"""
import difflib
import json
import os
import sys

import numpy as np
import soundfile as sf
import torch

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
S = __import__("os").environ.get("CVH_S", f"{R}/data/scrape/cao_vi_hoithoai")   # CONTEXT #277: CVH_S = goc khac (vd cao_vi_hoithoai_dz)
SR = 16000
sys.path.insert(0, f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/pydeps")
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_dl/he_thong_p2")   # v6.scrape (bo loc C1-C8), chi doc


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio() if (a or b) else 1.0


def recall_tu(ref: str, hyp: str) -> float:
    """ty le KY TU (bo dau cach) cua ref tim thay theo thu tu trong hyp — CTC hay dinh / tach tu va sai dau nen so tu qua chat."""
    r, h = ref.replace(" ", ""), hyp.replace(" ", "")
    if not r:
        return 1.0
    m = difflib.SequenceMatcher(None, r, h)
    return sum(b.size for b in m.get_matching_blocks()) / len(r)


class May:
    def __init__(self, dev):
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        from speechbrain.inference.speaker import EncoderClassifier
        import glob
        n = "nguyenvulebinh/wav2vec2-base-vietnamese-250h"
        self.dev = dev
        self.proc = Wav2Vec2Processor.from_pretrained(n)
        self.asr_m = Wav2Vec2ForCTC.from_pretrained(n).eval().to(dev)
        p = glob.glob("/data/work/longvnm/local/VoiceAudit_dl/.cache/hf/hub/models--speechbrain--spkrec-ecapa-voxceleb/snapshots/*/")[0]
        self.ecapa = EncoderClassifier.from_hparams(source=p, savedir=f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/sb_ecapa", run_opts={"device": dev})

    def asr(self, x):
        if len(x) < SR // 10:
            return ""
        with torch.no_grad():
            ids = self.asr_m(self.proc(x, sampling_rate=SR, return_tensors="pt").input_values.to(self.dev)).logits.argmax(-1)[0].cpu()
        return self.proc.decode(ids).strip()

    def emb(self, x):
        with torch.no_grad():
            e = self.ecapa.encode_batch(torch.from_numpy(x[None].astype(np.float32)).to(self.dev))[0, 0].cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)


def cat(x, a, b):
    return x[max(0, int(a * SR)):max(0, int(b * SR))]


def giong_cua(x, h, spk, tranh, max_s=8.0):
    """loi cua nguoi spk o cac tu khac, bo cac tu cham vao khoang tranh (a, b), gan tranh nhat truoc, toi da max_s giay."""
    ws = [w for w, s in zip(h["words"], h["word_spk"]) if s == spk and (w[2] < tranh[0] - 0.5 or w[1] > tranh[1] + 0.5)]
    ws.sort(key=lambda w: min(abs(w[1] - tranh[0]), abs(w[2] - tranh[1])))
    out, tot = [], 0.0
    for w in ws:
        if tot >= max_s:
            break
        out.append(cat(x, w[1] - 0.02, w[2] + 0.02))
        tot += w[2] - w[1] + 0.04
    return np.concatenate(out) if out else np.zeros(0, np.float32), tot


def kiem_sua(m: May, r, h, x, y):
    e = r["meta"]["edits"][0]
    out = {"id": r["id"], "op": e["op"]}
    if e["op"] == "xoa_loi":
        j, d = e["joint"], e["deleted_s"]
        xoa = m.asr(cat(x, j, j + d))
        t_e = m.asr(cat(y, j - 1.0, j + 1.0))                  # quanh moi noi cua tep sua
        t_g = m.asr(cat(x, j - 1.0, j + d + 1.0))              # cung cho trong host (con luot)
        out.update(asr_sua=t_e, asr_luot_xoa=xoa, recall_xoa_sua=round(recall_tu(xoa, t_e), 3), recall_xoa_goc=round(recall_tu(xoa, t_g), 3))
        out["truoc"] = round(sim(m.asr(cat(y, j - 3, j - 0.05)), m.asr(cat(x, j - 3, j - 0.05))), 3)
        out["sau"] = round(sim(m.asr(cat(y, j + 0.05, j + 3)), m.asr(cat(x, j + d + 0.05, j + d + 3))), 3)
        ly = []
        if xoa and out["recall_xoa_sua"] >= 0.5 and out["recall_xoa_sua"] > out["recall_xoa_goc"] - 0.5:
            ly.append("luot_xoa_con_nghe_thay")
        if not xoa:
            ly.append("asr_luot_xoa_rong")
    else:
        st, en = e["start"], e["end"]
        a, rep = st, e.get("replaced_s", 0.0)
        c, d = e["donor_start"], e["donor_end"]
        t_e = m.asr(cat(y, st - 0.3, en + 0.3))                # doan da dan (+-0,3 s): CTC tren cua so dai lam roi tu ngan
        cho = m.asr(cat(x, c, d))
        out.update(asr_sua=t_e, asr_cho=cho, recall_tu_cho=round(recall_tu(cho, t_e), 3))
        out["truoc"] = round(sim(m.asr(cat(y, st - 3, st - 0.05)), m.asr(cat(x, a - 3, a - 0.05))), 3)
        out["sau"] = round(sim(m.asr(cat(y, en + 0.05, en + 3)), m.asr(cat(x, a + rep + 0.05, a + rep + 3))), 3)
        seg = cat(y, st, en)
        gB, tB = giong_cua(x, h, e["donor_spk"], (c, d))
        gA, tA = giong_cua(x, h, e["target_spk"], (a, a + rep))
        if len(seg) >= int(0.4 * SR) and tB >= 1.0 and tA >= 1.0:
            es = m.emb(seg)
            out.update(cos_B=round(float(es @ m.emb(gB)), 3), cos_A=round(float(es @ m.emb(gA)), 3))
        ly = []
        if cho and out["recall_tu_cho"] < 0.5:
            ly.append("tu_cho_khong_thay_trong_cua_so")
        if "cos_B" in out and out["cos_B"] <= out["cos_A"]:
            ly.append("doan_dan_giong_nguoi_nhan_hon_nguoi_cho")
        if "cos_B" not in out:
            out["nguoi"] = "khong_du_loi_de_do"
    if out["truoc"] < 0.8 or out["sau"] < 0.8:
        ly.append(f"loi_ngoai_vung_sua_doi(truoc {out['truoc']}, sau {out['sau']})")
    out["dat"] = not ly
    out["ly_do"] = ly
    return out


def kiem_that(r, h, w):
    from v6.scrape import filter as FL
    from v6.scrape import frames as FR
    acc = FR.FrameAccumulator(use_vad=True, keep_windows=False)
    for blk in FL.decode_blocks(w):
        acc.feed(blk)
    F = acc.finish()
    speech, nf = FR.speech_mask(F)
    cuts = FR.detect_cuts(F, speech, edge_s=1.0)
    mus = FR.music_mask(F, speech)
    out = {"id": r["id"], "op": "that", "so_nguoi_noi": h["so_nguoi_noi"], "ti_le_noi_chong": h["ti_le_noi_chong"],
           "ti_le_nhac": round(float(mus.mean()), 4), "vet_cat": [{"t": round(float(c["t"]), 2), "loai": c["type"]} for c in cuts]}
    ly = []
    if out["vet_cat"]:
        ly.append(f"con_{len(cuts)}_vet_cat")
    if out["ti_le_nhac"] > 0.05:
        ly.append(f"nhac_{out['ti_le_nhac']}")
    out["dat"], out["ly_do"] = not ly, ly
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(2000 / (torch.cuda.get_device_properties(0).total_memory / 2 ** 20))
    m = May(dev)
    hosts = {h["file"]: h for h in map(json.loads, open(f"{S}/hosts.jsonl", encoding="utf-8"))}
    out = f"{S}/meta/kiem_may.jsonl"
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if os.path.exists(out) else set()
    for mf in sys.argv[1:]:
        for r in json.load(open(mf, encoding="utf-8")):
            if r["id"] in done:
                continue
            h = hosts[r["meta"]["host_file"]]
            w = f"{S}/{h['source']}/{h['file']}.wav"
            if r["meta"]["edits"]:
                x, _ = sf.read(w, dtype="float32")
                y, _ = sf.read(os.path.normpath(os.path.join(R, "data_labels/realistic_v4", r["wav"])), dtype="float32")
                res = kiem_sua(m, r, h, x, y)
            else:
                res = kiem_that(r, h, w)
            res["bo"] = os.path.basename(os.path.dirname(mf))
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
            print(res["id"], res["dat"], res["ly_do"], flush=True)
    if dev == "cuda":
        print(f"VRAM dinh alloc {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
