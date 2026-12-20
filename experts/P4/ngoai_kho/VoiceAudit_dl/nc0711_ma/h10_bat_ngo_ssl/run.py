# Thăm dò h10 trên p4_xoakhop_mophong: mối nối (tệp sửa) vs CÙNG vị trí trên tệp gốc (host nguyen_ban, cùng ngữ cảnh trái).
# Một lượt che / cửa 3 s: khối 10 khung chứa điểm được che, các khối khác xen kẽ (≈ 50 % che như tiền huấn luyện).
import sys, json, time, random, numpy as np, soundfile as sf, torch
from transformers import Wav2Vec2ForPreTraining
torch.set_num_threads(2)
R = "/data/work/longvnm/local/VoiceAudit_longvnm/data_labels/"
M = Wav2Vec2ForPreTraining.from_pretrained("facebook/wav2vec2-xls-r-300m").eval()
TEMP, BLK, HALF = M.config.contrastive_logits_temperature, 10, 1.5


@torch.no_grad()
def score(path, t):
    x, sr = sf.read(path); x = x if x.ndim == 1 else x.mean(1)
    w0 = max(0.0, t - HALF); x = x[int(w0 * sr): int((t + HALF) * sr)]
    x = (x - x.mean()) / (x.std() + 1e-7)
    T = M.wav2vec2._get_feat_extract_output_lengths(torch.tensor(len(x))).item()
    p = min(T - 1, round((t - w0) / 0.02))
    m = ((np.arange(T) - (p - BLK // 2)) // BLK) % 2 == 0          # khối [p-5, p+5) bị che
    o = M(torch.tensor(x, dtype=torch.float32)[None], mask_time_indices=torch.tensor(m)[None])
    P = torch.nn.functional.normalize(o.projected_states[0], dim=-1)
    Q = torch.nn.functional.normalize(o.projected_quantized_states[0], dim=-1)
    lg = P @ Q.T / TEMP
    lg = lg.masked_fill((Q @ Q.T > 1 - 1e-6) & ~torch.eye(T, dtype=torch.bool), -1e9)   # neg_is_pos
    s = (torch.logsumexp(lg, 1) - lg.diag()).numpy(); c = (lg.diag() * TEMP).numpy()
    blk = (np.arange(T) - (p - BLK // 2)) // BLK
    me = [s[(blk == b) & m].mean() for b in np.unique(blk[m])]       # trung bình mỗi khối che
    b0 = (p - (p - BLK // 2)) // BLK
    ss = s[(blk == b0) & m]; others = [v for b, v in zip(np.unique(blk[m]), me) if b != b0]
    return dict(s_mean=float(ss.mean()), s_max=float(ss.max()), cos=float(c[(blk == b0) & m].mean()),
                z=float((ss.mean() - np.median(others)) / (np.std(others) + 1e-6)) if len(others) > 2 else 0.0,
                rank=float(np.mean(np.array(others) < ss.mean())) if others else 0.5)


def main():
    man = json.load(open(R + "v6/p4_xoakhop_mophong/manifest.json"))
    host = {e["id"]: e for s in ("natvi", "naten") for e in json.load(open(R + f"v6/{s}/manifest.json"))}
    random.seed(0)
    plan = []
    for kind, lang, n in (("xoa_loi", "vi", 20), ("xoa_loi", "en", 20), ("ghep_chen", "vi", 8), ("ghep_chen", "en", 7)):
        es = [e for e in man if e["kind"] == kind and e["meta"]["lang"] == lang]
        for e in random.sample(es, n):
            h = host[e["meta"]["host_file"]]; assert not h["meta"].get("lockbox") and not e["meta"].get("lockbox")
            ed = e["meta"]["edits"][0]; hw = R + "realistic_v4/" + h["wav"]; ew = R + "realistic_v4/" + e["wav"]
            if kind == "xoa_loi":
                plan.append([(e["id"], kind, lang, "seam", ew, ed["joint"]), (e["id"], kind, lang, "host", hw, ed["joint"])])
            else:
                plan.append([(e["id"], kind, lang, "seam_a", ew, ed["start"]), (e["id"], kind, lang, "seam_b", ew, ed["end"]),
                         (e["id"], kind, lang, "host", hw, ed["start"])])
    random.shuffle(plan); plan = [r for g in plan for r in g]
    out = open(sys.argv[1], "w"); t0 = time.time()
    for i, (eid, kind, lang, role, w, t) in enumerate(plan):
        r = dict(id=eid, kind=kind, lang=lang, role=role, t=t, hid=w.rsplit("/", 1)[1][:-4], **score(w, t))
        out.write(json.dumps(r) + "\n"); out.flush()
        if i % 10 == 0: print(i, len(plan), round(time.time() - t0), flush=True)
        if time.time() - t0 > 560: print("het gio", i); break


main()
