# DiariZen (BUT-FIT large s80 md; CC BY-NC -> cong cu gan nhan noi bo) cho MOI ban ghi YouTube cua cao_vi_hoithoai (CONTEXT #277).
# Ra data/scrape/cao_vi_hoithoai_dz/xu_ly/<rid>.json = ban xu_ly goc, CHI thay "turns" (+ turn_src). Bo qua tep da co. shard k / n.
import json, os, sys, time, torch, soundfile as sf
from diarizen.pipelines.inference import DiariZenPipeline
R = "/data/work/longvnm/local/VoiceAudit_longvnm"; S = f"{R}/data/scrape/cao_vi_hoithoai"; D2 = f"{R}/data/scrape/cao_vi_hoithoai_dz"
k, n = 0, 1   # ban nguoc: lam tu cuoi danh sach (CONTEXT #277; cuda1 khi cuda0 bao hoa)
p = DiariZenPipeline.from_pretrained("BUT-FIT/diarizen-wavlm-large-s80-md")
for a in ("segmentation_batch_size", "embedding_batch_size"):
    if hasattr(p, a): setattr(p, a, 4)
if hasattr(p, "_segmentation"): p._segmentation.batch_size = 4
ids = sorted(f[:-5] for f in os.listdir(f"{S}/xu_ly") if f.endswith(".json") and not f.endswith(".that.json") and not f.startswith("dh_") and f != "smoke.json")
t0 = time.time()
for j, rid in enumerate(reversed(ids)):
    if j % n != k or os.path.exists(f"{D2}/xu_ly/{rid}.json"):
        continue
    X = json.load(open(f"{S}/xu_ly/{rid}.json", encoding="utf-8"))
    try:
        res = p(f"{R}/{X['wav']}", sess_name=rid)
        X["turns"] = [[f"SPK_{spk}", round(t.start, 3), round(t.end, 3)] for t, _, spk in res.itertracks(yield_label=True)]
        X["turn_src"] = "diarizen-wavlm-large-s80-md (BUT-FIT, CC BY-NC 4.0)"
        json.dump(X, open(f"{D2}/xu_ly/{rid}.json", "w", encoding="utf-8"), ensure_ascii=False)
        print(rid, f"{X['dur']:.0f}s am, {len(X['turns'])} luot, {len({t[0] for t in X['turns']})} nguoi, {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        print(rid, "LOI", repr(e)[:200], flush=True); torch.cuda.empty_cache()
print("HET shard", k, "VRAM", torch.cuda.max_memory_allocated() / 2**20)
