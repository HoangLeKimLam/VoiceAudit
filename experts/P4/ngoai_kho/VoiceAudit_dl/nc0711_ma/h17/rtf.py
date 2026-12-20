import importlib.util, time, io, sys, numpy as np, soundfile as sf, pyarrow.parquet as pq
K = "/data/work/longvnm/local/VoiceAudit_longvnm"
spec = importlib.util.spec_from_file_location("tk", K + "/experts/P4/trich_khung.py"); tk = importlib.util.module_from_spec(spec); spec.loader.exec_module(tk)
t0 = time.time(); P, D = tk.nap_he_thong(2); print("load", time.time() - t0, flush=True)
t = pq.read_table(K + "/data/real_pilot/vietmed/data/test-00000-of-00001.parquet").slice(0, 3).to_pylist()
for r in t:
    y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32"); print(sr, len(y) / sr)
    t1 = time.time(); z, pb = tk.cham(P, y); dt = time.time() - t1
    print("rtf", dt / (len(y) / sr), pb.shape, pb.max(0))
