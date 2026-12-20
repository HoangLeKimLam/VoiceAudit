# -*- coding: utf-8 -*-
"""h18: tinh khoang lang + 9 dac trung (ham cua h01) cho tep dai dev vi / en. Chi doc kho; ghi long.pkl o thu muc nay."""
import json, os, pickle, sys
import numpy as np, soundfile as sf
from multiprocessing import Pool
BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
H01 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "h01_khoang_lang")
sys.path.insert(0, BASE); sys.path.insert(0, H01)
from probe import pauses, pfeat, FN  # noqa: E402  (h01)
from v6.boundary import detect as D  # noqa: E402
OUT = os.path.dirname(os.path.abspath(__file__))


def one(job):
    i, w = job
    x, sr = sf.read(w, dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    P = pauses(x)
    durs = [e - s for s, e, _ in P]
    F = np.array([pfeat(x, s, e, m, durs) for s, e, m in P], np.float32) if P else np.zeros((0, len(FN)))
    return {"id": i, "P": P, "F": F, "dur": len(x) / 16000}


if __name__ == "__main__":
    meta, jobs = {}, []
    for s in ("p4_tepdai_dev_vi", "p4_tepdai_dev_en"):
        for e in json.load(open(os.path.join(BASE, "data_labels", "v6", s, "manifest.json"))):
            m = e["meta"]
            if m.get("lockbox"):
                continue
            w = os.path.normpath(os.path.join(D.V4, e["wav"]))
            js = [(t, c) for t, c in D.joints(m) if c in (1, 2)] if e["kind"] != "nguyen_ban" else []
            meta[e["id"]] = {"set": s, "kind": e["kind"], "lang": s[-2:], "source": str(m.get("source")), "host": m.get("host_file"),
                             "js": js, "real": e["kind"] == "nguyen_ban"}
            jobs.append((e["id"], w))
    with Pool(2) as p:
        res = list(p.imap(one, jobs, chunksize=4))
    pickle.dump({"meta": meta, "res": res}, open(os.path.join(OUT, "long.pkl"), "wb"))
    print("xong", len(res))
