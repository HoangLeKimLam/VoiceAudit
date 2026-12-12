# -*- coding: utf-8 -*-
"""05/12: GIAI PHAU moi xoa vi (khong VSS, tep khong ra 04) — moi BAT duoc vs SOT khac nhau o dau? Theo thuoc tinh ghi trong nhan (khong dung de dat luat,
chi de chon huong): loai, nguon, lam muot (fade_ms), so tu bi xoa, SNR tep (k1), muc nang luong tai moi (moi nam trong lang hay giua tieng).
Bat = co dong xoa trung moi (seg_match) o thuoc mac dinh ghep_thu, goi p4_ghep_xoa_v1 nhan 01/12."""
import collections, os, sys
import numpy as np, soundfile as sf
K = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, K)
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
from experts.P4 import common as C
b = "gt_p4_ghep_xoa_v1_0412nm"; ctx = F9.Ctx9(b, b, "h2", F.NAT_SETS); R = ctx.cham(ctx.records(0.005, 0.005, 0.0025, 0.0)); items = C.items_nat()
rows = []
for r in R:
    if r["set"] != "v6natvi" or r["final"] == "04":
        continue
    m = r["_m"]; xs = [x for x in (r["rows"] or []) if RC.row_type(x) == "xoa" and RC.is_segment(x)]
    ed = [e for e in (m.get("edits") or []) if RC.is_segment(e) and RC.edit_type(e) == "xoa"]
    if not ed:
        continue
    w = items[r["id"]].get("wav"); x, sr = sf.read(w, dtype="float32"); e10 = lambda a: 10 * np.log10(np.mean(a ** 2) + 1e-10)  # noqa: E731
    fr = np.array([e10(x[i:i + 400]) for i in range(0, len(x) - 400, 160)]); sp = np.quantile(fr, 0.9)
    snr = ((m.get("k1") or {}).get("kenh") or [{}])[0].get("snr_db")
    for e in ed:
        j = RC.joint_of(e); f = int(j / 0.01); loc = fr[max(0, f - 3):f + 4].mean() - sp if len(fr) else np.nan
        rows.append(dict(kind=r["kind"], src=str(m.get("source")), fade=float(e.get("fade_ms") or 0), nw=int(e.get("n_words") or 0), snr=snr, loc=float(loc),
                         hit=any(RC.seg_match(e, x_, "xoa") for x_ in xs), ky="ky" in r["kind"]))
print(len(rows), "moi; bat", sum(r["hit"] for r in rows))
def bang(ten, khoa, loc=lambda r: True):
    g = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        if loc(r):
            k = khoa(r); g[k][0] += r["hit"]; g[k][1] += 1
    print(f"-- {ten}: " + " | ".join(f"{k}: {a}/{n} = {a/n:.2f}" for k, (a, n) in sorted(g.items(), key=lambda x: str(x[0]))))
nk = lambda r: not r["ky"]  # noqa: E731
bang("loai", lambda r: r["kind"]); bang("nguon (khong ky)", lambda r: r["src"], nk); bang("fade_ms (khong ky)", lambda r: r["fade"], nk)
bang("so tu xoa (khong ky)", lambda r: min(r["nw"], 4), nk)
bang("SNR tep k1 (khong ky)", lambda r: "khong do" if r["snr"] is None else "<5" if r["snr"] < 5 else "5-15" if r["snr"] < 15 else ">=15", nk)
bang("nang luong tai moi so p90 tep (khong ky)", lambda r: "lang (< -25 dB)" if r["loc"] < -25 else "vua (-25..-10)" if r["loc"] < -10 else "giua tieng (>= -10)", nk)
bang("nang luong tai moi (ky)", lambda r: "lang (< -25 dB)" if r["loc"] < -25 else "vua (-25..-10)" if r["loc"] < -10 else "giua tieng (>= -10)", lambda r: r["ky"])
