# TON1 mo ta (KHONG dat truoc, KHONG chon): bat theo loai vach goc / do troi; tep that dung dau z
import sys, collections, numpy as np
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm/experts/P4/n1206/ton1"); import ton1 as T
S = T.nap("s"); sim = T.nap("sim_s"); th, zt = T.nguong(S)
def lop(vs):
    if any(abs(f / 50 - round(f / 50)) * 50 <= 1.0 and f <= 1000 for f, _ in vs): return "ho 50 Hz"
    if any(f <= 1000 for f, _ in vs): return "khac <=1 kHz"
    return "chi > 1 kHz"
def tro(vs):
    m = max(M for _, M in vs); return "<15 dB" if m < 15 else "15-25 dB" if m < 25 else ">=25 dB"
print(f"nguong {th:.3f}")
for ten, fn in (("loai vach goc", lop), ("do troi max goc", tro)):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in sim:
        k = fn(S[r["id"]]["vach"]); g[k][r["loai"]].append(T.zmax(r) if r["loai"] == "doi" else T.zmax(r, r["moc"] - .5, r["moc"] + .5))
    print(f"\n| {ten} | tep | noi_thang bat | crossfade bat | ky bat | doi vuot | z noi_thang p50 |\n|---|---|---|---|---|---|---|")
    for k, v in sorted(g.items()):
        print(f"| {k} | {len(v['doi'])} | " + " | ".join(f"{np.mean(np.array(v[x]) >= th):.1%}" for x in ("noi_thang", "crossfade", "ky", "doi")) + f" | {np.median(v['noi_thang']):.2f} |")
R = sorted(((T.zmax(r), i, r["src"], [round(f, 1) for f, _ in r["vach"]]) for i, r in S.items() if r["real"] and r["set"] == "v6natvi"), reverse=True)[:8]
print("\nTep that vi z max cao nhat:"); [print(f"  {z:.2f} {i} {s} {v}") for z, i, s, v in R]
z1 = np.array([T.zmax(r) for r in S.values() if r["real"] and r["set"] == "v6natvi" and r["vach"]])
print(f"\nz max tep that vi CO vach: n {len(z1)}, p50 {np.median(z1):.2f}, p90 {np.quantile(z1, .9):.2f}, p99 {np.quantile(z1, .99):.2f}")
