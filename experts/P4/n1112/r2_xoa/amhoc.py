# -*- coding: utf-8 -*-
"""r2_xoa B3: moi noi xoa nam o LANG hay o LOI? Va tran «am hoc» neu moi noi trong lang la vo hinh.
  ngucanh : muc nang luong quanh moi noi (+-60 ms) so muc loi cua tep (p90 RMS khung 20 ms) -> cache/n1112_r2_xoa/ngucanh.pkl
  cham <nen> : (thuoc Danh @ 0,5 %, cot ghep q02_zwx, cot xoa q03x0 = NEN)
      ty le bat theo nhom ngu canh; tran O1 / O3 CHI cho moc trong loi (moc trong lang giu nguyen diem nen)
python amhoc.py ngucanh | cham <nen>"""
import os, pickle, sys
import numpy as np
import soundfile as sf

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, BASE); os.chdir(BASE)
from experts.P4 import common as C  # noqa: E402
CD = os.path.join(C.P4, "cache", "n1112_r2_xoa"); os.makedirs(CD, exist_ok=True)
NHOM = ((-99, -35, "lặng sâu < −35 dB"), (-35, -20, "lặng −35…−20 dB"), (-20, -10, "yếu −20…−10 dB"), (-10, 99, "trong lời ≥ −10 dB"))


def ngucanh():
    it = C.items_nat(sets=C.NAT); out = {}
    for i, v in it.items():
        if v["cfg"] != "goc" or not v.get("wav"):
            continue
        xs = C.joints2(v["meta"])[1]
        if not xs:
            continue
        x, sr = sf.read(v["wav"], dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
        w = sr // 50; n = len(x) // w
        db = 10 * np.log10((x[:n * w].reshape(n, w) ** 2).mean(1) + 1e-10); ref = np.percentile(db, 90)
        for j in xs:
            k = int(j * 50); out[(i, round(float(j), 4))] = float(db[max(0, k - 3):k + 3].max() - ref)
    pickle.dump(out, open(os.path.join(CD, "ngucanh.pkl"), "wb")); print("ngucanh:", len(out), "moc")


def nhom(d):
    return next(t for a, b, t in NHOM if a <= d < b)


def cham(nen):
    import importlib.util
    from v6.natural import req_check as RC
    M10 = "/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/n1111/m10_tran/m10.py"
    sp = importlib.util.spec_from_file_location("m10", M10); m10 = importlib.util.module_from_spec(sp); sp.loader.exec_module(m10)
    NC = pickle.load(open(os.path.join(CD, "ngucanh.pkl"), "rb"))
    D = m10.dg.Danh(); c = D.ctx
    g = pickle.load(open(os.path.join(C.OOF_DIR, f"q02_zwx_{nen}.pkl"), "rb")); x0 = pickle.load(open(os.path.join(C.OOF_DIR, f"q03x0_{nen}.pkl"), "rb"))
    cand = {}
    for i in c.ids:
        if i in g:
            P = np.asarray(g[i], np.float32)[:, :2].copy()
            if i in x0:
                n = min(len(P), len(x0[i])); P[:n, 1] = np.asarray(x0[i], np.float32)[:n, 1]
            cand[i] = P
    J = {i: m10.jts(c.items[i]["meta"]) for i in c.ids}

    def bat(tag):
        recs = c.records(0.005, 0.005, 0.0025, 0.0, fspl=0.0, snap=False, typed=False)
        for lg, st in (("vi", "v6natvi"), ("en", "v6naten")):
            cnt = {t: [0, 0] for *_, t in NHOM}
            for r in recs:
                if r["set"] != st or (lg == "vi" and D.src[r["id"]] == "vss") or RC.constraint_reasons(r) is not None:
                    continue
                rows = RC.live_rows(r)
                for e in (r.get("_m") or {}).get("edits", []):
                    if RC.is_segment(e) and RC.edit_type(e) == "xoa":
                        k = NC.get((r["id"], round(float(e["joint"]), 4)))
                        if k is None:
                            continue
                        t = nhom(k); cnt[t][1] += 1
                        cnt[t][0] += any(RC.edge_ok(e, x, "xoa") for x in rows if RC.is_segment(x) and RC.row_type(x) == "xoa")
            tot = sum(v[1] for v in cnt.values())
            print(f"| {nen} | {tag} | {lg} | " + " | ".join(f"{v[0]}/{v[1]} = {v[0] / max(v[1], 1):.2f} ({v[1] / max(tot, 1):.0%})" for v in cnt.values()) + " |", flush=True)

    def chay(tag, cd):
        D.dat(cd); r = m10.do2(D, 0.005); v, e = r["vi"], r["en"]
        print(f"| {nen} | {tag} | 7b vi {v['7b']:.3f} ({v['7bR']:.2f}/{v['7bP']:.2f}) | 7b en {e['7b']:.3f} | R10 xoá vi / en {v['r10x']:.3f} / {e['r10x']:.3f} | vu oan vi {v['fa']} |", flush=True)
        bat(tag)

    chay("NỀN", cand)
    for tran in (-10, -20, -35):                                        # moc «nhin thay duoc» = ngu canh >= tran dB
        for mode in ("O1", "O3"):
            out = {}
            for i, P in cand.items():
                N = P.copy(); xs = [t for t in J[i][1] if NC.get((i, round(float(t), 4)), -99) >= tran]
                if mode == "O1":                                        # verify hoan hao tren ung vien co san, CHI moc nhin thay; giu duoi tep that
                    for idx, pk in m10.blobs(P[:, 1], 1)[0]:
                        if xs and np.min(np.abs(np.array(xs) - (pk + 0.5) * m10.DT)) <= m10.TOL[1]:
                            N[idx, 1] = 0.999
                else:                                                   # de cu + verify hoan hao tai MOI moc nhin thay
                    for t in xs:
                        N[min(len(N) - 1, int(t / m10.DT)), 1] = 0.999
                out[i] = N
            chay(f"{mode} chỉ mốc ≥ {tran} dB (giữ đuôi tệp thật)", out)


if __name__ == "__main__":
    ngucanh() if sys.argv[1] == "ngucanh" else cham(sys.argv[2])
