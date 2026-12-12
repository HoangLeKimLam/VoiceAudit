# -*- coding: utf-8 -*-
"""11/12 SC cong 2 + 4 (CONTEXT #589a): score.py 1.2 (moi) vs score_v11.py (1.1) cua goi p4_ghep_xoa_v1, che do 1.1 da do (bo = ("mep", "w6_1")), fold 5.
Moi lenh = MOT tien trinh lanh (nap mo hinh trong lan cham dau): RSS dinh do nhu do_rtf.py (luong lay mau /proc/self/statm 10 ms + ru_maxrss).
  chay --ban moi|v11 --ds vi|en|ngan --out P   vi = tep 302 s p4ddv_that_yt_Ndzg_k4nRVQ_l00, en = do_rtf.tep_dai("en"), ngan = do_rtf.ds_ngan(10) (10 vi + 10 en)
  so --a P_v11 --b P_moi                       cong 2: cot ghep trung bit; cot xoa trung bit o tep khong co luoi cong, con lai = luoi.mulcqg(cot xoa 1.1)"""
import argparse, importlib.util, os, pickle, resource, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts/P4/n1205/rtf"))
GOI = os.path.join(KHO, "experts/P4/p4_ghep_xoa_v1"); GB = 1024 ** 3


def chay(a):
    import do_rtf as DR                                   # chi lay Ram (luong RSS), tep_dai, ds_ngan; khong goi nap()
    import torch
    from experts.P4 import common as C
    torch.set_num_threads(4)
    sp = importlib.util.spec_from_file_location("sc_" + a.ban, os.path.join(GOI, "score.py" if a.ban == "moi" else "score_v11.py"))
    SC = importlib.util.module_from_spec(sp); sp.loader.exec_module(SC)
    if a.ds == "ngan":
        D = [(i, lg, w, fu) for i, lg, w, fu in DR.ds_ngan(10)]
    else:
        bo, i, w = DR.tep_dai(a.ds); D = [(i, a.ds, w, pickle.load(open(os.path.join(C.OOF_DIR, f"fuse1_{bo}.pkl"), "rb"))[i])]
    D = D[:int(os.environ.get("SS_N", 99))]                 # thu khoi
    out = {"ban": a.ban, "ds": a.ds, "tep": {}}; r0 = DR.R_.rss(); DR.R_.lab = "chay"
    for k, (i, lg, w, fu) in enumerate(D):
        x = SC.S.doc_wav(w); am = SC.S.n_frames(len(x)) * SC.DT; ti = {}; t0 = time.perf_counter()
        r = SC.score_file(x, {"fuse1": fu, "lang": lg}, 5, "cpu", trung_gian=ti, bo=("mep", "w6_1")); wall = time.perf_counter() - t0
        G = ti["giay"]; tg = sum(G.values())
        out["tep"][i] = {"lang": lg, "am_s": am, "ghep": r["ghep"], "xoa": r["xoa"], "verify1": ti["verify1"], "ghep_bg": ti["ghep_bg"],
                         "luoi": ti.get("luoi"), "luoi_dem": ti.get("luoi_dem"), "giay": G, "wall_s": wall, "rss_dinh_gb": DR.R_.pk.get("chay", 0) / GB}
        print(f"{a.ban} {i} {lg} {am:.1f} s: tuong (gom nap neu tep dau) {wall:.0f} s; cham (khong nap) {tg:.1f} s RTF {tg / am:.3f}; "
              + ", ".join(f"{k_} {v:.1f}" for k_, v in G.items()) + f"; luoi {ti.get('luoi_dem')}; RSS dinh den nay {DR.R_.pk.get('chay', 0) / GB:.2f} GB; "
              f"loadavg {os.getloadavg()[0]:.0f}", flush=True)
    out["rss_vao_gb"] = r0 / GB; out["rss_dinh_gb"] = DR.R_.pk.get("chay", 0) / GB; out["ru_maxrss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GB
    pickle.dump(out, open(a.out, "wb"))
    print(f"{a.ban} {a.ds}: RSS dinh {out['rss_dinh_gb']:.2f} GB (lay mau), ru_maxrss {out['ru_maxrss_gb']:.2f} GB -> {a.out}", flush=True)


def so(a):
    sp = importlib.util.spec_from_file_location("sc_luoi", os.path.join(GOI, "luoi.py")); LU = importlib.util.module_from_spec(sp); sp.loader.exec_module(LU)
    sys.path.insert(0, os.path.join(KHO, "experts/P4/h6i8_v1")); import _p4 as P
    A, B = (pickle.load(open(p, "rb")) for p in (a.a, a.b)); loi = 0
    for i, ra in A["tep"].items():
        rb = B["tep"][i]; g = bool((ra["ghep"] == rb["ghep"]).all()) and bool((ra["ghep_bg"] == rb["ghep_bg"]).all()) and bool((ra["verify1"] == rb["verify1"]).all())
        cong = (rb["luoi_dem"] or {}).get("cong", 0)
        if rb["lang"] == "vi":
            D = P.dinh_x(rb["verify1"]); m = min(len(ra["xoa"]), len(rb["ghep_bg"]))
            ky = np.zeros_like(ra["xoa"]); c1 = LU.mulcqg(ra["xoa"][:len(rb["verify1"])], D, rb["luoi"], ra["ghep_bg"], 5)
            ky[:] = ra["xoa"]; ky[:len(c1)] = np.asarray(c1, np.float32).astype(np.float16).astype(np.float32)
        else:
            ky = ra["xoa"]
        x_bit = bool((ra["xoa"] == rb["xoa"]).all()); x_ky = bool((ky == rb["xoa"]).all()); ok = g and x_ky and (x_bit or cong > 0)
        loi += not ok
        print(f"{i} {rb['lang']}: ghep/ghep_bg/verify1 trung bit {g}; luoi cong {cong}; xoa trung bit 1.1 {x_bit}; xoa == mulcqg(xoa 1.1) {x_ky}; "
              f"max|Δ xoa| {float(np.abs(ra['xoa'] - rb['xoa']).max()):.4f} -> {'DAT' if ok else 'LOI'}", flush=True)
    print(f"cong 2 ({len(A['tep'])} tep): {'QUA' if loi == 0 else f'TRUOT ({loi} tep)'}; RSS dinh v11 {A['rss_dinh_gb']:.2f} / moi {B['rss_dinh_gb']:.2f} GB", flush=True)
    sys.exit(0 if loi == 0 else 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--ban"); ap.add_argument("--ds"); ap.add_argument("--out")
    ap.add_argument("--a"); ap.add_argument("--b"); a = ap.parse_args(); {"chay": chay, "so": so}[a.cmd](a)
