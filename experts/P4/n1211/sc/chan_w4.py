# -*- coding: utf-8 -*-
"""SC W45: phan ra lech cot 0 vi goi vs wgfbg0 theo thanh vien tai tung dinh (tep natvi, fold tep). CHAY TRONG CAY. python chan_w4.py <id> [...]
Natvi (wgfbg0): thanh_vien.gop(nen vft4vh_kh, [wh, zf, w2b], g 0) — thanh vien OOF tai hang bang ung vien (ung.pkl, khop +-2 khung), whisper fp32.
Goi: tr3 (tv_a1 int8 TB 3 seed + tv_zf TB 3 seed, khung dinh int8) + cot0_moi (bg LoRA doan giua dinh). In z tung thanh vien hai phia."""
import importlib.util, os, pickle, sys
import numpy as np
G = "/data/work/longvnm/local/VoiceAudit_longvnm"; CAY = os.getcwd(); sys.path.insert(0, CAY)
sp = importlib.util.spec_from_file_location("goi_score", os.path.join(G, "experts/P4/p4_ghep_xoa_v1/score.py")); SC = importlib.util.module_from_spec(sp); sp.loader.exec_module(SC)
from experts.P4 import common as C  # noqa: E402
sys.path.insert(0, os.path.join(CAY, "experts/P4/n1116/ket_hop")); import kh as K  # noqa: E402
from experts.P4.n1111.q06_rtf import thanh_vien as TV  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(1)
oof = lambda n: pickle.load(open(os.path.join(CAY, "experts/P4/oof", f"{n}.pkl"), "rb"))  # noqa: E731
items, fu = C.items_nat(), C.fuse1(); w4, g1 = oof("wgfbg0_vft4v"), oof("fbg_vft4v")
tab = pickle.load(open(os.path.join(TV.A1.CD, "ung.pkl"), "rb")); key = {(i, int(t)): k for k, (i, t) in enumerate(zip(tab["id"], tab["t"]))}
M = {n: TV.nap_mem(n) for n in ("wh", "whq", "zf")}; M["w2b"] = np.load(os.path.join(K.FBCD, "oof_ft_bg.npy"))[: len(tab["id"])]
for i in sys.argv[1:]:
    it = items[i]; f = it["fold"]; F2 = pickle.load(open(os.path.join(G, ".tmp_v6", "cache", f"boundary_oof_ft2_f{f}.pkl"), "rb"))
    tg = {}; SC.score_file(it["wav"], {"fuse1": fu[i], "lang": "vi", "ft2": F2[i], "z": C.frames(i)}, f, trung_gian=tg, bo=("mep", "w6", "luoi", "g6"))
    v0, c3, cb = tg["verify0"], tg["ghep_tr3"], tg["ghep_bg"]; W = np.asarray(w4[i], np.float32)[:, 0]; B = np.asarray(g1[i], np.float32)[:, 0]
    R = SC.nap(f); x = SC.S.doc_wav(it["wav"]); hs = R["Mg"]["hs"]["tv"][f]
    print(f"== {i} fold {f}: max|Δ| goi vs wgfbg0 {np.abs(cb[:len(W)] - W[:len(cb)]).max():.4f}")
    for t in SC.P.dinh(v0):
        t = int(t)
        if t >= len(W) or abs(cb[t] - W[t]) < 0.01:
            continue
        k = next((key[(i, t + d)] for d in (0, 1, -1, 2, -2) if (i, t + d) in key), None)
        wh, zf = SC.S.tv_a1(R["Mg"], x, [t]).mean(0)[0], SC.S.tv_zf(R["Mg"], x, [t]).mean(0)[0]; bg = SC.W2B.logit_lora(R["w2b"], x, [t], R["d"]["bg"], SC.BG)[0]
        zp = (SC.S.zs(wh, [hs["sv"], *hs["wh"]]), SC.S.zs(zf, [hs["sv"], *hs["zf"]]), SC.S.zs(bg, R["bg"]["vi"]))
        s = f"  t {t} v0 {v0[t]:.4f} OOF fbg {B[t]:.4f} | tr3 goi {c3[t]:.4f} bg goi {cb[t]:.4f} vs wgfbg0 {W[t]:.4f} | goi wh {wh:.3f} zf {zf:.3f} bg {bg:.3f} (z*0,5: {0.5 * zp[0]:.2f} {0.5 * zp[1]:.2f} {0.5 * zp[2]:.2f})"
        if k is not None:
            s += f" | bang k {k} t {tab['t'][k]} wh {M['wh'][k]:.3f} whq {M['whq'][k]:.3f} zf {M['zf'][k]:.3f} w2b {M['w2b'][k]:.3f}"
        else:
            s += " | KHONG co hang bang ung vien"
        print(s, flush=True)
