# -*- coding: utf-8 -*-
"""Luong X 11/12: cham lai hang (a) cua tam_b2 CAY DU (= ung vien ung.pkl) bang mo hinh A3 m_w6b2x{s}_f{f}.pt (cache/n1211_x),
y het n1205/i8du/w6b2_cham.py (truc_tuyen rng 0 tren ca bang, autocast fp16, lo 64). Hang khac / fold khong cham = NaN.
  FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2 FT8_BANG=/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1120_b2/tam_b2.pkl \
  python experts/P4/n1211/x/x_cham.py --folds 0 --seeds s0 --ra _p0     -> cache/n1211_x/oof_ft_w6b2x_p0.npy"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert (os.environ.get("FT8_K"), os.environ.get("FT8_DOAN"), os.environ.get("FT8_TAM"), os.environ.get("FT8_ONLINE")) == ("6", "6", "0.75", "1")
assert "VA_i8du" in os.environ.get("FT8_BANG", ""), "phai cham bang tam_b2 cua cay DU"
import ssl_ft8x as S8  # noqa: E402


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--seeds", default="s0,s1,s2"); ap.add_argument("--ra", default="")
    a = ap.parse_args(); folds = [int(f) for f in a.folds.split(",")]; SFX = ["" if s == "s0" else "_" + s for s in a.seeds.split(",")]
    torch.set_num_threads(2); dev = "cuda"
    T = S8.nap_tam(); N = len(T["id"]); A = T["nhom"] == "a"; n = int(A.sum()); assert A[:n].all()
    _, P, lay = S8.truc_tuyen(T, n, dev); fold = T["fold"][:n]
    layers, head = S8.mo_hinh(dev, torch.float16); W = S8.trainable(layers, head); layers.eval(); head.eval()
    O = {s: np.full(N, np.nan, np.float32) for s in SFX}; t0 = time.time()
    for f in folds:
        M = {s: torch.load(os.path.join(S8.CD, f"m_w6b2x{s}_f{f}.pt"), map_location=dev) for s in SFX}
        te = np.where(fold == f)[0]
        with torch.no_grad(), torch.autocast(dev, torch.float16, cache_enabled=False):
            for i in range(0, len(te), 64):
                b = te[i:i + 64]; x = lay(b)
                for s in SFX:
                    for k, v in M[s].items():
                        W[k].data.copy_(v)
                    O[s][b] = head(S8.cua_so(S8.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
        print(f"fold {f}: {len(te)} hang, {time.time() - t0:.0f}s", flush=True)
    for s in SFX:
        assert not np.isnan(O[s][np.isin(np.arange(N), np.where(np.isin(fold, folds))[0])]).any()
        p = os.path.join(S8.CD, f"oof_ft_w6b2x{s}{a.ra}.npy"); np.save(p + ".tmp.npy", O[s]); os.replace(p + ".tmp.npy", p); print("->", p)


if __name__ == "__main__":
    main()
