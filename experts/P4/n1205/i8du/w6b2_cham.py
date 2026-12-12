# -*- coding: utf-8 -*-
"""05/12 i8du (CHAY TRONG CAY VA_i8du): W6B2 3 seed (ssl_ft8, LoRA w2v-BERT tang 7-18, doan 6 s) CHAM LAI hang (a) cua bang tam_b2 MOI
(= ung vien cot xoa H6 tren nen int8 du tep) bang mo hinh fold CO SAN m_w6b2{,_s1,_s2}_f{f}.pt (khong hoc lai) — y het khoi OOF cuoi ssl_ft8.hoc:
truc_tuyen (s0 / p tu rng 0 tren CA bang, tam u ~ U(DOAN/2 +- TAM)), autocast fp16, lo 64. Than dong bang (tang 1-6) chay 1 lan / lo, 3 seed dung chung.
Chi hang (a) (h6ft8 chi doc ft[:n]); hang khac = NaN -> cache/n1118_vong/ft8/oof_ft_w6b2{,_s1,_s2}.npy.
Kiem tai lap: hang trung (chi so, id, tc) voi tam_b2 CU -> phai trung oof_ft cu (cung doan am, cung mo hinh).
  FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1 FT8_HOP=2 FT8_BANG=<cay>/experts/P4/cache/n1120_b2/tam_b2.pkl python experts/P4/n1205/i8du/w6b2_cham.py"""
from __future__ import annotations

import os
import pickle
import sys
import time

import numpy as np

KHO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, KHO); sys.path.insert(0, os.path.join(KHO, "experts", "P4", "n1116", "vong_1118"))
assert (os.environ.get("FT8_K"), os.environ.get("FT8_DOAN"), os.environ.get("FT8_TAM"), os.environ.get("FT8_ONLINE")) == ("6", "6", "0.75", "1")
import ssl_ft8 as S8  # noqa: E402

SFX = ("", "_s1", "_s2")


def main() -> None:
    import torch
    torch.set_num_threads(2); dev = "cuda"
    x = torch.empty(int(os.environ.get("FT8_GIU_MB", "4500")) << 20, dtype=torch.uint8, device=dev); del x   # giu VRAM NGAY (nap RAM mat vai phut)
    T = S8.nap_tam(); N = len(T["id"]); A = T["nhom"] == "a"; n = int(A.sum()); assert A[:n].all(), "hang (a) phai o dau bang"
    n_, P, lay = S8.truc_tuyen(T, n, dev); fold = T["fold"][:n]
    layers, head = S8.mo_hinh(dev, torch.float16); W = S8.trainable(layers, head); layers.eval(); head.eval()
    O = {s: np.full(N, np.nan, np.float32) for s in SFX}; t0 = time.time()
    for f in range(5):
        M = {s: torch.load(os.path.join(S8.CD, f"m_w6b2{s}_f{f}.pt"), map_location=dev) for s in SFX}
        for s in SFX:
            assert set(M[s]) == set(W), s
        te = np.where(fold == f)[0]
        with torch.no_grad(), torch.autocast(dev, torch.float16, cache_enabled=False):   # cache ban fp16 cua tham so hoc giu ban seed DAU cho ca 3 seed (05/12: s1 lech p99 3,4)
            for i in range(0, len(te), 64):
                b = te[i:i + 64]; x = lay(b)
                for s in SFX:
                    for k, v in M[s].items():
                        W[k].data.copy_(v)
                    O[s][b] = head(S8.cua_so(S8.chay_tren(layers, x), P[b]).float()).float().cpu().numpy()
        print(f"fold {f}: {len(te)} hang, {time.time() - t0:.0f}s, VRAM dinh {torch.cuda.max_memory_allocated() >> 20} MiB", flush=True)
    for s in SFX:
        assert not np.isnan(O[s][:n]).any(), s
        p = os.path.join(S8.CD, f"oof_ft_w6b2{s}.npy"); assert not os.path.islink(p)
        np.save(p + ".tmp.npy", O[s]); os.replace(p + ".tmp.npy", p)
    # kiem tai lap voi ban cu (KHO GOC, chi doc): hang cung chi so k + id + tc -> cung doan am (u[k]) -> phai trung
    gcd = os.path.dirname(os.path.realpath(os.path.join(S8.CD, "m_w6b2_f0.pt")))
    gt = pickle.load(open(os.path.join(os.path.dirname(os.path.realpath(os.path.join(KHO, "experts", "P4", "cache", "n1120_b2", "rl.json"))), "tam_b2.pkl"), "rb"))
    m = min(n, int((gt["nhom"] == "a").sum()))
    same = np.where((gt["id"][:m] == T["id"][:m]) & np.isclose(gt["tc"][:m], T["tc"][:m]) & (gt["fold"][:m] == fold[:m]))[0]
    print(f"hang (a): moi {n}, cu {int((gt['nhom'] == 'a').sum())}; trung chi so + id + tc + fold: {len(same)}")
    for s in SFX:
        old = np.load(os.path.join(gcd, f"oof_ft_w6b2{s}.npy"))
        d = np.abs(O[s][same] - old[same]) if len(same) else np.zeros(1)
        print(f"  w6b2{s or '_s0'}: max|Δ| {d.max():.4f}, p99 {np.percentile(d, 99):.4f}, trung vi {np.median(d):.5f}; logit TB moi {np.mean(O[s][:n]):.3f} cu {np.nanmean(old[:m]):.3f}")
        assert np.percentile(d, 99) < 0.05, f"w6b2{s}: KHONG tai lap duoc OOF cu tren hang trung -> dung lai"
    print(f"XONG {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
