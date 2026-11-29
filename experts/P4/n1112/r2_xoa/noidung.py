# -*- coding: utf-8 -*-
"""r2_xoa B4: TRAN cua huong «thieu noi dung» (xoa = mat chu -> cau hong) voi VAN BAN HOAN HAO (orig / expected_text cua manifest,
tuc ASR khong loi, khong ton RTF ASR). Neu tran nay khong du thi moi huong ASR + LM deu khong du.
Mo hinh: xlm-roberta-base (MIT, MLM da ngon ngu). Moi khe giua 2 chu lien tiep g:
  s_ins  = max_v log p(v | w<g, <mask>, w>=g)            (ngu canh doi mot chu o day)
  s_next = -log p(w_g | ..., <mask>_g, ...) (trung binh token)  (chu sau khe bat ngo)
Duong = khe that cua tep xoa (1 thao tac, cfg goc, vi bo VSS); am = MOI khe cua tep that (nguyen_ban*, goc, vi bo VSS).
Bao: AUC khe; muc TEP: TPR o FPR 0,5 % / 2 % (am = max khe cua tep that, duong = diem khe that) — dung kieu thuoc max-tep.
  python noidung.py   (GPU neu co)"""
import json, os, sys, time
import numpy as np

BASE = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.join(BASE, "experts", "P4", "cache", "n1112_r2_xoa"); os.makedirs(OUT, exist_ok=True)
MODEL = "xlm-roberta-base"


def gap_that(o, x, d):
    """vi tri khe (so chu dung truoc) trong expected x: o[:k] + o[k+n:] == x."""
    n = len(d)
    for k in range(len(o) - n + 1):
        if o[k:k + n] == d and o[:k] + o[k + n:] == x:
            return k
    return None


def tap():
    P, N = [], []
    for s in ("natvi", "naten"):
        for e in json.load(open(f"{BASE}/data_labels/v6/{s}/manifest.json", encoding="utf-8")):
            m = e["meta"]; lg = m.get("lang")
            if e["cfg"] != "goc" or (lg == "vi" and m.get("source") == "vss") or m.get("fold") is None:
                continue
            if e["kind"].startswith("nguyen_ban") and not m.get("edits"):
                w = m.get("orig_text", "").split()
                if len(w) >= 4:
                    N.append((lg, m.get("source"), w, None))
            elif e["kind"].startswith("xoa_loi"):
                ed = m.get("edits", [])
                if len(ed) == 1 and ed[0].get("sub") == "cat_bo" and ed[0].get("deleted"):
                    o, x, d = m["orig_text"].split(), m["expected_text"].split(), ed[0]["deleted"].split()
                    k = gap_that(o, x, d)
                    if k is not None and 0 < k < len(x):
                        P.append((lg, m.get("source"), x, k))
    return P, N


def cham(words, tok, mdl, dev):
    import torch
    enc = [tok(w, add_special_tokens=False)["input_ids"] for w in words]
    out = []
    for g in range(1, len(words)):
        ids_ins = [tok.cls_token_id] + sum(enc[:g], []) + [tok.mask_token_id] + sum(enc[g:], []) + [tok.sep_token_id]
        L = sum(len(e) for e in enc[:g]) + 1
        nx = enc[g]; ids_nx = [tok.cls_token_id] + sum(enc[:g], []) + [tok.mask_token_id] * len(nx) + sum(enc[g + 1:], []) + [tok.sep_token_id]
        out.append((ids_ins[:512], min(L, 511), ids_nx[:512], list(range(L, L + len(nx))), nx))
    S = []
    with torch.no_grad():
        for b in range(0, len(out), 64):
            B = out[b:b + 64]; seqs = [x[0] for x in B] + [x[2] for x in B]; T = max(map(len, seqs))
            X = torch.full((len(seqs), T), tok.pad_token_id); A = torch.zeros_like(X)
            for r, s in enumerate(seqs):
                X[r, :len(s)] = torch.tensor(s); A[r, :len(s)] = 1
            H = mdl.roberta(input_ids=X.to(dev), attention_mask=A.to(dev)).last_hidden_state   # lm_head CHI o vi tri can (tranh logits B x T x 250k: OOM 9 GiB)
            for r, x in enumerate(B):
                s_ins = float(torch.log_softmax(mdl.lm_head(H[r, x[1]]).float(), -1).max())
                pos = [p for p in x[3] if p < 511]
                if pos:
                    lp = torch.log_softmax(mdl.lm_head(H[len(B) + r, pos]).float(), -1).cpu()
                    s_nx = -float(np.mean([lp[j, t] for j, t in enumerate(x[4][:len(pos)])]))
                else:
                    s_nx = 0.0
                S.append((s_ins, s_nx))
    return np.array(S)


def tpr(pos, negmax, f):
    th = np.quantile(negmax, 1 - f); return float(np.mean(pos > th))


def main():
    import torch
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(MODEL); mdl = AutoModelForMaskedLM.from_pretrained(MODEL).to(dev).eval()
    P, N = tap(); t0 = time.time()
    print(f"duong {len(P)} (vi {sum(p[0] == 'vi' for p in P)}), am {len(N)} tep (vi {sum(n[0] == 'vi' for n in N)}); {dev}", flush=True)
    R = {"P": [], "N": []}
    for k, (lg, src, w, g) in enumerate(P):
        S = cham(w, tok, mdl, dev); R["P"].append((lg, src, S[g - 1], S))
    for lg, src, w, _ in N:
        R["N"].append((lg, src, cham(w, tok, mdl, dev)))
    print(f"cham xong {time.time() - t0:.0f} s", flush=True)
    np.save(os.path.join(OUT, "noidung.npy"), np.array(R, dtype=object), allow_pickle=True)
    for lg in ("vi", "en"):
        pp = np.array([r[2] for r in R["P"] if r[0] == lg]); nn = [r[2] for r in R["N"] if r[0] == lg]
        allneg = np.concatenate(nn); nmax = np.array([x.max(0) for x in nn])
        for j, ten in enumerate(("s_ins", "s_next", "tong z")):
            if j < 2:
                p_, a_, m_ = pp[:, j], allneg[:, j], nmax[:, j]
            else:
                mu, sd = allneg.mean(0), allneg.std(0); z = lambda x: ((x - mu) / sd).sum(-1)  # noqa: E731
                p_, a_, m_ = z(pp), z(allneg), np.array([z(x).max() for x in nn])
            auc = roc_auc_score(np.r_[np.ones(len(p_)), np.zeros(len(a_))], np.r_[p_, a_])
            # hang cua khe that trong CHINH tep xoa (1 = khe bat thuong nhat tep)
            print(f"| {lg} | {ten} | n duong {len(p_)} · khe am {len(a_)} · tep that {len(m_)} | AUC khe {auc:.3f} | TPR tep @0,5 % {tpr(p_, m_, 0.005):.3f} · @2 % {tpr(p_, m_, 0.02):.3f} · @10 % {tpr(p_, m_, 0.10):.3f} |", flush=True)
        rk = [int((r[3][:, 0] > r[2][0]).sum()) for r in R["P"] if r[0] == lg]
        print(f"| {lg} | hang khe that trong tep (s_ins) | top-1 {np.mean(np.array(rk) == 0):.2f} · top-3 {np.mean(np.array(rk) < 3):.2f} · so khe TB {np.mean([len(r[3]) for r in R['P'] if r[0] == lg]):.1f} |", flush=True)


if __name__ == "__main__":
    main()
