# -*- coding: utf-8 -*-
"""q09 buoc B (+ C mot phan): kiem ro nguoi noi bang embedding ECAPA (speechbrain/spkrec-ecapa-voxceleb, Apache-2.0), CPU 1 luong.
  emb  --nhom nat|ngoai --out <npz> [--k 6]   : embedding (chi doc wav, bo lockbox / co chinh_sach)
  phan_tich --nat <npz> --ngoai <npz> --out <md> [--tags ...] : hieu chuan nguong tren CV vi (client_id that) + natvi (id that),
       (1) FOSD / VLSP: tep cham p4_that_ngoai_* co cung giong voi tep hoc (p4_hoc_am_ngoai / p4_hoc_ft3) khong;
       (2) natvi: cap id KHAC nhau ma cung giong, o fold khac nhau (person_fold = crc32 % 5);
       (3) YODAS2 (bo cham) / tep dai YouTube hoc: trung giong voi nguoi natvi (buoc C, phan khong can tap khoa);
       (4) tac dong OOF 7a vi (b): 7a tinh lai khi bo tep cua nguoi bi gan co, va 7a rieng nhom do (Ctx9, khong ghep_thu).
Can PYTHONPATH chua speechbrain (cai --no-deps vao scratchpad q09/pylib). Khong sua tep co san; chi ghi --out."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT)
V6 = os.path.join(ROOT, "data_labels", "v6")
R4 = os.path.join(ROOT, "data_labels", "realistic_v4")
SR = 16000
MAX_S = 8.0


def fold(person: str) -> int:
    return zlib.crc32(person.encode("utf-8")) % 5


def nap(bo: str) -> list:
    out = []
    for r in json.load(open(os.path.join(V6, bo, "manifest.json"), encoding="utf-8")):
        m = r.get("meta", {})
        if m.get("lang") != "vi" or m.get("lockbox") or m.get("chinh_sach") or m.get("tam_loai"):
            continue
        out.append({"id": r["id"], "bo": bo, "kind": r.get("kind"), "person": m.get("person"), "source": m.get("source"),
                    "wav": os.path.normpath(os.path.join(R4, r["wav"]))})
    return out


def chon(nhom: str, k: int) -> list:
    if nhom == "nat":
        g = defaultdict(list)
        for r in nap("natvi"):
            g[r["person"]].append(r)
        out = []
        for p, rs in sorted(g.items()):
            rs.sort(key=lambda r: (r["kind"] != "nguyen_ban", r["id"]))   # uu tien ban goc
            out += rs[:k]
        return out
    out = nap("p4_hoc_am_ngoai") + nap("p4_that_ngoai_vlsp") + nap("p4_that_ngoai_fosd") + nap("p4_that_ngoai_cvvi") + nap("p4_that_ngoai_yodas2")
    seen = set()
    for r in nap("p4_hoc_tepdai_vi"):                                    # 1 tep goc / host YouTube hoc
        if r["kind"] == "nguyen_ban" and r["person"] + r["id"][:12] not in seen:
            seen.add(r["person"] + r["id"][:12]); out.append(r)
    return out


def mo_hinh():
    import torch
    from huggingface_hub import hf_hub_download
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    from speechbrain.processing.features import InputNormalization
    torch.set_num_threads(1)
    m = ECAPA_TDNN(input_size=80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                   dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
    sd = torch.load(hf_hub_download("speechbrain/spkrec-ecapa-voxceleb", "embedding_model.ckpt"), map_location="cpu")
    m.load_state_dict(sd); m.eval()
    fb, nm = Fbank(n_mels=80), InputNormalization(norm_type="sentence", std_norm=False)

    def f(w: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            x = torch.tensor(w, dtype=torch.float32)[None]; ln = torch.ones(1)
            e = m(nm(fb(x), ln), ln)[0, 0].numpy()
        return e / (np.linalg.norm(e) + 1e-9)
    return f


def doc(p: str) -> np.ndarray | None:
    import soundfile as sf
    w, sr = sf.read(p, dtype="float32", always_2d=True)
    w = w.mean(1)
    if sr != SR:
        import librosa
        w = librosa.resample(w, orig_sr=sr, target_sr=SR)
    if len(w) < 1.5 * SR:
        return None
    n = int(MAX_S * SR)
    if len(w) > n:
        a = (len(w) - n) // 2; w = w[a:a + n]
    return w


def emb(a) -> None:
    rs = chon(a.nhom, a.k)[a.shard::a.n]
    print(f"{a.nhom}: {len(rs)} tep, {len({r['person'] for r in rs})} nguoi", flush=True)
    f = mo_hinh(); E, keep, t0 = [], [], time.time()
    for j, r in enumerate(rs):
        w = doc(r["wav"])
        if w is None:
            continue
        E.append(f(w)); keep.append(r)
        if j % 200 == 0:
            print(f"  {j}/{len(rs)} {time.time() - t0:.0f} s", flush=True)
    tmp = a.out[:-4] + ".tam.npz"                                       # ghi tam roi doi ten: DEP cua job phan_tich khong thay tep do dang
    np.savez(tmp, E=np.array(E, dtype=np.float32), meta=np.array([json.dumps(r, ensure_ascii=False) for r in keep]))
    os.replace(tmp, a.out)
    print(f"-> {a.out} ({len(keep)} tep, {time.time() - t0:.0f} s)")


def lay(ps: list):
    E, M = [], []
    for p in ps:
        d = np.load(p, allow_pickle=False); E.append(d["E"]); M += [json.loads(s) for s in d["meta"]]
    return np.concatenate(E), M


def nguong(E, M, mask) -> dict:
    """phan bo cos cap cung id / khac id tren tap con co id that; tra nguong o FAR 1 % / 0,1 % (khac id)."""
    i = np.where(mask)[0]; X = E[i]; P = np.array([M[k]["person"] for k in i])
    S = X @ X.T; iu = np.triu_indices(len(i), 1); s = S[iu]; same = P[iu[0]] == P[iu[1]]
    t1, t01 = np.quantile(s[~same], 0.99), np.quantile(s[~same], 0.999)
    return {"n": len(i), "n_cung": int(same.sum()), "t1": float(t1), "t01": float(t01), "khac": s[~same],
            "tpr1": float((s[same] >= t1).mean()) if same.any() else float("nan"),
            "tpr01": float((s[same] >= t01).mean()) if same.any() else float("nan")}


def tac_dong(tags: list, co: set) -> list:
    """7a vi (b) day du / bo tep cua nguoi gan co / rieng nhom gan co, cung nguong (b) cua tag (nguong khong tinh lai)."""
    from v6.boundary import fuse9 as F9
    from v6.boundary import fusion as F
    from v6.natural import req_check as RC
    L = ["| tag | 7a vi (b) đủ | 7a bỏ người gắn cờ | Δ | 7a riêng nhóm gắn cờ | tệp gắn cờ (sửa / thật) | vu oan thật gắn cờ |", "|---|---|---|---|---|---|---|"]
    thr = json.load(open(os.path.join(ROOT, ".tmp_v6", "results", "thresholds_v9F.json"), encoding="utf-8"))["params"]
    for tag in tags:
        if not os.path.exists(os.path.join(ROOT, ".tmp_v6", "cache", f"boundary_oof_{tag}.pkl")):
            L.append(f"| {tag} | (không có OOF) | | | | | |"); continue
        ctx = F9.Ctx9(tag, tag, "h2", F.NAT_SETS, drop_real_src=("vss",))
        recs = ctx.records(0.005, 0.005, 0.0025, thr.get("ftts", 0.0), fspl=thr.get("fspl", 0.0), snap=thr.get("snap", 0.0), typed=thr.get("typed", 0.0))
        meta = {i: ctx.items[i]["meta"] for i in ctx.ids}
        vi = [r for r in recs if r["set"] == "v6natvi" and meta[r["id"]].get("source") != "vss"]
        cg = [r for r in vi if meta[r["id"]].get("person") in co]; kh = [r for r in vi if meta[r["id"]].get("person") not in co]
        m = lambda rs: float(RC.metrics(rs).get("7a", float("nan"))) if rs else float("nan")  # noqa: E731
        that = [r for r in cg if r["expected"] == "01" and r["final"] != "04"]
        fa = sum(bool({RC.row_type(x) for x in r["rows"]} & {"ghep", "xoa"}) for r in that)
        a, b = m(vi), m(kh)
        L.append(f"| {tag} | {a:.3f} | {b:.3f} | {b - a:+.3f} | {m(cg):.3f} | {len(cg) - len(that)} / {len(that)} | {fa} |")
        del ctx, recs
    return L


def phan_tich(a) -> None:
    En, Mn = lay(a.nat); Eg, Mg = lay(a.ngoai)
    L = ["# N1111 q09 — kiểm rò người nói (ECAPA speechbrain/spkrec-ecapa-voxceleb, Apache-2.0; CPU 1 luồng; job tự ghi)", "",
         f"natvi: {len(Mn)} tệp / {len({m['person'] for m in Mn})} id · ngoài: {len(Mg)} tệp. Cắt ≤ {MAX_S:.0f} s giữa tệp; bỏ tệp < 1,5 s.", ""]
    # ---- hieu chuan
    cv = np.array([m["source"] in ("ngoai_cvvi",) or m["person"].startswith("cvvi:") for m in Mg]) & \
        np.array([not m["person"].endswith("common_voice_vi_") for m in Mg])
    hc = nguong(Eg, Mg, cv); hn = nguong(En, Mn, np.array([m["source"] != "vss" for m in Mn]))
    T1, T01 = hc["t1"], hc["t01"]
    L += ["## 1. Hiệu chuẩn ngưỡng cos (cặp khác id = khác người, theo id thật)", "",
          "| tập | tệp | cặp cùng id | ngưỡng FAR 1 % | FAR 0,1 % | TPR cùng id @1 % | @0,1 % |", "|---|---|---|---|---|---|---|",
          f"| CV vi (client_id) | {hc['n']} | {hc['n_cung']} | {hc['t1']:.3f} | {hc['t01']:.3f} | {hc['tpr1']:.2f} | {hc['tpr01']:.2f} |",
          f"| natvi không VSS (id; cặp khác id có thể chứa chính chỗ rò) | {hn['n']} | {hn['n_cung']} | {hn['t1']:.3f} | {hn['t01']:.3f} | {hn['tpr1']:.2f} | {hn['tpr01']:.2f} |",
          "", f"Dùng ngưỡng CV: τ1 = {T1:.3f} (FAR 1 %), τ01 = {T01:.3f} (FAR 0,1 %).", ""]
    # ---- (1) FOSD / VLSP
    L += ["## 2. FOSD / VLSP: tệp chấm `p4_that_ngoai_*` trùng giọng tệp học (`p4_hoc_am_ngoai`; `p4_hoc_ft3` lấy host từ đây)", "",
          "τN = phân vị cos cặp khác người CV ở 1 − 0,01 / N_học (hiệu chỉnh so sánh bội: kỳ vọng ≤ 0,01 trùng giả mỗi tệp chấm).", "",
          "| nguồn | tệp chấm | N học | τN | max cos TB | ≥ τN (kỳ vọng giả ≈ 1 %) | ≥ τ01 (kỳ vọng giả ≈ 1 − 0,999^N) | tệp học bị trùng ≥ τN | cặp học–học khác «người», khác fold, ≥ τN |", "|---|---|---|---|---|---|---|---|---|"]
    for src, bo in (("vlsp", "p4_that_ngoai_vlsp"), ("fosd", "p4_that_ngoai_fosd"), ("cvvi", "p4_that_ngoai_cvvi")):
        ch = [k for k, m in enumerate(Mg) if m["bo"] == bo]; hoc = [k for k, m in enumerate(Mg) if m["bo"] == "p4_hoc_am_ngoai" and m["person"].startswith(src + ":")]
        if not ch or not hoc:
            continue
        S = Eg[ch] @ Eg[hoc].T; mx = S.max(1); TN = float(np.quantile(hc["khac"], 1 - 0.01 / len(hoc)))
        H = Eg[hoc] @ Eg[hoc].T; iu = np.triu_indices(len(hoc), 1); P = [Mg[k]["person"] for k in hoc]
        kf = sum(1 for x, y in zip(*iu) if H[x, y] >= TN and P[x] != P[y] and fold(P[x]) != fold(P[y]))
        L.append(f"| {src} | {len(ch)} | {len(hoc)} | {TN:.3f} | {mx.mean():.3f} | {int((mx >= TN).sum())} ({(mx >= TN).mean():.0%}) | {int((mx >= T01).sum())} ({(mx >= T01).mean():.0%}; giả ≈ {1 - 0.999 ** len(hoc):.0%}) | "
                 f"{int((S >= TN).any(0).sum())} / {len(hoc)} | {kf} / {len(iu[0])} |")
    L += ["", "Đọc: cv (client_id thật, E4 đã loại câu trùng) là đối chứng — tỉ lệ ≥ τ01 của vlsp / fosd vượt cv bao nhiêu thì đó là phần rò do «người = tệp».", ""]
    # ---- (2) natvi khac id cung giong
    P = np.array([m["person"] for m in Mn]); ids = sorted(set(P)); C = {}
    for p in ids:
        x = En[P == p].mean(0); C[p] = x / np.linalg.norm(x)
    S = En @ En.T; cap = []
    for i, p in enumerate(ids):
        for q in ids[i + 1:]:
            s = S[np.ix_(P == p, P == q)]; med = float(np.median(s))
            if med >= T01:
                cap.append((med, p, q, float(C[p] @ C[q]), fold(p) != fold(q)))
    cap.sort(reverse=True)
    co = set()
    for med, p, q, c, kf in cap:
        if kf:
            co |= {p, q}
    L += ["## 3. natvi: cặp id KHÁC nhau mà cùng giọng (trung vị cos mọi cặp tệp ≥ τ01)", "",
          f"{len(cap)} cặp; {sum(c[4] for c in cap)} cặp khác fold ⇒ gắn cờ {len(co)} id.", "",
          "| trung vị cos | id 1 | id 2 | cos tâm | fold 1 / 2 |", "|---|---|---|---|---|"]
    for med, p, q, c, kf in cap[:40]:
        L.append(f"| {med:.3f} | {p} | {q} | {c:.3f} | {fold(p)} / {fold(q)}{' ⚠' if kf else ''} |")
    L += ["", "Cặp cùng nguồn (celeb–celeb, vox–vox) có thể là nhãn trùng của kho gốc; cặp khác nguồn (celeb–vox) là cùng người nổi tiếng ở hai kho.", ""]
    # ---- (3) buoc C mot phan
    L += ["## 4. Bước C (phần làm được không cần tập khoá): YouTube ngoài ↔ người natvi", "",
          "| bộ | tệp | ≥ τC với tâm một id natvi | id natvi trùng |", "|---|---|---|---|"]
    Cm = np.array([C[p] for p in ids]); Sc = En @ Cm.T
    nul = np.concatenate([Sc[i, [j for j, q in enumerate(ids) if q != P[i]]] for i in range(len(P)) if Mn[i]["source"] != "vss"])
    TC = float(np.quantile(nul, 1 - 0.01 / len(ids)))
    L.insert(len(L) - 2, f"τC = {TC:.3f} = phân vị cos tệp natvi ↔ tâm id KHÁC ở 1 − 0,01 / {len(ids)} (kỳ vọng ≤ 1 % trùng giả mỗi tệp).")
    L.insert(len(L) - 2, "")
    for bo in ("p4_that_ngoai_yodas2", "p4_hoc_tepdai_vi"):
        k = [i for i, m in enumerate(Mg) if m["bo"] == bo]
        if not k:
            continue
        s = Eg[k] @ Cm.T; hit = s.max(1) >= TC; who = sorted({ids[j] for j in s.argmax(1)[hit]})
        L.append(f"| {bo} | {len(k)} | {int(hit.sum())} ({hit.mean():.0%}) | {', '.join(who[:12])}{' …' if len(who) > 12 else ''} |")
    L += ["", "Đối chiếu YODAS ↔ tập khoá (kênh cào crc32 % 5 == 0, người mới celeb / vox) KHÔNG làm: luật cấm dùng bản ghi `meta.lockbox` ⇒ P0 chạy cùng mã với `--nat` thay bằng embedding tập khoá.", ""]
    # ---- (4) tac dong OOF
    L += ["## 5. Tác động lên OOF 7a vi (b) @ 0,5 % (Ctx9 trong bộ nhớ, ngưỡng (b) giữ nguyên, không tính lại)", ""]
    L += tac_dong(a.tags, co) if co else ["Không id nào bị gắn cờ khác fold ⇒ không có phần 7a vi đến từ rò cùng-người-khác-id."]
    txt = "\n".join(L) + "\n"
    open(a.out, "w", encoding="utf-8").write(txt); print(txt)
    json.dump(sorted(co), open(a.out.replace(".md", "_co.json"), "w"))


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="c", required=True)
    e = sp.add_parser("emb"); e.add_argument("--nhom", required=True); e.add_argument("--out", required=True); e.add_argument("--k", type=int, default=6)
    e.add_argument("--gioi_han", type=int, default=0)
    e.add_argument("--shard", type=int, default=0); e.add_argument("--n", type=int, default=1)
    p = sp.add_parser("phan_tich"); p.add_argument("--nat", nargs="+", required=True); p.add_argument("--ngoai", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--tags", nargs="*", default=[])
    a = ap.parse_args()
    if a.c == "emb":
        if a.gioi_han:
            global chon
            _c = chon; chon = lambda n, k: _c(n, k)[:a.gioi_han]  # noqa: E731
        emb(a)
    else:
        phan_tich(a)


if __name__ == "__main__":
    main()
