"""Hai bộ CHỌN mới (NHAT_KY 2.49, Huấn duyệt 29/11). Chung tệp gốc: p1_tunhien_v1 fold dev, cùng lọc với k1_axes_p1.pick, bỏ 24 kênh
đã dùng ở p1_v1, mỗi kênh một tệp (seed 2911; kênh có tệp chạm toàn thang tự nhiên thì chọn trong các tệp đó).
  b4 : data_labels/v6/k1axes/p1_b4chon_v1 — G.711 / AMR-NB (± ồn) trên gốc có mẫu chạm toàn thang (tự nhiên, hoặc chuẩn hoá đỉnh về 1,0)
       + 2 ca đối chứng (rong_on_-60dBFS, bangtan_7k). Tên ca / đáp án / cách dựng như v6.coverage.k1_axes(_edge).
  nc : data_labels/v6/p1_noichong_v2 — trộn hai kênh khác nhau cùng ngôn ngữ (hàm của bo_sung_hang.py), cặp «F0 xa» / «F0 gần»,
       chồng 0 / 5 / 20 / 40 % đo trên từng nguồn trước khi trộn. Không gán nhãn giới tính.

  .venv/Scripts/python.exe experts/P1/coverage/bo_chon_2911.py selftest | goc
  .venv/Scripts/python.exe experts/P1/coverage/bo_chon_2911.py b4 build | b4 kiem | b4 so <uv_a> <uv_b>
  D:/venv_k1gpu/Scripts/python.exe experts/P1/coverage/bo_chon_2911.py b4 run <uv>        (K1_GPU=1; uv như chay_uv: k1moi_*, B4)
  .venv/Scripts/python.exe experts/P1/coverage/bo_chon_2911.py nc build | nc kiem | nc run | nc tom
(cần ffmpeg trong PATH cho b4 build)
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import random
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "build_cond")]
import k1_axes_p1 as P  # noqa: E402
import bo_sung_hang as B  # noqa: E402
import dung_bo as D  # noqa: E402

SEED, SR, FULL = 2911, 16000, 0.999
CAN = {"vi": 18, "en": 12}                                           # đếm trước 29/11 (chỉ đọc), NHAT_KY 2.49
MAN_NAT = os.path.join(D.ROOT, "data_labels", "v6", "p1_tunhien_v1", "manifest.json")
BO_B4 = "p1_b4chon_v1"
OUT_B4 = os.path.join(D.ROOT, "data_labels", "v6", "k1axes", BO_B4)
GOC_B4 = os.path.join(OUT_B4, "goc.json")
BO_NC, PRE_NC = "p1_noichong_v2", "p1nc2"
OUT_NC = os.path.join(D.ROOT, "data_labels", "v6", BO_NC)
NGOAI = "bộ chọn K1 ({}), không dùng học / chấm hệ thống"


# ----------------------------------------------------------------------------- hàm thuần
def so_dinh(x: np.ndarray) -> int:
    return int((np.abs(x) >= FULL).sum())


def cap_f0(f0: dict) -> tuple[list, list]:
    """f0: kênh → F0 trung vị. Xếp tăng; «xa» = (i, i + n/2), «gần» = (2k, 2k + 1). Mỗi kênh có mặt một lần trong mỗi nhóm."""
    s = sorted(f0, key=lambda k: (f0[k], k))
    h = len(s) // 2
    return [(s[i], s[i + h]) for i in range(h)], [(s[2 * k], s[2 * k + 1]) for k in range(h)]


HEP_DB = P.K.BW_THR_DB - P.K.BW_GUARD_DB                            # −58 dB: k1_axes.band_ratio_db (6–7 kHz / 1–3 kHz), ngoài vùng đệm
NC_CAT_S = 12.0


def doc(path: str) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    if sr != SR or x.shape[1] != 1:
        raise ValueError(f"{path}: cần mono {SR} Hz, có {x.shape[1]} kênh {sr} Hz")
    return x[:, 0]


def dau(x: np.ndarray) -> np.ndarray:
    """Đoạn k1_axes.build thật sự dùng (CUT_S giây đầu)."""
    return x[:int(P.K.CUT_S * SR)]


def giua(x: np.ndarray, s: float = NC_CAT_S) -> np.ndarray:
    n = int(s * SR)
    a = max(0, (len(x) - n) // 2)
    return x[a: a + n]


# ----------------------------------------------------------------------------- gốc chung
def chon_goc() -> list[dict]:
    import dung_bo_v3 as V
    from cham_dieu_kien import NAT, fold
    from cham_vang import gop
    mn = gop(NAT)
    k1 = {r["file"]: r for r in map(json.loads, open(P.NAT_K1, encoding="utf-8"))}
    dung = {e["meta"]["person"] for e in json.load(open(P.GOC_JSON, encoding="utf-8"))}
    man = {f"{r['meta']['lang']}/{r['id']}.wav": r["meta"] for r in json.load(open(MAN_NAT, encoding="utf-8"))}
    rng, out = random.Random(SEED), []
    for lang in ("vi", "en"):
        by = collections.defaultdict(list)
        for b in V.goc_that(lang):
            f = b["file"]
            if fold(b["kenh"]) < 3 and b["kenh"] not in dung and mn[f].get("nen_a") is not None and mn[f]["nen_a"] <= P.NEN_A_MAX \
                    and f in k1 and P._k1_ok(k1[f]):
                by[b["kenh"]].append(b)
        if len(by) != CAN[lang]:
            raise RuntimeError(f"{lang}: {len(by)} kênh, đếm trước là {CAN[lang]}")
        for i, ch in enumerate(sorted(by)):
            bs = sorted(by[ch], key=lambda x: x["file"])
            tn = [b for b in bs if so_dinh(dau(doc(b["wav"]))) >= 1]
            b = rng.choice(tn or bs)
            m = man[b["file"]]
            out.append({"id": f"p1b4{lang}_{i:02d}", "wav": b["wav"], "file": b["file"], "lang": lang, "person": b["person"],
                        "license": b["license"], "channel_id": m["channel_id"], "recording": m["recording"], "url": m["url"],
                        "dinh_tu_nhien": bool(tn), "do_dai_s": round(len(doc(b["wav"])) / SR, 2)})
    trung = [p for p, k in collections.Counter(b["person"] for b in out).items() if k > 1]
    if trung:
        raise RuntimeError(f"gốc trùng người nói {trung}")
    return out


def meta_goc(b: dict, ngoai: str) -> dict:
    return {"lang": b["lang"], "source": "yt", "person": b["person"], "speaker": b["person"], "channel_id": b["channel_id"],
            "recording": b["recording"], "url": b["url"], "license": b["license"], "level1": ["01_nguyen_ban"], "level2": [], "edits": [],
            "nhan_chac": "01_co_kha_nang", "ngoai_pham_vi": NGOAI.format(ngoai)}


def ghi_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------- bộ B4
def ca_b4() -> list:
    K = P.K
    Ed = K._edge()
    BH = K.E("04", "băng hẹp")
    g711 = Ed._two_step(".wav", (".wav", "-ar", "8000", "-ac", "1", "-c:a", "pcm_mulaw"), ("-ar", "16000", "-c:a", "pcm_s16le"))
    amr = Ed._two_step(".wav", (".amr", "-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"), ("-ar", "16000", "-c:a", "pcm_s16le"))
    return [("tinhieu.g711_len_16k", g711, BH), ("tinhieu.amrnb_len_16k", amr, BH),
            ("tinhieu.g711_on_-80dBFS", Ed._noisy(g711, -80), BH), ("tinhieu.g711_on_-60dBFS", Ed._noisy(g711, -60), BH),
            ("tinhieu.amrnb_on_-60dBFS", Ed._noisy(amr, -60), BH),
            ("tinhieu.rong_on_-60dBFS", Ed._noisy(lambda y, w, d, o: K.wr(d + ".wav", y, subtype="FLOAT"), -60), K.E()),
            ("tinhieu.bangtan_7k", K._lowpass(7000), K.E("bw"))]


def install_b4(goc: list | None = None) -> None:
    K = P.K
    goc = goc if goc is not None else json.load(open(GOC_B4, encoding="utf-8"))
    K.OUT, K.V4 = OUT_B4, ""
    K.pick = lambda n=None: goc
    K._bases_by_id = lambda ids: [g for g in goc if g["id"] in set(ids)]
    K.CASES = ca_b4
    K.CASE_MAP = None


def b4_build() -> None:
    if os.path.exists(OUT_B4):
        raise SystemExit(f"Đã có {OUT_B4}; không ghi đè")
    goc = chon_goc()                                                    # kiểm nguyên liệu TRƯỚC khi ghi
    os.makedirs(os.path.join(OUT_B4, "_nguon"))
    kb = []
    for b in goc:                                                       # _nguon = đúng CUT_S giây đầu; chuẩn hoá đỉnh trong đoạn đó
        x = dau(doc(b["wav"]))
        w = os.path.join(OUT_B4, "_nguon", b["id"] + ".wav")
        sf.write(w, x if b["dinh_tu_nhien"] else x / np.max(np.abs(x)), SR, subtype="FLOAT")
        kb.append({"id": b["id"], "wav": w, "meta": {**meta_goc(b, "băng hẹp + chạm toàn thang"), "goc": b,
                                                     "nguon_sha256": D.sha256(b["wav"])}})
    ghi_json(GOC_B4, kb)
    install_b4(kb)
    P.K.build(len(kb), 0, None)
    b4_man(kb)


def b4_man(kb: list) -> None:
    cj = json.load(open(os.path.join(OUT_B4, "cases.json"), encoding="utf-8"))
    g = {e["id"]: e for e in kb}
    man, prov = [], []
    for i, m in enumerate(f for f in cj["files"] if f["ca"] != "_goc"):
        e, path = g[m["base"]], os.path.join(OUT_B4, m["file"])
        dinh = "tu_nhien" if e["meta"]["goc"]["dinh_tu_nhien"] else "chuan_hoa"
        rid = f"p1b4_{i:04d}"
        meta = {k: v for k, v in e["meta"].items() if k not in ("goc", "nguon_sha256")}
        meta["k1_ca"] = {"ca": m["ca"], "file": m["file"], "dinh": dinh}
        man.append({"id": rid, "kind": "p1_k1_b4", "cfg": m["ca"], "src": m["base"], "wav": f"../v6/k1axes/{BO_B4}/{m['file']}", "meta": meta})
        prov.append({"id": rid, "file": D.rel(path), "sha256": D.sha256(path), "ca": m["ca"], "base": m["base"], "dinh": dinh,
                     "nguon": [{"path": D.rel(e["meta"]["goc"]["wav"]), "sha256": e["meta"]["nguon_sha256"], "giay_phep": e["meta"]["license"],
                                "nguon": "p1_tunhien_v1 (YouTube)"}],
                     "tham_so": {"cach_dung": "v6.coverage.k1_axes(_edge), cùng tên ca", "chuan_hoa_dinh_1_0": dinh == "chuan_hoa"}})
    ghi_json(os.path.join(OUT_B4, "manifest.json"), man)
    with open(os.path.join(OUT_B4, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in prov)
    print(f"{len(man)} bản ghi; bỏ qua khi dựng: {cj.get('bo_qua')}")


def b4_kiem() -> None:
    """Kiểm nhãn độc lập (NHAT_KY 2.49) → _kiem/do_doc_lap.jsonl. Không chạy K1, không sửa nhãn."""
    cj = json.load(open(os.path.join(OUT_B4, "cases.json"), encoding="utf-8"))
    f = {(m["ca"], m["base"]): os.path.join(OUT_B4, m["file"]) for m in cj["files"]}
    os.makedirs(os.path.join(OUT_B4, "_kiem"), exist_ok=True)
    rows, loi = [], []
    for (ca, base), p in sorted(f.items()):
        x = doc(p)
        r = {"ca": ca, "base": base, "file": os.path.basename(p), "so_mau_toan_thang": so_dinh(x), "dinh": round(float(np.max(np.abs(x))), 5)}
        if ca in ("tinhieu.g711_len_16k", "tinhieu.amrnb_len_16k"):
            r["band_6_7k_db"] = round(P.K.band_ratio_db(x, SR), 1)
            if r["band_6_7k_db"] >= HEP_DB:
                loi.append((r["file"], f"band_ratio_db {r['band_6_7k_db']} ≥ {HEP_DB}"))
        ref = {"tinhieu.g711_on_-80dBFS": ("tinhieu.g711_len_16k", -80), "tinhieu.g711_on_-60dBFS": ("tinhieu.g711_len_16k", -60),
               "tinhieu.amrnb_on_-60dBFS": ("tinhieu.amrnb_len_16k", -60), "tinhieu.rong_on_-60dBFS": ("_goc", -60)}.get(ca)
        if ref:
            z = doc(f[(ref[0], base)])
            r["muc_on_do_dbfs"] = round(20 * np.log10(np.sqrt(np.mean((x - z) ** 2)) + 1e-30), 2)
            if abs(r["muc_on_do_dbfs"] - ref[1]) > 1:
                loi.append((r["file"], f"mức ồn đo {r['muc_on_do_dbfs']} ≠ {ref[1]}"))
        rows.append(r)
    with open(os.path.join(OUT_B4, "_kiem", "do_doc_lap.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    ct = collections.defaultdict(list)
    for r in rows:
        ct[r["ca"]].append(r["so_mau_toan_thang"] > 0)
    print(f"{len(rows)} tệp · lỗi nhãn {len(loi)}", loi[:10])
    for ca, v in sorted(ct.items()):
        print(f"  {ca}: có mẫu chạm toàn thang {sum(v)}/{len(v)}")


def b4_run(uv: str) -> None:
    import chay_uv  # noqa: F401  (đăng ký U.ap: k1moi_*, B4, S1b, V4b)
    import cham_chung as CC
    p = os.path.join(CC.RES, f"k1_axes_p1b4_{uv}.json")
    if os.path.exists(p):
        raise SystemExit(f"Đã có {p}; không ghi đè")
    install_b4()
    CC.chuan_bi(uv)
    P.K.run(tag=f"p1b4_{uv}")


def b4_so(a: str, b: str) -> None:
    import cham_chung as CC
    goc = {e["id"]: e["meta"]["goc"] for e in json.load(open(GOC_B4, encoding="utf-8"))}
    A, Bk = ({r["file"]: r for r in json.load(open(os.path.join(CC.RES, f"k1_axes_p1b4_{t}.json"), encoding="utf-8"))} for t in (a, b))
    assert set(A) == set(Bk), (len(A), len(Bk))
    t = collections.defaultdict(lambda: [0, 0, 0])                    # (ca, lang, đỉnh) → [n, đúng a, đúng b]
    for f, r in A.items():
        k = (r["ca"], r["lang"], "tu_nhien" if goc[r["base"]]["dinh_tu_nhien"] else "chuan_hoa")
        t[k][0] += 1
        t[k][1] += r["ok"]
        t[k][2] += Bk[f]["ok"]
    L = [f"# Bộ chọn `{BO_B4}`: {b} so với {a}", "", f"| ca | lang | đỉnh | n | {a} | {b} |", "|---|---|---|---|---|---|"]
    L += [f"| {k[0]} | {k[1]} | {k[2]} | {v[0]} | {B.wilson(v[1], v[0])} | {B.wilson(v[2], v[0])} |" for k, v in sorted(t.items())]
    n, ka, kb = len(A), sum(r["ok"] for r in A.values()), sum(r["ok"] for r in Bk.values())
    L += ["", f"**Tổng:** {a} {B.wilson(ka, n)} · {b} {B.wilson(kb, n)}",
          "Đúng → sai: " + (", ".join(sorted(f for f in A if A[f]["ok"] and not Bk[f]["ok"])) or "0"),
          "Sai → đúng: " + (", ".join(sorted(f for f in A if not A[f]["ok"] and Bk[f]["ok"])) or "0")]
    out = "\n".join(L) + "\n"
    open(os.path.join(CC.RES, f"SO_p1b4_{a}__{b}.md"), "w", encoding="utf-8").write(out)
    print(out)


# ----------------------------------------------------------------------------- bộ nói chồng v2
def install_nc() -> None:
    B.BO, B.PRE, B.OUT = BO_NC, PRE_NC, OUT_NC
    B.KIEM = os.path.join(OUT_NC, "_kiem")
    B.RAW_KQ, B.BAO = os.path.join(B.KIEM, "k1_ext.jsonl"), os.path.join(B.KIEM, "KET_QUA_NOI_CHONG.md")


def f0_trung_vi(x: np.ndarray) -> float:
    import librosa
    f0, voiced, _ = librosa.pyin(x.astype(np.float32), fmin=60, fmax=400, sr=SR)
    v = f0[voiced & np.isfinite(f0)]
    if len(v) < 20:
        raise ValueError("quá ít khung hữu thanh để đo F0")
    return float(np.median(v))


def nc_build() -> None:
    install_nc()
    if os.path.exists(OUT_NC):
        raise SystemExit(f"Đã có {OUT_NC}; không ghi đè")
    goc = chon_goc()
    seg = {b["id"]: giua(doc(b["wav"])) for b in goc}
    f0 = {k: round(f0_trung_vi(x), 1) for k, x in seg.items()}          # kiểm nguyên liệu (F0 đo được) TRƯỚC khi ghi
    os.makedirs(os.path.join(OUT_NC, "_nguon"))
    gb = {}
    for b in goc:                                                       # nguồn trộn = đoạn giữa ≤ 12 s (kiem dựng lại phép trộn từ tệp này)
        w = os.path.join(OUT_NC, "_nguon", b["id"] + ".wav")
        sf.write(w, seg[b["id"]], SR, subtype="FLOAT")
        gb[b["id"]] = {**b, "source": "yt", "wav": w, "wav_goc": b["wav"], "sha_goc": D.sha256(b["wav"])}
    cap = {lang: cap_f0({k: v for k, v in f0.items() if gb[k]["lang"] == lang}) for lang in CAN}
    g = B.Ghi()
    for lang, (xa, gan) in cap.items():
        for nhom, ds in (("xa", xa), ("gan", gan)):
            for ia, ib in ds:
                A, Bb = gb[ia], gb[ib]
                a, b = D.normalize(D.load(A["wav"]))[0], D.normalize(D.load(Bb["wav"]))[0]
                ma, mb = B.mat_na(a), B.mat_na(b)
                for muc in B.MUC:
                    lech, do = B.tim_lech(ma, mb, muc / 100)
                    md, bien = B.dap_an_chong(do)
                    g.them("noichong", f"noichong.{muc}pct_f0{nhom}", lang, B.tron(a, b, lech), A, md, bien,
                           [B.ent(A["wav"], A["license"], "p1_tunhien_v1"), B.ent(Bb["wav"], Bb["license"], "p1_tunhien_v1")],
                           {"dich_pct": muc, "lech_b_s": round(lech * B.HOP / SR, 2), "muc_rms_tung_nguon_dbfs": D.LEVEL_DBFS, "nguoi_b": Bb["person"],
                            "nhom_f0": nhom, "f0_a_hz": f0[ia], "f0_b_hz": f0[ib], "delta_f0_hz": round(abs(f0[ia] - f0[ib]), 1),
                            "doan_giua_s": NC_CAT_S, "goc_a": [D.rel(A["wav_goc"]), A["sha_goc"]], "goc_b": [D.rel(Bb["wav_goc"]), Bb["sha_goc"]]},
                           {"noi_chong_pct_do": round(100 * do, 2), "loi_a_s": round(float(ma.sum()) * B.HOP / SR, 2),
                            "loi_b_s": round(float(mb.sum()) * B.HOP / SR, 2)})
    for m in g.man:                                                     # nguồn thật (lockbox: yt:<channel_id>), cờ ngoài phạm vi
        A = gb[m["src"]]
        m["meta"] = {**m["meta"], **{k: v for k, v in meta_goc(A, "nói chồng").items() if k not in ("level1", "level2", "edits")}}
    assert len({m["id"] for m in g.man}) == len(g.man)
    ghi_json(os.path.join(OUT_NC, "manifest.json"), g.man)
    ghi_json(os.path.join(OUT_NC, "cases.json"), g.cases)
    ghi_json(os.path.join(OUT_NC, "goc.json"), [{**b, "f0_trung_vi_hz": f0[b["id"]]} for b in goc])
    with open(os.path.join(OUT_NC, "provenance.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in g.prov)
    print(f"{len(g.man)} tệp → {D.rel(OUT_NC)}")
    print(collections.Counter((c["ca"], c["mong_doi"], c["ca_bien"]) for c in g.cases))


def the_bo(out: str, bo: str, la_gi: str, cach: str, nhan: str, han_che: str, bang: list) -> None:
    """README của bộ; phần «Đã kiểm» điền sau khi chạy kiem_bo / lockbox."""
    L = [f"# Thẻ bộ `{bo}`", "", f"- **Là gì:** {la_gi}",
         f"- **Ngày dựng:** {datetime.date.today().isoformat()} · **Ai làm:** Huấn (P1) duyệt 29/11 (NHAT_KY 2.49); mã do Claude Code (Claude Opus 5.5) viết.",
         f"- **Cách làm:** {cach}",
         "- **Nguồn + giấy phép:** gốc `p1_tunhien_v1` fold dev (YouTube, Creative Commons Attribution; kênh không chuyên), bỏ 24 kênh đã dùng ở "
         "`k1axes/p1_v1`; mỗi kênh một tệp. Từng tệp: `provenance.jsonl`.", f"- **Nguồn nhãn:** {nhan}",
         "- **Cờ:** mọi bản ghi `ngoai_pham_vi` (chỉ thử K1).", f"- **Hạn chế:** {han_che}",
         "- **Đã kiểm:** *(điền sau)*", "", "| ca | đáp án | số tệp |", "|---|---|---|"] + bang
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def readme() -> None:
    if os.path.exists(os.path.join(OUT_B4, "manifest.json")):
        cj = json.load(open(os.path.join(OUT_B4, "cases.json"), encoding="utf-8"))
        n = collections.Counter(m["ca"] for m in cj["files"])
        da = {c[0]: c[2]["dec"] + (" «" + c[2]["reason"] + "»" if c[2]["reason"] else "") for c in ca_b4()}
        the_bo(OUT_B4, BO_B4, "bộ chọn cho hàng Dải tần ≥ 6 kHz (ứng viên B4): băng hẹp thật (G.711 / AMR-NB nâng 16 kHz, ± ồn trắng) trên gốc có mẫu "
               "chạm toàn thang, cùng 2 ca đối chứng chặn oan. Bộ thiết kế của B4 là `k1axes/p1_v1`.",
               "`experts/P1/coverage/bo_chon_2911.py b4 build` (seed 2911) gọi `v6.coverage.k1_axes.build` với 7 ca của `k1_axes_edge`. Gốc đã có mẫu "
               "|x| ≥ 0,999 giữ nguyên (`dinh_tu_nhien`), gốc khác chuẩn hoá đỉnh về đúng 1,0 (`_nguon/`, `dinh_chuan_hoa`).",
               "đáp án theo cách dựng (G.711 / AMR-NB → luôn 04 «băng hẹp»; đối chứng: `rong_on` nhận, `bangtan_7k` theo `band_ratio_db` đo độc lập). "
               "Kiểm độc lập: `_kiem/do_doc_lap.jsonl` (`k1_axes.band_ratio_db` 6–7 / 1–3 kHz, xác nhận khi < −58 dB; mức ồn đo; "
               "số mẫu chạm toàn thang). Gốc dùng 20 s đầu (`CUT_S`).",
               "chạm toàn thang phần lớn do chuẩn hoá đỉnh (một bước xử lý hay gặp), không phải tự nhiên; ồn trắng phẳng, không phải ồn thật; "
               "chưa nghe tay.", [f"| {ca} | {da.get(ca, '–')} | {k} |" for ca, k in sorted(n.items())])
    if os.path.exists(os.path.join(OUT_NC, "manifest.json")):
        cs = json.load(open(os.path.join(OUT_NC, "cases.json"), encoding="utf-8"))
        n = collections.Counter((c["ca"], c["mong_doi"] + (" (ca biên)" if c["ca_bien"] else "")) for c in cs)
        the_bo(OUT_NC, BO_NC, "bộ chọn cho hàng Nói chồng ≤ 10 % (hướng O1). Bộ thiết kế là `p1_k1bosung_v1` (FLEURS, cặp cùng giới).",
               "`experts/P1/coverage/bo_chon_2911.py nc build` (seed 2911): hai kênh khác nhau cùng ngôn ngữ, cùng mức RMS −23 dBFS, trộn như "
               "`bo_sung_hang.py`. Cặp theo F0 trung vị đo bằng librosa pyin: «F0 xa» (i, i + n/2) và «F0 gần» (liền nhau) trong từng ngôn ngữ.",
               "tỉ lệ nói chồng là **số đo** trên từng nguồn trước khi trộn (`k1.speech_mask`, khác phương pháp với pyannote), "
               "`do_lai.noi_chong_pct_do`. Đo ≤ 7 % → không được cảnh báo · ≥ 15 % → phải cảnh báo · giữa → ca biên. ΔF0 ghi ở `tham_so`; "
               "**không gán nhãn giới tính**.",
               "lời nói tự nhiên nhưng hai người không thật sự hội thoại (trộn nhân tạo); nền hai bản ghi cộng lại; mỗi nguồn là đoạn giữa ≤ 12 s của gốc (`_nguon/`); chưa nghe tay.",
               [f"| {ca} | {md} | {k} |" for (ca, md), k in sorted(n.items())])
    print("README xong")


# ----------------------------------------------------------------------------- kiểm hàm thuần
def selftest() -> None:
    assert so_dinh(np.array([0.5, 0.999, -1.0, 0.9989])) == 2
    xa, gan = cap_f0({"a": 100, "b": 110, "c": 200, "d": 220})
    assert xa == [("a", "c"), ("b", "d")] and gan == [("a", "b"), ("c", "d")], (xa, gan)
    rng = np.random.default_rng(0)
    from scipy.signal import resample_poly
    w = rng.standard_normal(4 * SR)
    hep = resample_poly(resample_poly(w, 1, 2), 2, 1)                 # như thoại 8 kHz nâng 16 kHz
    bh, bw = P.K.band_ratio_db(hep, SR), P.K.band_ratio_db(w, SR)
    assert bh < HEP_DB < bw, (bh, bw)
    assert len(dau(np.zeros(30 * SR))) == int(P.K.CUT_S * SR) and len(giua(np.arange(20 * SR))) == int(NC_CAT_S * SR)
    assert giua(np.arange(20 * SR))[0] == 4 * SR
    t = np.arange(2 * SR) / SR
    assert abs(f0_trung_vi(0.3 * np.sin(2 * np.pi * 150 * t)) - 150) < 3
    ca = [c[0] for c in ca_b4()]
    assert len(set(ca)) == 7 and sum(c[2]["dec"] == "04" for c in ca_b4()) == 5, ca
    print("bo_chon_2911 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "selftest":
        selftest()
    elif a[0] == "goc":
        for b in chon_goc():
            print(b["id"], b["person"], b["do_dai_s"], "tự nhiên" if b["dinh_tu_nhien"] else "")
    elif a[0] == "b4":
        {"build": b4_build, "kiem": b4_kiem, "readme": readme, "run": lambda: b4_run(a[2]), "so": lambda: b4_so(a[2], a[3])}[a[1]]()
    elif a[0] == "nc":
        install_nc()
        {"build": nc_build, "kiem": B.kiem, "run": B.run, "tom": lambda: print(B.tom()), "readme": readme}[a[1]]()
    else:
        raise SystemExit(__doc__)
