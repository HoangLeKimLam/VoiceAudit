"""Thí nghiệm ngưỡng «quá nhỏ» −40 dBFS (NHAT_KY 2.34, luật chốt trước). Huấn duyệt 26/11.
  Q  = AMI naten tầng gốc, mức lời K1 đã lưu < −40 dBFS, nhân mức về −26 dBFS (đỉnh chặn 0,99) rồi chạy pipeline.
  C  = AMI naten tầng gốc, mức lời K1 đã lưu ≥ −36 dBFS, chạy nguyên bản.
  C6 = 10 tệp đầu của C, +6 dB (nếu đỉnh cho phép): kiểm bất biến theo mức của bộ phát hiện (XLS-R do_normalize = true).
Tệp nhân mức ghi ở .tmp_v6/thi_nghiem_muc/ (không sửa bản gốc, không vào bộ dữ liệu). Cùng pipeline / định tuyến fold như e2e_test.
Ra .tmp_v6/results/thu_muc_ami_2611.json (chạy tiếp được) và THU_MUC_AMI_2611.md.

  .venv/Scripts/python.exe experts/P1/coverage/thu_muc_ami.py selftest | chon | run | tom
"""
from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from v6.product import e2e_test as E  # noqa: E402

DIR = os.path.join(ROOT, ".tmp_v6", "thi_nghiem_muc")
DS = os.path.join(DIR, "danh_sach.json")
OUT, MD = os.path.join(E.RES, "thu_muc_ami_2611.json"), os.path.join(E.RES, "THU_MUC_AMI_2611.md")
DICH, Q_MAX, C_MIN, N_KIND, N_INV, PEAK = -26.0, -40.0, -36.0, 8, 10, 0.99


def muc(e: dict) -> float | None:
    k = (e["meta"].get("k1") or {}).get("kenh") or [{}]
    v = [c.get("am_luong_dbfs") for c in k if c.get("am_luong_dbfs") is not None]
    return max(v) if v else None


def he_so(lvl: float, peak: float, dich: float = DICH) -> tuple:
    """(hệ số nhân, có bị chặn đỉnh không)."""
    g = 10 ** ((dich - lvl) / 20)
    return (PEAK / peak, True) if peak * g > PEAK else (g, False)


def lay(entries: list, rng: random.Random) -> list:
    by = defaultdict(list)
    for e in sorted(entries, key=lambda e: e["id"]):
        by[e["kind"]].append(e)
    out = []
    for k in sorted(by):
        rng.shuffle(by[k])
        out += by[k][:N_KIND]
    return out


def chon() -> None:
    """Chọn mẫu, KIỂM danh sách rồi mới ghi tệp nhân mức."""
    import soundfile as sf
    if os.path.exists(DS):
        raise SystemExit(f"Đã có {DS}; không ghi đè")
    man = json.load(open(os.path.join(ROOT, "data_labels", "v6", "naten", "manifest.json"), encoding="utf-8"))
    ok, _ = E.eligible(man, "naten", ("goc",))
    ami = [e for e in ok if str(e["meta"].get("source")) == "ami" and muc(e) is not None]
    rng = random.Random(8)
    Q = lay([e for e in ami if muc(e) < Q_MAX], rng)
    C = lay([e for e in ami if muc(e) >= C_MIN], rng)
    ids = [e["id"] for e in Q + C]
    assert len(ids) == len(set(ids)) and Q and C, "trùng id hoặc nhóm rỗng"
    viec = []
    for nhom, ds_, dich in (("Q", Q, DICH), ("C6", sorted(C, key=lambda e: e["id"])[:N_INV], None)):
        for e in ds_:
            src = os.path.join(E.V4, e["wav"])
            info = sf.info(src)
            assert info.samplerate == 16000 and info.channels == 1, (e["id"], info)
            y, _ = sf.read(src, dtype="float32")
            pk = float(np.max(np.abs(y)))
            g, cap = he_so(muc(e), pk) if dich is not None else he_so(0.0, pk, 6.0)
            viec.append((nhom, e, src, os.path.join(DIR, nhom, e["id"] + ".wav"), g, cap))
    assert len({v[3] for v in viec}) == len(viec)
    rows = []
    for nhom, e, src, dst, g, cap in viec:
        y, sr = sf.read(src, dtype="float32")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sf.write(dst, np.clip(y * g, -1, 1), sr, subtype="PCM_16")
        rows.append({"nhom": nhom, "id": e["id"], "wav": dst, "muc_luu": muc(e), "he_so_db": round(20 * np.log10(g), 2), "chan_dinh": cap})
    rows += [{"nhom": "C", "id": e["id"], "wav": os.path.join(E.V4, e["wav"]), "muc_luu": muc(e), "he_so_db": 0.0, "chan_dinh": False} for e in C]
    json.dump(rows, open(DS, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({n: sum(r["nhom"] == n for r in rows) for n in ("Q", "C", "C6")}, "chặn đỉnh:", sum(r["chan_dinh"] for r in rows))


def run() -> None:
    from v6.boundary import detect as D
    from v6.product.pipeline import Product
    import voiceaudit_v9 as V9
    man = {e["id"]: e for e in json.load(open(os.path.join(ROOT, "data_labels", "v6", "naten", "manifest.json"), encoding="utf-8"))}
    S = sorted(json.load(open(DS, encoding="utf-8")), key=lambda r: (D.person_fold(man[r["id"]]["meta"]), r["nhom"], r["id"]))
    done = {(r["nhom"], r["id"]): r for r in json.load(open(OUT, encoding="utf-8"))["rows"]} if os.path.exists(OUT) else {}
    a = SimpleNamespace(op="F", oracle_lang=False, k1x=True, pdf=False, threads=4)
    P = Product(None, None, None, "thresholds_v9F.json", True, a.threads, fold=D.person_fold(man[S[0]["id"]]["meta"]), switchable=True, strict=True)
    V9._PRODUCT[(a.op, True, a.threads, P.bound, P.reg, P.heads_tag)] = P
    last, orig = {}, P.analyse

    def capture(*x, **kw):
        last["r"] = orig(*x, **kw)
        return last["r"]
    P.analyse = capture
    rows = list(done.values())
    for k, s in enumerate(S):
        if (s["nhom"], s["id"]) in done:
            continue
        e = {**man[s["id"]], "wav": s["wav"]}
        P.set_fold(D.person_fold(e["meta"]))
        r = E.run_one(V9, P, "naten", e, os.path.join(DIR, "ra", s["nhom"], s["id"]), a, last)
        rows.append({**s, **r})
        if (k + 1) % 10 == 0 or k + 1 == len(S):
            json.dump({"rows": rows}, open(OUT + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, default=float)
            os.replace(OUT + ".tmp", OUT)
            print(f"{k + 1}/{len(S)}", flush=True)


def tom() -> None:
    R = [r for r in json.load(open(OUT, encoding="utf-8"))["rows"] if "error" not in r]
    f = lambda k, n: f"{k}/{n} = {100 * k / max(n, 1):.1f} % ({100 * E.wilson(k, n)[0]:.1f}–{100 * E.wilson(k, n)[1]:.1f})"  # noqa: E731
    L = ["# Thí nghiệm ngưỡng «quá nhỏ» −40 dBFS trên AMI (NHAT_KY 2.34)", "",
         "| nhóm | n | đúng nhãn (got = exp) | ra 04 | đúng nhãn trên tệp không 04 | lý do 04 |", "|---|---|---|---|---|---|"]
    for n in ("Q", "C", "C6"):
        g = [r for r in R if r["nhom"] == n]
        k4 = [r for r in g if r["got"] == "04"]
        why = defaultdict(int)
        for r in k4:
            for x in (r.get("k1_reasons") or []) + (r.get("why04") or []):
                why[str(x)[:40]] += 1
        L.append(f"| {n} | {len(g)} | {f(sum(r['got'] == r['exp'] for r in g), len(g))} | {len(k4)} | "
                 f"{f(sum(r['got'] == r['exp'] for r in g if r['got'] != '04'), len(g) - len(k4))} | {dict(why)} |")
    L += ["", "## Theo đáp án", "", "| nhóm | exp | n | đúng |", "|---|---|---|---|"]
    for n in ("Q", "C"):
        for x in ("01", "02", "03"):
            g = [r for r in R if r["nhom"] == n and r["exp"] == x]
            L.append(f"| {n} | {x} | {len(g)} | {f(sum(r['got'] == x for r in g), len(g))} |")
    c = {r["id"]: r for r in R if r["nhom"] == "C"}
    inv = [(r, c[r["id"]]) for r in R if r["nhom"] == "C6" and r["id"] in c]
    kh = [r["id"] for r, b in inv if (r["got"], json.dumps(r.get("head"), sort_keys=True)) != (b["got"], json.dumps(b.get("head"), sort_keys=True))]
    L += ["", f"## Kiểm bất biến (+6 dB): {len(inv) - len(kh)}/{len(inv)} khớp nhãn và đầu ca tệp" + (f"; lệch: {kh}" if kh else ""),
          "", f"Mức lời K1 đã lưu của Q: {sorted(r['muc_luu'] for r in R if r['nhom'] == 'Q')[:3]} … ; chặn đỉnh: {sum(r['chan_dinh'] for r in R if r['nhom'] == 'Q')}"]
    open(MD, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def selftest() -> None:
    g, cap = he_so(-46.0, 0.01)
    assert abs(20 * np.log10(g) - 20.0) < 1e-6 and not cap
    g, cap = he_so(-46.0, 0.2)
    assert cap and abs(g * 0.2 - PEAK) < 1e-9
    es = [{"id": f"x{i}", "kind": "a" if i < 10 else "b"} for i in range(12)]
    s = lay(es, random.Random(8))
    assert len(s) == N_KIND + 2 and len({e["id"] for e in s}) == len(s)
    assert muc({"meta": {"k1": {"kenh": [{"am_luong_dbfs": -45.0}, {"am_luong_dbfs": -41.0}]}}}) == -41.0
    print("thu_muc_ami selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"chon": chon, "run": run, "tom": tom, "selftest": selftest}[sys.argv[1]]()
