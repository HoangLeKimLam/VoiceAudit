# -*- coding: utf-8 -*-
"""sinh_o 15/11 — sinh cac o phu P4 khong can nguoi (PHU_DU_LIEU_P4_1211 §6: B1, B2, B3, B4, B5, B6, B9). Nhan = cach tao tep (§2.2 loai 1).
Bo (data_labels/v6/...):
  p4_haikenh               B1: «giong het» (tep mono da sua / that cua natvi, naten -> 2 kenh trung tung mau) + «hai micro» EN THAT
                           (AMI: trai = Mix-Headset, phai = Array1-01 cung buoi hop, CC BY 4.0), sua mot kenh / ca hai kenh
  p4_haimicro_vi_mophong   B1 vi: MO PHONG hai micro (cung phong pyroomacoustics, 2 vi tri, 2 dap ung thiet bi) tu tep mono natvi
  p4_vitri_gan             B2: 3 cho sua trong mot khuc 16 s; B3: 2 cho sua cach < 1 s (ca 2 cho xoa)
  p4_sau_sua               B4 nhac / TV nen 5-10 % nang luong; B5 muc -40..-26 dBFS, cat dinh <= 1 %, toc do +-5 %; B6 AMR-WB DTX — ap SAU khi sua
  p4_trung_loi             B9: thay mot tu bang CHINH tu do lay o cho khac cung ban ghi (moc tu ASR cua hosts)
  .venv/bin/python -X utf8 -B -m experts.P4.thay_nguoi.sinh_o.sinh_o <bo> [--seed 0]"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

from experts.P4.thay_nguoi.sinh_o import loi as L

SR, BASE = L.SR, L.BASE
V6 = os.path.join(BASE, "data_labels", "v6")
OPS = ("xoa", "thay", "chen")
KIND = {"xoa": "xoa_loi", "thay": "ghep_thay", "chen": "ghep_chen"}
AMI_RAW = "data/ami_hai_micro/raw"
NGAY = "2026-11-15"


# ---------------- nguon ----------------
def guard():
    sys.path.insert(0, BASE)
    from v6.data.lockbox import Guard
    return Guard(set_name="natvi", allow_unknown_ids=True)


def nguon(lang: str, kinds=("nguyen_ban", "nguyen_ban_vsasv")) -> list[dict]:
    """Ban ghi natvi / naten cfg goc, khong VSS, khong co, khong tap khoa (v2 + meta.lockbox cu + AMI TS3003), co wav."""
    s = {"vi": "natvi", "en": "naten"}[lang]
    g = guard()
    out = []
    for r in json.load(open(os.path.join(V6, s, "manifest.json"), encoding="utf-8")):
        m = r["meta"]
        if r["cfg"] != "goc" or r["kind"] not in kinds or m.get("source") == "vss" or "TS3003" in str(m.get("host_file")):
            continue
        if any(m.get(f) for f in ("tam_loai", "chinh_sach", "ngoai_pham_vi", "lockbox")) or g.why(r):
            continue
        w = os.path.normpath(os.path.join("data_labels", "realistic_v4", r["wav"]))
        if os.path.exists(os.path.join(BASE, w)):
            out.append({"id": r["id"], "wav": w, "meta": m, "kind": r["kind"]})
    return out


def theo_nguoi(src: list[dict]) -> dict:
    d = collections.defaultdict(list)
    for s in src:
        d[s["meta"]["person"]].append(s)
    return d


def xoay_vong(src: list[dict], rng) -> list[dict]:
    """Thu tu rai deu nguoi noi: lan luot moi nguoi mot tep."""
    by = theo_nguoi(src)
    ks = list(by); rng.shuffle(ks)
    for k in ks:
        rng.shuffle(by[k])
    out, i = [], 0
    while any(by.values()):
        k = ks[i % len(ks)]; i += 1
        if by[k]:
            out.append(by[k].pop())
    return out


def meta_goc(m: dict, **kw) -> dict:
    keep = ("lang", "source", "person", "speaker", "host_file", "orig_text", "host_info")
    out = {k: m[k] for k in keep if k in m}
    out.update(thiet_bi="khong_ro (kho nghien cuu)", ung_dung="khong", kenh="goc", giu_kin=False, so_nguoi_noi=1, hai_kenh=False, cho_noi=[],
               muc_che_giau="", thu_thuat=["bien_o_khoang_lang", "fade_10_50ms", "lech_am_luong_2db"], source_edit="sinh_o_1115",
               nguoi_lam="Claude agent sinh_o (ma, khong sua tay)", ngay=NGAY)
    out.update(kw)
    return out


def ghi(SET: str, rid: str, kind: str, y: np.ndarray, meta: dict, recs: list) -> None:
    eds = meta.setdefault("edits", [])
    meta["level2"] = sorted({e["level2"] for e in eds})
    meta["level1"] = ["03_ghep_chen"] if eds else ["01_nguyen_ban"]
    meta["do_dai_s"] = round(len(y) / SR, 3)
    d = os.path.join(V6, SET, kind); os.makedirs(d, exist_ok=True)
    sf.write(os.path.join(d, rid + ".wav"), np.clip(y, -1, 1), SR, subtype="PCM_16")
    recs.append({"id": rid, "kind": kind, "cfg": meta.get("kenh", "goc"), "src": meta.get("nguon_id", rid),
                 "wav": f"../v6/{SET}/{kind}/{rid}.wav", "meta": meta})


def xuat(SET: str, recs: list, readme: str, truc) -> None:
    json.dump(recs, open(os.path.join(V6, SET, "manifest.json"), "w", encoding="utf-8"), ensure_ascii=False)
    c, p = collections.Counter(), collections.defaultdict(set)
    for r in recs:
        m = r["meta"]
        ops = sorted({e["op"] for e in m["edits"]}) or ["that"]
        for op in ops:
            k = (truc(r), m["lang"], op); c[k] += 1; p[k].add(m["person"])
    rows = ["| ô | ngôn ngữ | thao tác | tệp | người | đạt |", "|---|---|---|---|---|---|"]
    rows += [f"| {k[0]} | {k[1]} | {k[2]} | {c[k]} | {len(p[k])} | {'ĐẠT' if c[k] >= 10 and len(p[k]) >= 5 else ('—' if k[2] == 'that' else 'THIẾU')} |"
             for k in sorted(c)]
    open(os.path.join(V6, SET, "README.md"), "w", encoding="utf-8").write(readme.strip() + "\n\n## Số tệp / người theo ô\n\n" + "\n".join(rows) + "\n")
    print(SET, len(recs), "ban ghi"); print("\n".join(rows))


# ---------------- chon thao tac (mono, giay) ----------------
def chon_donor(rng, dbds, lo=0.2, hi=4.0, cam=()):
    return L.chon_doan(dbds, lo, hi, rng, cam=cam)


def op_don(op, rng, bds, xk, dk, dbds, cam=(), lim=None, s_off=0.0, d_off=0.0, gain=None):
    """Mot thao tac {op, a, b, dk, da, dn, g} (mau tuyet doi). lim = (xoa_hi, thay_hi, donor_hi)."""
    xh, th, dh = lim or (2.5, 3.0, 4.0)
    if op == "xoa":
        ab = L.chon_doan(bds, 0.15, xh, rng, cam=cam)
        return None if ab is None else {"op": "xoa", "a": int((ab[0] + s_off) * SR), "b": int((ab[1] + s_off) * SR), "_ab": ab}
    cd = chon_donor(rng, dbds, 0.2, dh, cam=cam if dk == xk else ())
    if cd is None:
        return None
    if op == "thay":
        ab = L.chon_doan(bds, 0.15, th, rng, cam=list(cam) + ([cd] if dk == xk else []))
    else:
        cand = [b for b in bds if all(b + 0.3 <= u or b >= v + 0.3 for u, v in list(cam) + ([cd] if dk == xk else []))]
        ab = (float(rng.choice(cand)),) * 2 if cand else None
    if ab is None:
        return None
    g = gain if gain is not None else 10 ** (rng.uniform(-2, 2) / 20)
    return {"op": op, "a": int((ab[0] + s_off) * SR), "b": int((ab[1] + s_off) * SR), "dk": dk,
            "da": int((cd[0] + d_off) * SR), "dn": int((cd[1] - cd[0]) * SR), "g": float(g), "_ab": ab}


def donor_cho(s, by, rng):
    """Donor = tep khac cung nguoi (neu co), khong thi chinh tep do."""
    ds = [d for d in by[s["meta"]["person"]] if d["id"] != s["id"]]
    return (ds[int(rng.integers(len(ds)))], "ban_ghi_khac") if ds else (s, "cung_ban_ghi")


def gan_donor(E, ops, d, where):
    for e, o in zip(E, sorted(ops, key=lambda o: o["a"])):
        if o["op"] != "xoa":
            e.update(donor_file=d["id"], donor_where=where, donor_person=d["meta"]["person"])


# ---------------- B1 ----------------
def b1_giong_het(rng, recs, SET):
    KS = {"xoa": ("xoa_loi", "xoa_loi_ky", "xoa_loi_vung"), "thay": ("ghep_thay", "ghep_thay_ky", "ghep_thay_vung"),
          "chen": ("ghep_chen", "ghep_chen_ky", "ghep_chen_vung")}
    for lang in ("vi", "en"):
        for op, ks in list(KS.items()) + [("that", ("nguyen_ban", "nguyen_ban_vsasv"))]:
            src = [s for s in nguon(lang, ks) if all(e.get("level2") == "03_ghep_giong_that" for e in s["meta"].get("edits") or [])]
            for s in xoay_vong(src, rng)[: 20 if op == "that" else 30]:
                x = L.doc(s["wav"])[:, 0]
                eds = [dict(e, ben="ca_hai") for e in s["meta"].get("edits") or []]
                muc = s["meta"].get("muc_che_giau") or ("ky" if s["kind"].endswith("_ky") else "vung" if s["kind"].endswith("_vung") else "")
                m = meta_goc(s["meta"], edits=eds, hai_kenh="giong_het", muc_che_giau=muc, nguon_id=s["id"], nguon_mono=s["wav"],
                             thu_thuat=["hai_kenh_giong_het_tu_mono"], o="B1_giong_het",
                             cach_lam="nhan doi tep mono natvi/naten (da sua boi bo sinh nhom, P0) thanh 2 kenh trung tung mau; edits giu nguyen, ben = ca_hai")
                ghi(SET, f"p4hk_gh_{s['id']}", s["kind"], np.stack([x, x], 1), m, recs)


def cat_ban_do(P, n):
    """Cat ban do manh cho tong do dai = n mau."""
    out, t = [], 0
    for p in P:
        if t >= n:
            break
        q = list(p); q[3] = min(p[3], n - t); t += q[3]
        if q[3] < p[3]:
            q[6] = 0.0
        out.append(q)
    return out


def ghi_2kenh(SET, rid, kind, P0, P1, E, m, recs):
    y0, y1 = L.lam(P0), L.lam(P1)
    n = min(len(y0), len(y1))
    if any(e["end"] > n / SR - 0.05 for e in E):
        return False
    P0, P1 = cat_ban_do(P0, n), cat_ban_do(P1, n)
    m.update(edits=E, ban_do={"0": P0, "1": P1})
    ghi(SET, rid, kind, np.stack([y0[:n], y1[:n]], 1), m, recs)
    return True


def b1_ami(rng, recs, SET, n_moi=2):
    meets = sorted({os.path.basename(p).split(".")[0] for p in glob.glob(os.path.join(BASE, AMI_RAW, "*.Array1-01.wav"))
                    if os.path.exists(p.replace("Array1-01", "Mix-Headset"))})
    meets = [mt for mt in meets if not mt.startswith("TS3003")]
    print("AMI:", meets)
    for mt in meets:
        Hp, Ap = f"{AMI_RAW}/{mt}.Mix-Headset.wav", f"{AMI_RAW}/{mt}.Array1-01.wav"
        H = L.doc(Hp)[:, 0]
        N = min(len(H), len(L.doc(Ap)))
        jobs = [("that", None)] * 2 + [(mode, op) for mode in ("mot_kenh", "ca_hai") for op in OPS for _ in range(n_moi)]
        t0, LENS = 30.0, (12, 16, 20, 30, 45, 60)
        for j, (mode, op) in enumerate(jobs):
            for _thu in range(6):
                wl = LENS[(j + _thu) % len(LENS)]
                w0, w1 = int(t0 * SR), int((t0 + wl) * SR)
                if w1 > N - 60 * SR:
                    break
                t0 += wl + 3
                bds = [b + w0 / SR for b in L.ranh_gioi(H[w0:w1])]
                m = meta_goc({"lang": "en", "source": "ami", "person": f"ami:{mt[:6]}", "speaker": f"ami:{mt}", "host_file": f"{mt}@{w0 / SR:.2f}"},
                             recording=mt, license="CC BY 4.0", nguon_tai_ve=f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{mt}/audio/",
                             thiet_bi="trai: AMI Mix-Headset (tron 4 micro cai dau); phai: AMI Array1-01 (micro 1 cua mang ban 1)",
                             hai_kenh="hai_micro", so_nguoi_noi=4, window_t0=round(w0 / SR, 2), o="B1_hai_micro_that",
                             ghi_chu_so_nguoi="so nguoi cua buoi hop AMI (4); cua so co the it nguoi noi hon")
                if mode == "that":
                    ghi_2kenh(SET, f"p4hk_ami_that_{mt}_{j:02d}", "nguyen_ban", [[Hp, 0, w0, w1 - w0, 1.0, 0, 0]], [[Ap, 0, w0, w1 - w0, 1.0, 0, 0]],
                              [], m, recs)
                    break
                dz = int(rng.uniform(0, N / SR - 80)) * SR                      # vung donor: 12 s cung buoi hop, cach cua so > 30 s
                if abs(dz - w0) < (wl + 45) * SR:
                    continue
                dbds = [b + dz / SR for b in L.ranh_gioi(H[dz:dz + 12 * SR])]
                ben = "ca_hai" if mode == "ca_hai" else ("trai", "phai")[j % 2]
                k = Ap if ben == "phai" else Hp
                o = op_don(op, rng, bds, "x", k, dbds)
                if o is None:
                    continue
                fm = float(rng.uniform(10, 50))
                P, E = L.ke_hoach(k, 0, w0, w1, [o], fm)
                if E[0]["end"] > wl - 0.5:
                    continue
                for e in E:
                    e.update(ben=ben, donor_file=None if op == "xoa" else f"ami:{os.path.basename(k)}", donor_where=None if op == "xoa" else "cung_ban_ghi_khac_doan",
                             donor_person=None if op == "xoa" else f"ami:{mt[:6]}")
                if ben == "ca_hai":
                    P0, P1 = P, [[Ap if q[0] == Hp else q[0], *q[1:]] for q in P]
                elif ben == "trai":
                    P0, P1 = P, [[Ap, 0, w0, w1 - w0, 1.0, 0, 0]]
                else:
                    P0, P1 = [[Hp, 0, w0, w1 - w0, 1.0, 0, 0]], P
                m["sua_kenh"] = mode
                if ghi_2kenh(SET, f"p4hk_ami_{mode}_{KIND[op]}_{mt}_{j:02d}", KIND[op], P0, P1, E, m, recs):
                    break


def b1_vi_mophong(rng, SET, n=30):
    recs = []
    src = [s for s in xoay_vong(nguon("vi"), rng) if L.doc(s["wav"]).shape[0] >= 4 * SR]
    jobs = [(mode, op) for _ in range(n) for mode in ("mot_kenh", "ca_hai") for op in OPS]
    for j, s in enumerate(src):
        if not jobs:
            break
        mode, op = jobs[0]
        x = L.doc(s["wav"])[:, 0]
        hA, hB, info = L.rir2(float(rng.uniform(0.2, 0.6)), rng, float(rng.uniform(1.2, 2.5)))
        gB = 10 ** (rng.uniform(-6, -2) / 20)
        y = np.stack([L.thiet_bi(L.vang(x, hA), "A"), L.thiet_bi(L.vang(x, hB), "B") * gB], 1)
        y *= np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-12))
        y = y / max(1.0, np.abs(y).max() / 0.99)
        mp = {**info, "thiet_bi_a": "HPF 100 Hz (dien thoai dat ban)", "thiet_bi_b": "bang 200-5000 Hz, nghieng -2 dB/oct (may thu xa)",
              "gain_b_db": round(20 * np.log10(gB), 2), "cong_cu": "pyroomacoustics 0.10.1 ShoeBox 2 micro + scipy"}
        base = dict(thiet_bi="MO PHONG: trai = thiet bi A (0,5 m), phai = thiet bi B (xa hon), cung phong", hai_kenh="hai_micro", mo_phong=True,
                    mo_phong_hai_micro=mp, nguon_id=s["id"], nguon_mono=s["wav"])
        cid = f"p4hmv_that_{s['id']}"
        ghi(SET, cid, "nguyen_ban", y, meta_goc(s["meta"], o="B1_hai_micro_mophong", **base), recs)
        cp = f"data_labels/v6/{SET}/nguyen_ban/{cid}.wav"
        bds = L.ranh_gioi(L.doc(cp)[:, 0])
        ben = "ca_hai" if mode == "ca_hai" else ("trai", "phai")[j % 2]
        c = 1 if ben == "phai" else 0
        o = op_don(op, rng, bds, "x", "x", bds, lim=(2.0, 2.0, 2.0))
        if o is None:
            continue
        o["dk"] = cp
        fm = float(rng.uniform(10, 50))
        P, E = L.ke_hoach(cp, c, 0, L.doc(cp).shape[0], [o], fm)
        for e in E:
            e.update(ben=ben, donor_file=None if op == "xoa" else cid, donor_where=None if op == "xoa" else "cung_ban_ghi",
                     donor_person=None if op == "xoa" else s["meta"]["person"])
        N = L.doc(cp).shape[0]
        if ben == "ca_hai":
            P0, P1 = [[q[0], 0, *q[2:]] for q in P], [[q[0], 1, *q[2:]] for q in P]
        elif ben == "trai":
            P0, P1 = P, [[cp, 1, 0, N, 1.0, 0, 0]]
        else:
            P0, P1 = [[cp, 0, 0, N, 1.0, 0, 0]], P
        m = meta_goc(s["meta"], o="B1_hai_micro_mophong", sua_kenh=mode, **base)
        m["nguon_id"] = cid
        if ghi_2kenh(SET, f"p4hmv_{mode}_{KIND[op]}_{s['id']}", KIND[op], P0, P1, E, m, recs):
            jobs.pop(0)
    xuat(SET, recs, f"""
# {SET} — MÔ PHỎNG hai micro tiếng Việt (KHÔNG phải ghi âm hai thiết bị thật)

- **Ô:** B1 «hai micro một cảnh» tiếng Việt (PHU_DU_LIEU_P4_1211 §6), sửa **một kênh** (`ben` = `trai` / `phai`) và **cả hai kênh** (`ben` = `ca_hai`).
- **Vì sao mô phỏng:** không có nguồn tiếng Việt thật ghi bằng hai micro cùng cảnh, và không thể tự thu (không có người / thiết bị). Tệp «thật» (`nguyen_ban`) ở đây là **bản gốc mô phỏng** chứ không phải 01 thật.
- **Nguồn:** tệp `nguyen_ban` natvi (celeb, vox, vsasv; không VSS, không cờ, sạch tập khoá v2). Giấy phép theo kho gốc, chỉ dùng nội bộ.
- **Cách làm:** một phòng pyroomacoustics (ShoeBox, RT60 0,2–0,6 s), một nguồn, hai micro (A cách 0,5 m, B cách 1,2–2,5 m → trễ tự nhiên theo hình học, ghi `meta.mo_phong_hai_micro.tre_b_ms`). Kênh trái = A qua HPF 100 Hz; kênh phải = B qua băng 200–5000 Hz, nghiêng −2 dB/oct, −2…−6 dB. Sau đó **sửa bằng mã** (bản chép thuật toán `mo_phong_audacity`: cắt ở biên khoảng lặng webrtcvad, fade 10–50 ms, ±2 dB; donor là đoạn khác của cùng bản ghi, cùng kênh). Sửa một kênh làm hai kênh lệch nhau sau chỗ sửa; tệp cắt về độ dài kênh ngắn hơn.
- **Nhãn:** từ mã sinh (§2.2 loại 1). Bản đồ mảnh trong `meta.ban_do` → `kiem_o.py` dựng lại từng mẫu từ tệp gốc mô phỏng và so chỗ nối với `edits`.
- **Trường §1.7:** `hai_kenh = hai_micro`, `edits[].ben`, `mo_phong = true`, `giu_kin = false`, `so_nguoi_noi = 1`, `cho_noi = []`, `muc_che_giau` trống (= vừa), `thu_thuat`, `edits[].tool / tool_version / params`.
- **Nghe:** không nghe tai người. Kiểm bằng mã (`kiem_o.py`, kết quả ở `meta.kiem_o`).
- Làm: agent `sinh_o` (Claude), {NGAY}, mã `experts/P4/thay_nguoi/sinh_o/sinh_o.py b1vi`.
""", lambda r: f"hai micro MÔ PHỎNG — {r['meta'].get('sua_kenh', 'that')}")


def b1(rng):
    SET = "p4_haikenh"; recs = []
    b1_giong_het(rng, recs, SET)
    b1_ami(rng, recs, SET)
    xuat(SET, recs, f"""
# {SET} — tệp hai kênh (B1): «giống hệt» vi / en + «hai micro» tiếng Anh THẬT (AMI)

**1. Hai kênh giống hệt** (`meta.hai_kenh = giong_het`, `o = B1_giong_het`): tệp mono của natvi / naten (cfg `goc`, không VSS, không cờ, sạch tập khoá) nhân đôi thành 2 kênh trùng từng mẫu. Tệp sửa giữ nguyên `edits` của bộ sinh nhóm (P0) và thêm `ben = ca_hai`; `muc_che_giau` lấy theo `kind` (`_ky`, `_vung`). Có cả tệp thật (01). Nguồn: VoxVietnam / Vietnam-Celeb / VSASV (vi), VoxPopuli / EdAcc / AMI-ihm (en), giấy phép theo kho, nội bộ.

**2. Hai micro một cảnh, tiếng Anh, ghi âm THẬT** (`hai_kenh = hai_micro`, `o = B1_hai_micro_that`): AMI Meeting Corpus (CC BY 4.0, https://groups.inf.ed.ac.uk/ami/), cùng buổi họp: kênh trái = `Mix-Headset` (trộn 4 micro cài đầu), kênh phải = `Array1-01` (micro 1 của mảng bàn 1). Hai tệp đồng bộ sẵn (cùng độ dài). Bỏ series TS3003 (tập khoá v1). Mỗi buổi họp một nhóm `person = ami:<series>`. Cửa sổ liền 12–60 s, bỏ 30 s đầu.
- Sửa **một kênh** (`sua_kenh = mot_kenh`, `ben` = `trai` hoặc `phai`): chỉ kênh đó bị sửa, kênh kia nguyên. Sau chỗ sửa hai kênh lệch nhau (như sửa một track trong Audacity); tệp cắt về kênh ngắn hơn.
- Sửa **cả hai kênh** (`ben = ca_hai`): cùng thao tác, cùng mốc, donor lấy cùng thời điểm ở cả hai kênh.
- Thao tác: bản chép thuật toán `mo_phong_audacity` (cắt ở biên khoảng lặng webrtcvad 30 ms trên kênh headset, fade 10–50 ms, ±2 dB); donor = đoạn 0,2–4 s cùng buổi họp, cách cửa sổ > 30 s.
- `so_nguoi_noi = 4` là số người của buổi họp, cửa sổ có thể ít hơn.

**Nhãn:** từ mã sinh (§2.2 loại 1). `meta.ban_do` (bản đồ mảnh) → `kiem_o.py` dựng lại tệp từ nguồn, so từng mẫu và so chỗ nối với `edits`. Kết quả ở `meta.kiem_o`.
**Nghe:** không nghe tai người — chỉ kiểm bằng mã.
**Trường §1.7:** `hai_kenh`, `edits[].ben`, `thiet_bi`, `ung_dung`, `kenh`, `giu_kin = false`, `so_nguoi_noi`, `cho_noi = []`, `muc_che_giau`, `thu_thuat`, `edits[].tool / tool_version / params`.
Làm: agent `sinh_o` (Claude), {NGAY}, `experts/P4/thay_nguoi/sinh_o/sinh_o.py b1`; tải AMI: `tai_ami.sh`.
""", lambda r: f"{r['meta']['hai_kenh']} — {r['meta'].get('sua_kenh', 'giong_het' if r['meta']['hai_kenh'] == 'giong_het' else 'that')}")


# ---------------- B2, B3 ----------------
def b23(rng):
    SET = "p4_vitri_gan"; recs = []
    for lang in ("vi", "en"):
        src = nguon(lang); by = theo_nguoi(src)
        order = xoay_vong(src, rng)
        for kieu, n_can in (("ba_cho_mot_khuc_16s", 30), ("hai_cho_cach_duoi_1s", 30)):
            dem = collections.Counter(); i = 0
            pool = [s for s in order if (L.doc(s["wav"]).shape[0] >= (6 if kieu.startswith("ba") else 3.5) * SR)]
            while min(dem[o] for o in OPS) < n_can and i < 6 * len(pool):
                s = pool[i % len(pool)]; i += 1
                op = min(OPS, key=lambda o: dem[o])
                x = L.doc(s["wav"])[:, 0]; bds = L.ranh_gioi(x)
                d, where = donor_cho(s, by, rng)
                dbds = L.ranh_gioi(L.doc(d["wav"])[:, 0])
                ops = ba_cho(op, rng, bds, s["wav"], d["wav"], dbds) if kieu.startswith("ba") else hai_cho(op, rng, bds, s["wav"], d["wav"], dbds)
                if not ops:
                    continue
                fm = float(rng.uniform(10, 50))
                P, E = L.ke_hoach(s["wav"], 0, 0, len(x), ops, fm)
                pts = [e.get("joint", (e["start"] + e["end"]) / 2) for e in E]
                if kieu.startswith("ba"):
                    k = int(min(pts) // 14)
                    if not max(pts) <= 14 * k + 16:
                        continue
                    kc = {"khuc_16s": k, "tam_cho_sua_s": [round(p, 3) for p in pts]}
                else:
                    iv = [(e["joint"], e["joint"]) if e["op"] == "xoa_loi" else (e["start"], e["end"]) for e in E]
                    gap = iv[1][0] - iv[0][1]
                    if not 0.05 <= gap < 1.0:
                        continue
                    kc = {"khoang_cach_s": round(gap, 3)}
                gan_donor(E, ops, d, where)
                m = meta_goc(s["meta"], edits=E, ban_do={"0": P}, nguon_id=s["id"], o="B2" if kieu.startswith("ba") else "B3", vi_tri=kieu, **kc)
                ghi(SET, f"p4vg_{kieu[:3]}_{KIND[op]}_{s['id']}_{i}", KIND[op], L.lam(P), m, recs)
                dem[op] += 1
    xuat(SET, recs, f"""
# {SET} — vị trí chỗ sửa: 3 chỗ trong một khúc 16 s (B2) và 2 chỗ cách < 1 s (B3)

- **Nguồn:** `nguyen_ban` natvi / naten (cfg `goc`, không VSS, không cờ, sạch tập khoá v2). Giấy phép theo kho, nội bộ.
- **B2** (`vi_tri = ba_cho_mot_khuc_16s`): 3 chỗ sửa **cùng loại** trong một tệp, tâm cả 3 chỗ (xoá: `joint`; ghép: giữa `[start, end]`) nằm trong cùng một khúc 16 s (khúc k bắt đầu 14·k s, ghi `meta.khuc_16s`, `meta.tam_cho_sua_s`). Chỗ sửa ngắn (xoá ≤ 2,5 s, thay ≤ 3 s, đoạn chèn ≤ 4 s), cách nhau ≥ 0,3 s.
- **B3** (`vi_tri = hai_cho_cach_duoi_1s`): 2 chỗ sửa cùng loại, khoảng hở giữa hai chỗ trong tệp ra 0,05–1 s (`meta.khoang_cach_s`; xoá tính từ `joint` tới `joint` → gồm «hai chỗ xoá cách < 1 s»).
- **Thao tác:** bản chép thuật toán `mo_phong_audacity` (cắt ở biên khoảng lặng webrtcvad, fade 10–50 ms, donor ±2 dB). Donor = tệp khác của cùng người (`donor_where = ban_ghi_khac`), không có thì chính tệp đó.
- **Nhãn:** từ mã (§2.2 loại 1); `meta.ban_do` → `kiem_o.py` dựng lại từng mẫu và so chỗ nối. Không nghe tai người.
- Trường §1.7: `hai_kenh = false`, `giu_kin = false`, `so_nguoi_noi = 1`, `cho_noi = []`, `muc_che_giau` trống (= vừa), `thu_thuat`, `edits[].tool / tool_version / params`.
Làm: agent `sinh_o` (Claude), {NGAY}, `sinh_o.py b23`.
""", lambda r: r["meta"]["vi_tri"])


def ba_cho(op, rng, bds, xk, dk, dbds):
    ops, cam = [], []
    for _ in range(3):
        o = op_don(op, rng, bds, xk, dk, dbds, cam=cam, lim=(1.0, 1.2, 1.5))
        if o is None:
            return None
        cam.append(o["_ab"] if op != "chen" else (o["_ab"][0] - 0.3, o["_ab"][0] + 0.3))
        ops.append(o)
    return ops


def hai_cho(op, rng, bds, xk, dk, dbds):
    b = sorted(bds)
    if op == "chen":
        pr = [(u, v) for i, u in enumerate(b) for v in b[i + 1:] if 0.1 <= v - u <= 0.9]
        spans = [((u, u), (v, v)) for u, v in pr]
    else:
        hi = 1.5
        pr = [(u, v) for i, u in enumerate(b) for v in b[i + 1:] if 0.15 <= v - u <= hi]
        spans = [(p, q) for p in pr for q in pr if 0.1 <= q[0] - p[1] <= 0.9]
    if not spans:
        return None
    s1, s2 = spans[int(rng.integers(len(spans)))]
    ops = []
    for a, bb in (s1, s2):
        o = {"op": op, "a": int(a * SR), "b": int(bb * SR)}
        if op != "xoa":
            cd = chon_donor(rng, dbds, 0.2, 1.5, cam=[s1, s2] if dk == xk else ())
            if cd is None:
                return None
            o.update(dk=dk, da=int(cd[0] * SR), dn=int((cd[1] - cd[0]) * SR), g=float(10 ** (rng.uniform(-2, 2) / 20)))
        ops.append(o)
    return ops


# ---------------- B4, B5, B6 ----------------
def musan(loai: str) -> list[str]:
    rows = [l.split("\t") for l in open(os.path.join(BASE, "data/musan_nhac_noi/danh_sach.tsv"), encoding="utf-8").read().splitlines()[1:]]
    return [f"data/musan_nhac_noi/{r[0]}" for r in rows if r[3] == "1" and r[0].startswith(loai)]


def dieu_kien(y: np.ndarray, dk: dict) -> np.ndarray:
    """Ap dieu kien sau khi sua — ham TAT DINH theo tham so da ghi (kiem_o goi lai)."""
    t = dk["loai"]
    if t in ("nen_nhac", "nen_tv"):
        bg = L.doc(dk["tep_nen"])[:, 0]
        bg = np.tile(bg, int(np.ceil((dk["nen_dau"] + len(y)) / len(bg))) + 1)[dk["nen_dau"]:dk["nen_dau"] + len(y)]
        z = y + dk["he_so_nen"] * bg
        return z * dk["he_so_sau"]
    if t == "muc_thap":
        return y * dk["he_so"]
    if t == "cat_dinh":
        return np.clip(y * dk["he_so"], -0.99, 0.99)
    if t == "toc_do":
        from scipy.signal import resample_poly
        return resample_poly(y, dk["up"], dk["down"]).astype(np.float32)
    if t == "dtx":
        return L.dtx(y)
    raise ValueError(t)


def tham_so(t: str, y: np.ndarray, rng) -> dict:
    """Chon tham so cho dieu kien t tren tin hieu da sua y."""
    if t in ("nen_nhac", "nen_tv"):
        fs = musan("music" if t == "nen_nhac" else "speech")
        f = fs[int(rng.integers(len(fs)))]; bg = L.doc(f)[:, 0]
        dau = int(rng.integers(max(1, len(bg) - len(y))))
        seg = np.tile(bg, int(np.ceil((dau + len(y)) / len(bg))) + 1)[dau:dau + len(y)]
        r = float(rng.uniform(0.05, 0.10))
        g = float(np.sqrt(r / (1 - r) * (y.astype(np.float64) ** 2).mean() / ((seg.astype(np.float64) ** 2).mean() + 1e-12)))
        pk = float(np.abs(y + g * seg).max())
        return {"loai": t, "tep_nen": f, "nen_dau": dau, "ty_le_nang_luong_nen": round(r, 4), "he_so_nen": g, "he_so_sau": min(1.0, 0.99 / pk),
                "nguon_nen": "MUSAN " + ("music/fma (CC BY / BY-SA tung tep)" if t == "nen_nhac" else "speech/librivox (Public Domain)")}
    if t == "muc_thap":
        T = float(rng.uniform(-40, -26)); g = 10 ** ((T - L.muc_noi_dbfs(y)) / 20)
        g = min(g, 0.99 / (np.abs(y).max() + 1e-9))
        return {"loai": t, "muc_dich_dbfs": round(T, 2), "he_so": float(g)}
    if t == "cat_dinh":
        p = float(rng.uniform(0.002, 0.01)); thr = float(np.quantile(np.abs(y), 1 - p))
        return {"loai": t, "ty_le_dich": round(p, 4), "he_so": 0.99 / thr}
    if t == "toc_do":
        f = float(rng.choice([0.95, 0.96, 0.97, 0.98, 1.02, 1.03, 1.04, 1.05]))
        return {"loai": t, "toc_do": f, "up": 100, "down": int(round(100 * f))}
    return {"loai": "dtx", "codec": "AMR-WB 12,65 kbps, DTX bat (libvo_amrwbenc, ffmpeg 7.0.2 tinh), bu tre"}


def b456(rng):
    SET = "p4_sau_sua"; recs = []
    CONDS = ("nen_nhac", "nen_tv", "muc_thap", "cat_dinh", "toc_do", "dtx")
    for lang in ("vi", "en"):
        src = nguon(lang); by = theo_nguoi(src)
        for t in CONDS:
            order = xoay_vong(src, rng); i = 0                         # moi dieu kien rai lai tu dau -> du nguoi
            jobs = [op for _ in range(15) for op in OPS] + ["that"] * 6
            while jobs:
                s = order[i % len(order)]; i += 1
                op = jobs[0]
                x = L.doc(s["wav"])[:, 0]
                if op == "that":
                    P, E, ops, d, where = [[s["wav"], 0, 0, len(x), 1.0, 0, 0]], [], [], None, None
                else:
                    bds = L.ranh_gioi(x); d, where = donor_cho(s, by, rng)
                    o = op_don(op, rng, bds, s["wav"], d["wav"], L.ranh_gioi(L.doc(d["wav"])[:, 0]))
                    if o is None:
                        continue
                    ops = [o]; P, E = L.ke_hoach(s["wav"], 0, 0, len(x), ops, float(rng.uniform(10, 50)))
                    gan_donor(E, ops, d, where)
                y = L.lam(P)
                dk = tham_so(t, y, rng)
                z = dieu_kien(y, dk)
                if t == "cat_dinh" and not 0 < float((np.abs(z) >= 0.99 - 1e-4).mean()) <= 0.01:
                    continue                                          # tep nguon da cat dinh san > 1 % -> bo
                if t == "muc_thap" and not -40 <= L.muc_noi_dbfs(z) <= -26:
                    continue
                if t == "toc_do":
                    r = len(z) / len(y)
                    for e in E:
                        e["truoc_toc_do"] = {k: e[k] for k in ("start", "end", "joint") if k in e}
                        for k in ("start", "end", "joint"):
                            if k in e:
                                e[k] = round(e[k] * r, 4)
                kenh = "amrwb_12k65_dtx" if t == "dtx" else "goc"
                m = meta_goc(s["meta"], edits=E, ban_do={"0": P}, nguon_id=s["id"], dieu_kien=dk, kenh=kenh,
                             o={"nen_nhac": "B4", "nen_tv": "B4", "muc_thap": "B5", "cat_dinh": "B5", "toc_do": "B5", "dtx": "B6"}[t])
                if op == "that":
                    m["thu_thuat"] = []
                ghi(SET, f"p4ss_{t}_{KIND.get(op, 'nguyen_ban')}_{s['id']}_{i}", KIND.get(op, "nguyen_ban"), z, m, recs)
                jobs.pop(0)
    xuat(SET, recs, f"""
# {SET} — điều kiện ghi / truyền tải áp SAU khi sửa (B4, B5, B6)

- **Nguồn:** `nguyen_ban` natvi / naten (cfg `goc`, không VSS, không cờ, sạch tập khoá v2). Mỗi tệp sửa **một chỗ** bằng bản chép thuật toán `mo_phong_audacity` (biên khoảng lặng webrtcvad, fade 10–50 ms, donor cùng người ±2 dB), **rồi** áp một điều kiện (`meta.dieu_kien`, tham số đủ để `kiem_o.py` dựng lại tất định). Mỗi điều kiện có thêm tệp thật (01) cùng điều kiện để đo vu oan.
- **B4 nhạc / TV nền** (`nen_nhac`, `nen_tv`): năng lượng nền = 5–10 % tổng năng lượng (`ty_le_nang_luong_nen`; 6Muc: «nhạc, TV, loa ≤ 10 % năng lượng»). Nhạc = MUSAN `music/fma` (giấy phép CC BY / BY-SA từng tệp, bỏ tệp ND và tệp không rõ giấy phép — `data/musan_nhac_noi/danh_sach.tsv`); «TV» = MUSAN `speech/librivox` (Public Domain), lời nói nền. Tải từ bản sao HF `corypaik/musan` (shard 0), 15/11.
- **B5 mức thấp** (`muc_thap`): mức tiếng nói (RMS khung webrtcvad) đưa về −40…−26 dBFS (`muc_dich_dbfs`).
- **B5 cắt đỉnh** (`cat_dinh`): khuếch đại rồi cắt ở ±0,99 sao cho 0,2–1 % mẫu bị cắt (`ty_le_dich`).
- **B5 tốc độ** (`toc_do`): đổi tốc độ phát ±2…5 % bằng `resample_poly(up=100, down=100·f)` (đổi cả cao độ). Mốc `start` / `end` / `joint` co giãn đúng theo tỉ lệ độ dài; mốc cũ ở `edits[].truoc_toc_do`.
- **B6 DTX** (`dtx`, `kenh = amrwb_12k65_dtx`): bước `amrwb_dtx` chép từ `p4_tachkenh` (`e2_sua_thuoc.py`): AMR-WB 12,65 kbps `-dtx 1`, giải mã, bù trễ ±150 ms. Đây là nén < 24 kbps (báo riêng theo §1.2).
- **Nhãn:** từ mã (§2.2 loại 1). Không nghe tai người.
- Trường §1.7: `kenh`, `dieu_kien`, `hai_kenh = false`, `giu_kin = false`, `so_nguoi_noi = 1`, `cho_noi = []`, `muc_che_giau` trống (= vừa), `thu_thuat`, `edits[].tool / tool_version / params`.
Làm: agent `sinh_o` (Claude), {NGAY}, `sinh_o.py b456`.
""", lambda r: r["meta"]["dieu_kien"]["loai"])


# ---------------- B9 ----------------
def b9(rng, n=40):
    SET = "p4_trung_loi"; recs = []
    for lang, hp in (("vi", "data/natural_v6/hosts/hosts.jsonl"), ("en", "data/natural_v6/hosts_en/hosts.jsonl")):
        H = {}
        for l in open(os.path.join(BASE, hp), encoding="utf-8"):
            dd = json.loads(l); H[dd["file"]] = dd
        src = [s for s in nguon(lang) if s["meta"].get("host_file") in H]
        by = theo_nguoi(src); k = 0
        for s in xoay_vong(src, rng):
            if k >= n:
                break
            x = L.doc(s["wav"])[:, 0]; dur = len(x) / SR
            W = [(w.lower().strip(".,?!"), a, b) for w, a, b in H[s["meta"]["host_file"]]["words"]]
            ok = lambda w, a, b: len(w) >= (2 if lang == "vi" else 3) and 0.12 <= b - a <= 0.9
            tg = [(i, w, a, b) for i, (w, a, b) in enumerate(W) if ok(w, a, b) and 0.35 < a and b < dur - 0.35]
            rng.shuffle(tg)
            pick = None
            for i, w, a, b in tg:
                cung = [(a2, b2) for j, (w2, a2, b2) in enumerate(W) if j != i and w2 == w and ok(w2, a2, b2)]
                if cung:
                    pick = (i, w, a, b, s, cung[int(rng.integers(len(cung)))], "cung_ban_ghi"); break
                for d in by[s["meta"]["person"]]:
                    if d["id"] != s["id"] and d["meta"].get("host_file") in H:
                        cc = [(a2, b2) for w2, a2, b2 in H[d["meta"]["host_file"]]["words"] if w2.lower().strip(".,?!") == w and ok(w, a2, b2)]
                        if cc:
                            pick = (i, w, a, b, d, cc[0], "ban_ghi_khac"); break
                if pick:
                    break
            if not pick:
                continue
            i, w, a, b, d, (c0, c1), where = pick
            dx = L.doc(d["wav"])[:, 0]
            seg, ref = dx[int(c0 * SR):int(c1 * SR)], x[int(a * SR):int(b * SR)]
            g = float(np.clip(np.sqrt((ref.astype(np.float64) ** 2).mean() / ((seg.astype(np.float64) ** 2).mean() + 1e-12)), 10 ** (-6 / 20), 10 ** (6 / 20)))
            o = {"op": "thay", "a": int(a * SR), "b": int(b * SR), "dk": d["wav"], "da": int(c0 * SR), "dn": len(seg), "g": g}
            fm = float(rng.uniform(5, 15))
            P, E = L.ke_hoach(s["wav"], 0, 0, len(x), [o], fm)
            E[0].update(removed=w, inserted=w, loi_chen_trung_goc=True, donor_file=d["id"], donor_where=where, donor_person=d["meta"]["person"], n_words=1,
                        params={"cat": "moc_tu_asr_hosts", "fade_ms": round(fm, 1), "gain": "khop_rms_tu_bi_thay_+-6dB"})
            m = meta_goc(s["meta"], edits=E, ban_do={"0": P}, nguon_id=s["id"], o="B9", thu_thuat=["cat_theo_moc_tu_asr", "khop_rms", "fade_5_15ms"])
            ghi(SET, f"p4tl_{s['id']}", "ghep_thay", L.lam(P), m, recs); k += 1
    xuat(SET, recs, f"""
# {SET} — lời chèn TRÙNG lời gốc (B9)

- **Nguồn:** `nguyen_ban` natvi / naten có mốc từ trong hosts (`data/natural_v6/hosts*/hosts.jsonl`, mốc ASR của bộ dựng nhóm), không VSS, không cờ, sạch tập khoá v2.
- **Cách làm:** chọn một từ w (vi ≥ 2 ký tự, en ≥ 3; dài 0,12–0,9 s; cách mép > 0,35 s) xuất hiện ≥ 2 lần; **thay** lần xuất hiện này bằng âm thanh của **chính từ w** ở chỗ khác — ưu tiên cùng tệp (`donor_where = cung_ban_ghi`), không có thì tệp khác của cùng người (`ban_ghi_khac`). Cắt theo mốc từ ASR, khớp RMS (±6 dB), fade 5–15 ms. `edits[].removed = inserted = w`, `loi_chen_trung_goc = true`, `n_words = 1`.
- **Điểm yếu:** mốc từ ASR lệch được vài chục ms → chỗ cắt có thể lẹm vào âm kế bên (giống «vụng» một phần). Không nghe tai người.
- **Nhãn:** từ mã (§2.2 loại 1); `meta.ban_do` → `kiem_o.py`.
- Trường §1.7 như các bộ `sinh_o` khác.
Làm: agent `sinh_o` (Claude), {NGAY}, `sinh_o.py b9`.
""", lambda r: "lời chèn trùng lời gốc")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bo", choices=["b1", "b1vi", "b23", "b456", "b9"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    {"b1": b1, "b1vi": lambda r: b1_vi_mophong(r, "p4_haimicro_vi_mophong"), "b23": b23, "b456": b456, "b9": b9}[a.bo](rng)
