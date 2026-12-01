# -*- coding: utf-8 -*-
"""P5 · cham cac may ASR tieng Viet (dau ra kernel Kaggle va-p5-k-asr / -asr2).
  python experts/P5/phan_tich/so_asr.py <thu_muc_pred> [<thu_muc_pred> ...]
Bo co loi chuan (gs2 = GigaSpeech2-vi test YouTube, vivos): WER toan bo (loi / so tu chuan) sau chuan hoa
  (chu thuong, bo dau cau, so -> chu, dau thanh gom ve mot dang: 'hoà' == 'hòa').
Bo vox (khong co loi chuan): ty le am tiet khong hop le (kiem_loi_host) + do lech doi mot giua cac may."""
import glob, json, os, re, sys, unicodedata, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TONES = "̣̀́̃̉"
DIG = "không một hai ba bốn năm sáu bảy tám chín".split()


def num_vi(n: str) -> str:
    """So nguyen -> chu (du cho doi chieu WER; khong can chuan van phong)."""
    try:
        from num2words import num2words
        return num2words(int(n), lang="vi")
    except Exception:
        return " ".join(DIG[int(c)] for c in n)


def canon(w: str) -> str:
    """Dau thanh ve cuoi tu (dang chuan hoa noi bo) -> 'hoà' va 'hòa' trung nhau."""
    d = unicodedata.normalize("NFD", w)
    t = "".join(c for c in d if c in TONES)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES)) + t


def norm(s) -> list:
    s = unicodedata.normalize("NFC", str(s or "")).lower()
    s = re.sub(r"(\d)[.,](\d)", r"\1\2", s)
    s = re.sub(r"\d+", lambda m: " " + num_vi(m.group()) + " ", s)
    s = re.sub(r"[^\w\s]|_", " ", s)
    return [canon(w) for w in s.split()]


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main(dirs):
    gold, preds = {}, {}
    for d in dirs:
        gp = os.path.join(d, "gold.jsonl")
        for l in (open(gp, encoding="utf-8") if os.path.exists(gp) else []):
            g = json.loads(l)
            gold[(g["set"], g["id"])] = g
        for p in sorted(glob.glob(os.path.join(d, "pred_*.jsonl"))):
            name = os.path.basename(p)[5:-6]
            preds[name] = {(r["set"], r["id"]): r["hyp"] for r in map(json.loads, open(p, encoding="utf-8"))}
    # cot 'cu' = loi ASR dang dung trong hosts.jsonl (chi vox)
    meta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../kaggle/va-p5-asr/meta.jsonl")
    if os.path.exists(meta):
        preds["_cu_hosts"] = {(m["set"], m["id"]): m["old"] for m in map(json.loads, open(meta, encoding="utf-8"))
                              if m["set"] == "vox"}
    names = sorted(preds)
    print(f"{'may':22s} {'gs2 WER':>8s} {'vivos WER':>9s} {'vox khl%':>8s} {'vox rong':>8s}")
    from kiem_loi_host_lib import valid, RH  # noqa: E402
    rows = {}
    for n in names:
        P = preds[n]
        res = {}
        for st in ("gs2", "vivos"):
            E = N = 0
            for k, g in gold.items():
                if k[0] == st and k in P:
                    r = norm(g["gold"])
                    E += ed(r, norm(P[k]))
                    N += len(r)
            res[st] = 100 * E / N if N else float("nan")
        bad = tot = empty = 0
        for k, h in P.items():
            if k[0] == "vox":
                ws = [unicodedata.normalize("NFC", w) for w in
                      re.sub(r"[^\w\s]|_|\d", " ", unicodedata.normalize("NFC", str(h or "")).lower()).split()]
                tot += len(ws)
                bad += sum(not valid(w, RH) for w in ws)
                empty += not ws
        res["khl"] = 100 * bad / max(1, tot)
        rows[n] = res
        print(f"{n:22s} {res['gs2']:8.2f} {res['vivos']:9.2f} {res['khl']:8.2f} {empty:8d}")
    # do lech doi mot tren vox (WER cua hang so voi cot lam 'chuan')
    vk = sorted(k for k in gold if k[0] == "vox")
    print("\nvox: WER doi mot (hang = gia thuyet, cot = coi la chuan), %")
    print(" " * 22 + "".join(f"{n[:9]:>10s}" for n in names))
    for a in names:
        line = f"{a:22s}"
        for b in names:
            E = N = 0
            for k in vk:
                if k in preds[a] and k in preds[b]:
                    r = norm(preds[b][k])
                    E += ed(r, norm(preds[a][k]))
                    N += len(r)
            line += f"{100 * E / max(1, N):10.1f}"
        print(line)
    json.dump(rows, open(os.path.join(dirs[0], "diem.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
