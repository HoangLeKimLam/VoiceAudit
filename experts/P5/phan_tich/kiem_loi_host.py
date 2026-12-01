# -*- coding: utf-8 -*-
"""P5 · do do nhieu cua loi (transcript) trong kho host natural_v6.
vi: ty le AM TIET KHONG HOP LE (vi pham chinh ta / van tieng Viet) — kho van lay tu loi chuan VIVOS (12 420 cau).
en: WER cua 'text' (ASR) so voi 'ref' (loi chuan cua kho) khi co.
  python experts/P5/phan_tich/kiem_loi_host.py"""
import json, os, re, sys, unicodedata, collections, random
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TONES = {"̀", "́", "̃", "̉", "̣"}          # huyen sac nga hoi nang
ONSETS = sorted(["ngh", "ng", "nh", "ch", "gh", "gi", "kh", "ph", "th", "tr", "qu", "b", "c", "d", "đ", "g", "h", "k",
                 "l", "m", "n", "p", "r", "s", "t", "v", "x", ""], key=len, reverse=True)

def split(syl):
    d = unicodedata.normalize("NFD", syl)
    tone = next((c for c in d if c in TONES), "")
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES))
    for o in ONSETS:
        if base.startswith(o) and (len(base) > len(o) or o == ""):
            r = base[len(o):]
            if o == "gi" and not r:            # "gi" = g + i
                return "g", "i", tone
            return o, r, tone
    return None, base, tone

def vivos_rhymes():
    R = collections.Counter()
    for sp in ("train", "test"):
        for l in open(os.path.join(BASE, "data/vivos_labeled", f"metadata_{sp}.jsonl"), encoding="utf-8"):
            for w in json.loads(l)["sentence"].split():
                o, r, t = split(w)
                if o is not None and r:
                    R[(r, t)] += 1
    return {k for k, c in R.items() if c >= 2}

def valid(w, RH):
    if not re.fullmatch(r"[a-zàáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]+", w):
        return False
    o, r, t = split(w)
    return o is not None and (r, t) in RH

def wer(a, b):
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1] / max(1, len(a))

def norm_en(t):
    return " ".join(re.sub(r"[^a-z' ]", " ", str(t).lower()).split())

RH = vivos_rhymes()
print("kho van (van, dau) tu VIVOS:", len(RH))
# moc: chinh loi chuan VIVOS (cau khong dung de lap kho van thi khong co; dung luon de thay muc ~0)
vi_hosts = [json.loads(l) for l in open(os.path.join(BASE, "data/natural_v6/hosts/hosts.jsonl"), encoding="utf-8")]
by = collections.defaultdict(lambda: [0, 0, collections.Counter(), 0, 0])
for h in vi_hosts:
    ws = str(h.get("text") or "").split()
    bad = [w for w in ws if not valid(w, RH)]
    b = by[h["source"]]
    b[0] += len(ws); b[1] += len(bad); b[2].update(bad); b[3] += 1; b[4] += int(len(ws) > 0 and len(bad) / len(ws) > 0.1)
for s, (n, nb, c, nf, f10) in sorted(by.items()):
    print(f"vi {s}: {nf} tep · {n} am tiet · KHONG HOP LE {nb} ({100*nb/max(1,n):.1f} %) · tep > 10 % am tiet hong: {f10} ({100*f10/max(1,nf):.0f} %)")
    print("   vi du:", ", ".join(w for w, _ in c.most_common(25)))
# muc nen: VIVOS loi chuan (kiem bo kiem tra)
n = nb = 0
for l in open(os.path.join(BASE, "data/vivos_labeled/metadata_test.jsonl"), encoding="utf-8"):
    ws = json.loads(l)["sentence"].split(); n += len(ws); nb += sum(not valid(w, RH) for w in ws)
print(f"moc VIVOS loi chuan (test): {100*nb/max(1,n):.2f} % khong hop le")
# vox: may muc trong ke hoach dung host vox
P = [json.loads(l) for l in open(os.path.join(BASE, "data_labels/v6/ttsmulti_vi/_work/plan.jsonl"), encoding="utf-8")]
for src in ("vox", "vivos"):
    tx = [t for p in P if p["host"]["source"] == src for t in (x["text"] for x in p["parts"])]
    ws = [w for t in tx for w in t.split()]
    print(f"loi TTS duoc giao doc (ke hoach vi, host {src}): {len(tx)} phan · {100*sum(not valid(w,RH) for w in ws)/max(1,len(ws)):.1f} % am tiet khong hop le")
en_hosts = [json.loads(l) for l in open(os.path.join(BASE, "data/natural_v6/hosts_en/hosts.jsonl"), encoding="utf-8")]
by = collections.defaultdict(list)
for h in en_hosts:
    if h.get("ref"):
        by[h["source"]].append(wer(norm_en(h["ref"]), norm_en(h["text"])))
for s, v in sorted(by.items()):
    v.sort(); print(f"en {s}: {len(v)} tep co loi chuan · WER ASR trung binh {100*sum(v)/len(v):.1f} % · trung vi {100*v[len(v)//2]:.1f} % · tep WER > 20 %: {100*sum(x>0.2 for x in v)/len(v):.0f} %")
print("en khong co ref:", {s: sum(1 for h in en_hosts if h['source']==s and not h.get('ref')) for s in {h['source'] for h in en_hosts}})
