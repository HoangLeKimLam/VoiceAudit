# -*- coding: utf-8 -*-
"""P5 · ham kiem am tiet tieng Viet hop le (tach tu kiem_loi_host.py de dung lai)."""
import json, os, re, unicodedata, collections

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
