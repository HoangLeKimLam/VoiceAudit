# -*- coding: utf-8 -*-
"""cao_da_dang (P4 16/11, chep tu cao_1113/cao_vi_dai): duong dan, goi yt-dlp (taskset 33-39, nice 10), kenh cam / da dung.
CDD_LANG=vi|en chon ngon ngu (OUT = data/scrape/cao_dd_<lang>)."""
import glob, json, os, re, subprocess, zlib

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
LANG = os.environ.get("CDD_LANG", "vi")
OUT = os.environ.get("CDD_OUT") or os.path.join(BASE, "data", "scrape", f"cao_dd_{LANG}")
SRC = os.environ.get("CDD_SRC", "yt")   # nguon: yt | earnings21 (kho mo) -> tien to ten tep + person "<SRC>:<channel_id>"
SITE = os.path.join(BASE, "..", "VoiceAudit_dl", "he_thong_p2", ".tmp_v6", "site_scrape")   # yt-dlp 2026.10.21 + yt-dlp-ejs 0.8.0 (chi doc)
PY = os.path.join(BASE, ".venv", "bin", "python")
NICE = ["taskset", "-c", "33-39", "nice", "-n", "10"]
CC_BY = "Creative Commons Attribution license (reuse allowed)"


def ytdlp(args, timeout=600):
    env = {**os.environ, "PYTHONPATH": SITE, "OMP_NUM_THREADS": "1"}
    return subprocess.run(NICE + [PY, "-X", "utf8", "-B", "-m", "yt_dlp", "--no-warnings", "--sleep-requests", "1"] + args,
                          capture_output=True, text=True, env=env, timeout=timeout)


def doc_loc() -> list:
    """moi dong meta/loc*.jsonl (loc.py co the chay theo manh CDD_SHARD=i/n -> loc_s<i>.jsonl)."""
    out = []
    for p in sorted(glob.glob(os.path.join(OUT, "meta", "loc*.jsonl"))):
        out += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return out


def kenh_cam() -> dict:
    """{person: ly do}: phu luc A + supplement/kenh_tap_cham_long.md (dong '- `...`' hoac `yt:...` trong phu luc A)."""
    out = {}
    for l in open(os.path.join(BASE, "supplement", "kenh_tap_cham_long.md"), encoding="utf-8"):
        l = l.strip()
        if l.startswith("- `") and l.endswith("`"):
            out[l[3:-1]] = "tap_cham_long"
    txt = open(os.path.join(BASE, "PHU_DU_LIEU_5_LANE.md"), encoding="utf-8").read()
    for k in re.findall(r"`(yt:UC[\w-]{22})`", txt.split("## Phụ lục A")[1]):
        out.setdefault(k, "phu_luc_A")
    return out


def khoa_crc(person: str) -> bool:
    """tap khoa v2: kenh cao co crc32('<nguon>:<channel_id>') % 5 == 0 (v6/data/lockbox.py SCRAPE_MOD)."""
    return zlib.crc32(person.encode("utf-8")) % 5 == 0


def kenh_da_dung() -> set:
    """MOI person yt:UC... da co o bat ky manifest nao (data_labels/**), hosts.jsonl nao (data/scrape/**, he_thong_p2/data/scrape/**),
    + kenh cua cac video yodas2 trong tap cham p4_that_ngoai_yodas2 (meta/yodas2_kenh.jsonl, lay bang giay_phep.py) -> khong dung lai."""
    s = set()
    pat = re.compile(r'"person": "(yt:UC[\w-]{22})"')
    fs = []
    for gp in ("data_labels/*/manifest.json", "data_labels/*/*/manifest.json", "data/scrape/*/hosts*.jsonl", "data/scrape/*/meta/hosts*.jsonl",
                "../VoiceAudit_dl/he_thong_p2/data/scrape/*/hosts*.jsonl"):   # khong glob de quy: thu muc wav qua lon tren NAS
        fs += glob.glob(os.path.join(BASE, gp))
    for p in fs:
        if os.path.abspath(p).startswith(os.path.abspath(OUT)):
            continue                                                       # bo cua chinh minh
        with open(p, encoding="utf-8") as f:
            for l in f:
                s.update(pat.findall(l))
    yk = os.path.join(BASE, "data", "scrape", "cao_dd_vi", "meta", "yodas2_kenh.jsonl")
    if os.path.exists(yk):
        s.update(f"yt:{json.loads(l)['channel_id']}" for l in open(yk, encoding="utf-8") if json.loads(l).get("channel_id"))
    return s


if __name__ == "__main__":
    c = kenh_cam()
    assert "yt:UCAd__HpYO1As5vHX5XhZSCg" in c and "yt:UCnjhMYHUcZMCfGbukz05DhA" in c, len(c)
    d = kenh_da_dung()
    assert "yt:UC1rB3PDZcRRzvrZundCWhQQ" in d, len(d)   # kenh cua p4_cao_vi_dai
    print("chung ok", len(c), "kenh cam")
