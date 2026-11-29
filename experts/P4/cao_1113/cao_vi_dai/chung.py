# -*- coding: utf-8 -*-
"""Dung chung cho cao_vi_dai: duong dan, goi yt-dlp (taskset 33-39, nice 10), kenh cam."""
import json, os, re, subprocess, zlib

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
OUT = os.environ.get("CAO_VI_DAI_OUT") or os.path.join(BASE, "data", "scrape", "cao_vi_dai")   # bien moi truong: chi de thu
SITE = os.path.join(BASE, "..", "VoiceAudit_dl", "he_thong_p2", ".tmp_v6", "site_scrape")   # yt-dlp 2026.10.21 + yt-dlp-ejs 0.8.0 (chi doc)
PY = os.path.join(BASE, ".venv", "bin", "python")
NICE = ["taskset", "-c", "33-39", "nice", "-n", "10"]
CC_BY = "Creative Commons Attribution license (reuse allowed)"


def ytdlp(args, timeout=600):
    env = {**os.environ, "PYTHONPATH": SITE, "OMP_NUM_THREADS": "1"}
    return subprocess.run(NICE + [PY, "-X", "utf8", "-B", "-m", "yt_dlp", "--no-warnings", "--sleep-requests", "1"] + args,
                          capture_output=True, text=True, env=env, timeout=timeout)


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
    """kenh da co trong hosts_long_vi_p4 / p4hoc (bo dev / hoc T4.6 cu) -> tranh dung lai."""
    s = set()
    for d in ("hosts_long_vi_p4", "hosts_long_vi_p4hoc"):
        for l in open(os.path.join(BASE, "data", "scrape", d, "hosts.jsonl"), encoding="utf-8"):
            s.add(json.loads(l)["person"])
    return s


if __name__ == "__main__":
    c = kenh_cam()
    assert "yt:UCAd__HpYO1As5vHX5XhZSCg" in c and "yt:UCnjhMYHUcZMCfGbukz05DhA" in c, len(c)
    assert len(kenh_da_dung()) == 16
    print("chung ok", len(c), "kenh cam")
