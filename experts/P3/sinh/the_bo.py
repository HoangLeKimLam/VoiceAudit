# -*- coding: utf-8 -*-
"""Bang so tep / so nguoi noi theo O cho the bo (PHU_DU_LIEU muc 2.5 buoc 9) + ket qua kiem may, ghep voi phan dau viet tay.
CLI: python experts/P3/sinh/the_bo.py --bo p3giong --dau experts/P3/sinh/THE_BO_p3giong_dau.md
     -> experts/P3/sinh/THE_BO_<bo>.md va data_labels/v6/<bo>/README.md"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, BASE)


def cell_key(r: dict) -> tuple:
    """(nhan, kieu, cong cu, tham so, giu kin, hai kenh / ben) (ham thuan)."""
    m = r["meta"]
    eds = m.get("edits") or []
    e = (eds or m.get("edits_khong_tinh") or [{}])[0]
    par = e.get("ns_level")
    if e.get("f0_shift_st") is not None:
        par = f"{abs(e['f0_shift_st']):g} nc"
    if e.get("toc_do_pct") is not None:
        par = f"toc do {'<=12' if abs(e['toc_do_pct']) <= 12 else '>12'} %"
    lab = "tam_loai" if m.get("tam_loai") else ("02" if eds else "01")
    hk = f"{m.get('hai_kenh')}/{e.get('ben', '-')}" if m.get("hai_kenh") else ""
    return (lab, r["kind"], str(e.get("tool_group") or e.get("vc_engine") or e.get("tool") or "-"), "-" if par is None else str(par),
            "giu kin" if m.get("giu_kin") else "", hk)


def table(recs: list) -> list:
    c = defaultdict(lambda: {"vi": [0, set()], "en": [0, set()]})
    for r in recs:
        lg = r["meta"]["lang"]
        c[cell_key(r)][lg][0] += 1
        c[cell_key(r)][lg][1].add(r["meta"].get("person"))
    L = ["| nhãn | kiểu | công cụ | tham số | giữ kín | hai kênh | vi (tệp / người) | en (tệp / người) |", "|---|---|---|---|---|---|---|---|"]
    for k, v in sorted(c.items(), key=str):
        L.append("| " + " | ".join(k) + f" | {v['vi'][0]} / {len(v['vi'][1])} | {v['en'][0]} / {len(v['en'][1])} |")
    return L


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--bo", required=True)
    ap.add_argument("--dau", required=True)
    a = ap.parse_args()
    from v6.data import kiem_bo as K
    mp = os.path.join(BASE, "data_labels", "v6", a.bo, "manifest.json")
    recs = json.load(open(mp, encoding="utf-8"))
    res = K.kiem_bo(mp, moi=True)
    kb = K.report(mp, res).splitlines()[-1].strip()
    import subprocess
    r = subprocess.run([sys.executable, "-m", "v6.data.lockbox", "check", mp], capture_output=True, text=True, encoding="utf-8", cwd=BASE)
    lb = " ".join((r.stdout or r.stderr).split())[:200]
    txt = open(a.dau, encoding="utf-8").read().rstrip() + "\n\n" + \
        f"- **Kiểm máy (tự động, lúc tạo thẻ):** `kiem_bo --moi` → `{kb}`; `lockbox check` → `{lb}`.\n\n## Số tệp / số người theo ô\n\n" + \
        "\n".join(table(recs)) + "\n"
    for p in (os.path.join(HERE, f"THE_BO_{a.bo}.md"), os.path.join(BASE, "data_labels", "v6", a.bo, "README.md")):
        open(p, "w", encoding="utf-8").write(txt)
    print("->", a.bo, len(recs), kb, lb[:60])


if __name__ == "__main__":
    main()
