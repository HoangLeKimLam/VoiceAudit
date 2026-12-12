# -*- coding: utf-8 -*-
"""P2 — tinh trang cac kenh moi qua tung buoc cua chuoi cao (chi doc). In so tep / kenh con lai sau moi buoc va ly do bi loai.

  python lanes/P2/cao/tinh_trang.py                      (in bang tom tat)
  python lanes/P2/cao/tinh_trang.py --thieu <tep ra>     (ghi ma cac kenh CHUA co tep nao qua loc -> dung cho P2_CHI_KENH)"""
from __future__ import annotations

import collections
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    import chi_kenh_moi as M
    from v6.scrape import util as U
    ids = M.kenh_chon()
    F = {i: r for i, r in U.latest_by(U.read_jsonl(U.FETCHED)).items() if r.get("channel_id") in ids}
    P, Fl = U.latest_by(U.read_jsonl(U.PROBED)), U.latest_by(U.read_jsonl(U.FILTERED))
    ok = [i for i, r in F.items() if r.get("ok")]
    pok = [i for i in ok if P.get(i, {}).get("ok")]
    fok = [i for i in pok if Fl.get(i, {}).get("ok")]
    kenh = lambda xs: len({F[i]["channel_id"] for i in xs})   # noqa: E731
    print(f"kenh chon {len(ids)} | tai duoc {len(ok)} tep / {kenh(ok)} kenh ({len(F) - len(ok)} loi) | qua kiem dinh dang {len(pok)} / "
          f"{kenh(pok)} | qua loc noi dung {len(fok)} / {kenh(fok)} kenh, giu {sum(Fl[i].get('keep_hours') or 0 for i in fok):.1f} h")
    print("  loai o kiem dinh dang:", collections.Counter(r for i in ok if not P.get(i, {}).get("ok")
                                                           for r in P.get(i, {}).get("reasons", ["chua kiem"])).most_common())
    print("  loai o loc noi dung:", collections.Counter(r for i in pok if not Fl.get(i, {}).get("ok")
                                                         for r in Fl.get(i, {}).get("reasons", ["chua loc"])).most_common())
    S = [s for s in U.read_jsonl(U.SEGMENTS) if s.get("file") and s.get("channel_id") in ids]
    print(f"doan da cat: {dict(collections.Counter(s['tier'] for s in S))} tu {len({s['channel_id'] for s in S})} kenh")
    p = os.path.join(U.META, f"p2x_spk_groups{M.duoi()}.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as fh:
            g = json.load(fh)
        print(f"gom giong ({g['generated_at']}): {g['n_channels']} kenh; hop {g['map']}")
        print("  cap gan nhat:", [(x["a"][-6:], x["b"][-6:], x["max_sim"]) for x in g["pairs_top"][:5]], "| can xem:", g["review_pairs"][:6])
    if len(sys.argv) == 3 and sys.argv[1] == "--thieu":
        thieu = sorted(ids - {F[i]["channel_id"] for i in fok})
        with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(thieu) + "\n")
        print(f"{len(thieu)} kenh chua co tep qua loc -> {sys.argv[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
