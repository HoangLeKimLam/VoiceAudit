# -*- coding: utf-8 -*-
"""P5 · GHEP THU de NGHE: cac muc trong thu muc nghe (ten <vi|en>_<may>_<op>_<5 so cuoi item_id>_*) -> <tag>_3GHEP.wav
bang dung ham cua v6.tts_multi.splice (build_segment / build_whole), KE CA muc chua qua cong QA; ghi giay doan may vao
<tag>.txt. Khong ghi manifest.
  python experts/P5/du_lieu/ghep_nghe.py <thu_muc_nghe> [vi|en]"""
import glob, json, os, random, sys
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
import soundfile as sf  # noqa: E402
from v6.tts_multi import plan as P, qa as Q, splice as S  # noqa: E402

O, langs = sys.argv[1], sys.argv[2:] or ["vi", "en"]
for lg in langs:
    D = P.set_dirs(f"ttsmulti_{lg}")
    items = {f"{lg}_{it['engine']}_{it['op']}_{it['item_id'][-5:]}": it for it in P.read_plan(D["plan"])}
    sel_all = json.load(open(os.path.join(D["qa"], "selection.json"), encoding="utf-8"))
    stats = P.person_stats([it["host"] for it in items.values()], lg)
    for txt in sorted(glob.glob(f"{O}/{lg}_*.txt")):
        tag = os.path.basename(txt)[:-4]
        it, sel = items.get(tag), sel_all.get(items[tag]["item_id"]) if tag in items else None
        if not sel or any(v is None for v in sel["parts"].values()):
            print("chua qa:", tag)
            continue
        rng = random.Random(f"2026|{it['item_id']}")
        y = Q.load16(it["host"]["wav"]).astype(float)
        if it["op"] == "may_ca_file":
            out, ed, exp, tr = S.build_whole(it, sel, y, stats, rng)
            note = f"GHEP: ca tep la giong may ({len(out) / 16000:.2f} s)"
        else:
            out, ed, exp, tr = S.build_segment(it, sel, y, rng)
            note = (f"GHEP: doan may {ed['start']:.2f} - {ed['end']:.2f} s (tong {len(out) / 16000:.2f} s) · "
                    f"{'thay ' + repr(ed['removed']) + ' -> ' if ed['removed'] else 'chen '}{ed['inserted']!r}")
        S.write_pcm16(f"{O}/{tag}_3GHEP.wav", out)
        lines = [l for l in open(txt, encoding="utf-8") if not l.startswith("GHEP")]
        lines.append(f"{note} · muc che giau {it['tier']} · QA {'DAT' if sel['pass'] else 'TRUOT'}\n")
        open(txt, "w", encoding="utf-8").writelines(lines)
        print(tag, "|", note)
