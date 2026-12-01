# -*- coding: utf-8 -*-
"""P5 · phan tich vu oan kenh giong may theo nguon / nguoi noi / fold, tai diem van hanh baseline P5 (ngan sach 0,25 %).
  python experts/P5/phan_tich/vu_oan_theo_nguon.py [tag_khung tag_dau]   (mac dinh fuse1 h2; ban ghep cua ghep_thu: gt_<name> gt_<name>)"""
import sys, os, json, ast, collections as C
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, BASE); os.chdir(BASE)
import numpy as np
from v6.boundary import fuse9 as F9
from v6.boundary import fusion as F
TAG, HTAG = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("fuse1", "h2")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ra", TAG); os.makedirs(OUT, exist_ok=True)
print(f"tag khung {TAG} · tag dau {HTAG}")
ctx = F9.Ctx9(TAG, TAG, HTAG, F.NAT_SETS)
recs = ctx.records(0.005, 0.005, 0.0025, 0.0025, fspl=0.0, snap=False, typed=False)
fold = ctx.fold if isinstance(ctx.fold, dict) else None
def meta(r):
    m = r.get("_m");  return m if isinstance(m, dict) else ast.literal_eval(m) if isinstance(m, str) and m.startswith("{") else {}
def tts_flags(r):
    seg = any(x["level2"] == "03_chen_giong_may" and x.get("kind") != "global" for x in r["rows"])
    glo = any(x["level2"] == "03_chen_giong_may" and x.get("kind") == "global" for x in r["rows"])
    return seg, glo
for S in ("v6natvi", "v6naten"):
    real = [r for r in recs if r["set"] == S and r["expected"] == "01" and r["final"] != "04"]
    print(f"\n===== {S}: {len(real)} tep that duoc cham")
    fl = []
    for r in real:
        s, g = tts_flags(r); m = meta(r)
        fl.append(dict(id=r["id"], kind=r["kind"], cfg=r["cfg"], seg=s, glo=g, any=s or g, src=m.get("source"), spk=r.get("_g") or m.get("speaker"),
                       fold=(fold.get(r["id"]) if fold else None), final=r["final"],
                       other=any(x["level2"] != "03_chen_giong_may" for x in r["rows"])))
    n_any = sum(f["any"] for f in fl)
    print(f"bi goi giong may: doan {sum(f['seg'] for f in fl)} ({sum(f['seg'] for f in fl)/len(fl):.1%}) · ca tep {sum(f['glo'] for f in fl)} ({sum(f['glo'] for f in fl)/len(fl):.1%}) · hop {n_any} ({n_any/len(fl):.1%})")
    print(f"  trong {n_any} tep do: chi bi kenh giong may goi (cac kenh khac im) = {sum(f['any'] and not f['other'] for f in fl)}")
    for key in ("src", "kind", "cfg", "fold"):
        tot = C.Counter(f[key] for f in fl); bad = C.Counter(f[key] for f in fl if f["any"])
        print(f"  theo {key}:", ", ".join(f"{k}: {bad[k]}/{tot[k]} ({bad[k]/tot[k]:.1%})" for k in sorted(tot, key=lambda k: -bad[k]/tot[k])[:12]))
    spk_bad = C.Counter(f["spk"] for f in fl if f["any"]); spk_tot = C.Counter(f["spk"] for f in fl)
    print(f"  so nguoi noi bi dinh: {len(spk_bad)} / {len(spk_tot)}; top:", ", ".join(f"{k} {v}/{spk_tot[k]}" for k, v in spk_bad.most_common(10)))
    json.dump(fl, open(os.path.join(OUT, f"fl_{S}.json"), "w"), ensure_ascii=False)
    # Req 6: tep ghep giong THAT (kieu ghep_* / da_ghep_*) co dong giong may
    gh = [r for r in recs if r["set"] == S and r["final"] != "04" and ("ghep" in r["kind"] or r["kind"].startswith("da_"))]
    g6 = [r for r in gh if any(tts_flags(r))]
    print(f"  Req6-xap-xi: tep ghep that bi goi may {len(g6)}/{len(gh)} ({len(g6)/max(1,len(gh)):.1%}) · doan {sum(tts_flags(r)[0] for r in g6)} · ca tep {sum(tts_flags(r)[1] for r in g6)}")
    for key, fn in (("src", lambda r: meta(r).get("source")), ("kind", lambda r: r["kind"]), ("fold", lambda r: fold.get(r["id"]) if fold else None)):
        tot = C.Counter(fn(r) for r in gh); bad = C.Counter(fn(r) for r in g6)
        print(f"    theo {key}:", ", ".join(f"{k}: {bad[k]}/{tot[k]}" for k in sorted(tot, key=lambda k: -bad[k]/tot[k])[:10]))
    # phat hien giong may
    for r in [r for r in recs if r["set"] == S and r["kind"].startswith("may")]:
        pass
    mk = C.Counter(); mt = C.Counter()
    for r in recs:
        if r["set"] == S and r["kind"].startswith("may"):
            mt[r["kind"]] += 1; mk[r["kind"]] += any(tts_flags(r))
    print("  bat giong may (co dong 03 may):", ", ".join(f"{k} {mk[k]}/{mt[k]}" for k in sorted(mt)) or "-")
# nguoi noi giong may trong tap hoc (vox, 8 nguoi) co trung nguoi bi goi nham khong?
tts_spk = {r.get("_g") for r in recs if r["set"] == "v6natvi" and r["kind"].startswith("may")}
print("\nnguoi noi cua cac tep giong may (natvi):", sorted(tts_spk))
