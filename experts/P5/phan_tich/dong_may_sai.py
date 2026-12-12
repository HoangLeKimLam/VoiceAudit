# P5 · 05/12: liet ke dong 'may' MOT DOAN khong khop doan may that (dong sai -> ha 8a P) theo loai tep (natvi goc, thuoc moi)
#   .venv/bin/python experts/P5/phan_tich/dong_may_sai.py gt_p5_<ten>
import sys,collections; sys.path.insert(0,".")
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
tag=sys.argv[1]
ctx=F9.Ctx9(tag,tag,tag,F.NAT_SETS)
recs=ctx.cham(ctx.records(0.005,0.005,0.0025,0.0025))
c=collections.Counter(); vd=collections.defaultdict(list); nmay=0
for r in recs:
    if r["set"]!="v6natvi": continue
    edits=list((r.get("_m") or {}).get("edits") or []); et=[RC.edit_type(e) for e in edits]
    if "may_file" in et: continue
    rows=RC.live_rows(r); rt=[RC.row_type(x) for x in rows]
    true=[e for e,t in zip(edits,et) if t=="may" and RC.is_segment(e)]
    for x,t in zip(rows,rt):
        if t!="may" or not RC.is_segment(x): continue
        nmay+=1
        if any(RC.seg_match(e,x,"may") for e in true): continue
        k=r.get("kind") or "/".join(sorted({str(e.get("level2")) for e in edits})) or "that"
        c[k]+=1; vd[k].append(f'{r["id"]}@{x["start"]:.1f}-{x["end"]:.1f} p{x.get("p",0):.2f}')
print(f"dong may mot doan: {nmay} · sai {sum(c.values())}")
for k,n in c.most_common(): print(f"{n:4d} {k:30s} {' '.join(vd[k][:3])}")
