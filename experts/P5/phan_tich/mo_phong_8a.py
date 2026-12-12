# P5 · mo phong luat giai ma: tep co dong 03_chen_giong_may toan tep -> dong ghep mot doan doi thanh giong may (DE_XUAT/2411). Can cache gt_<tag> cua ghep_thu.
#   .venv/bin/python experts/P5/phan_tich/mo_phong_8a.py
import sys,copy,collections; sys.path.insert(0,".")
from v6.boundary import fuse9 as F9, fusion as F
from v6.natural import req_check as RC
tag=sys.argv[1] if len(sys.argv)>1 else "gt_p5_e1m_tam"
ctx=F9.Ctx9(tag,tag,tag,F.NAT_SETS)
recs=ctx.records(0.005,0.005,0.0025,0.0025)
recs=ctx.cham(recs) if hasattr(ctx,'cham') else recs   # 05/12: thuoc 04/12 bo VSS khoi chi so (quyet dinh 22)
def conv(r,drop):
    r=copy.deepcopy(r); rows=r.get("rows") or []
    if not any(x.get("level2")=="03_chen_giong_may" and x.get("kind")=="global" for x in rows): return r
    out=[]
    for x in rows:
        if RC.row_type(x)=="ghep" and RC.is_segment(x): x=dict(x,level2="03_chen_giong_may")
        if drop and x.get("level2")=="03_chen_giong_may" and x.get("kind")=="global" and any(RC.is_segment(y) and RC.row_type(y)=="ghep" for y in rows): continue
        out.append(x)
    r["rows"]=out; return r
for name,f in (("goc",lambda r:r),("doi_ghep",lambda r:conv(r,False)),("doi_ghep+bo_toan",lambda r:conv(r,True))):
    by=collections.defaultdict(list)
    for r in recs: by[r["set"]].append(f(r))
    for s in ("v6natvi","v6naten"):
        m=RC.metrics(by[s]); g=lambda k: round(float(m.get(k,float('nan'))),3)
        print(f"{name:18s} {s} 8a {g('8a')} (P {g('8a_P')} R {g('8a_R')}) 8b {g('8b')} Req6 {g('6')} Req1 {g('1')} Req4 {g('4')} 7a {g('7a')}")
