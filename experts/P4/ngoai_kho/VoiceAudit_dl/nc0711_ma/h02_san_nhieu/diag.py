import pickle, numpy as np, json, sys
sys.argv=['x','1']
FN = ["lvl", "|lvl|", "hb", "|hb|", "dpsd", "|dflat|", "dIS", "spike", "dip", "nen_dB", "n_s"]
rows = pickle.load(open("rows.pkl", "rb"))
D = FN.index("dip")
for lang in ("vi","en"):
    neg=[r for r in rows if r[1]==0 and r[2]==lang and r[4] is not None]
    d=np.array([r[4][D] for r in neg]); o=np.argsort(d)
    print(lang, "dip am: p1 %.1f p0.1 %.1f min %.1f" % (np.quantile(d,0.01), np.quantile(d,0.001), d.min()))
    print("  10 am sau nhat:", [(neg[k][0], round(d[k],1), round(neg[k][4][FN.index('nen_dB')],1)) for k in o[:10]])
    for bo in ("tusinh_fio10","tusinh_xf10","tusinh_cung"):
        p=np.array([r[4][D] for r in rows if r[0]==bo and r[2]==lang and r[4] is not None])
        print(f"  {bo}: dip trung vi {np.median(p):.1f}, p10 {np.quantile(p,0.1):.1f}, p90 {np.quantile(p,0.9):.1f}")
    # theo tep: max diem tren cac khoang lang cua tep that (dip am nhat), nguong p99.5 theo tep
    by={}
    for r in neg: by.setdefault(r[3],[]).append(r[4][D])
    fm=np.array([min(v) for v in by.values()])
    th=np.quantile(fm,0.005)
    p=np.array([r[4][D] for r in rows if r[0]=="tusinh_fio10" and r[2]==lang and r[4] is not None])
    print(f"  theo tep: {len(fm)} tep that, nguong dip p0.5 theo tep {th:.1f} dB -> fio10 bat {np.mean(p<th):.1%}; nguong p5 theo tep {np.quantile(fm,0.05):.1f} -> {np.mean(p<np.quantile(fm,0.05)):.1%}")
