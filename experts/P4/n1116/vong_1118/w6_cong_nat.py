# dieu phoi 18/11: cong NHAN cho CONG VA fmin (dat truoc, CONTEXT #367, 19/11 19:00, nhu cong W12 #353)

import json,os
C="experts/P4/cache/n1113_thuoc_cuoi"; S=["vft4v","vft4vs1","vft4vs2"]
L=lambda b,s: json.load(open(f"{C}/cuoi_gt_{b}_{s}_ns005.json"))
A={s:L("p4_ge_fbgme3f3",s) for s in S}; B={s:L("p4_w6be",s) for s in S}
m=lambda R,lg,k: sum(R[s][lg][k] for s in S)/3
d7={lg:m(B,lg,"7b")-m(A,lg,"7b") for lg in ("vi","en")}
tg=[lg for lg in ("vi","en") if d7[lg]>=0.02]
ok=[("7b vi hoac en TB 3 seed >= +0,02", bool(tg), f"vi {d7['vi']:+.4f}, en {d7['en']:+.4f}"),
    ("7a vi TB >= -0,005", m(B,"vi","7a")-m(A,"vi","7a")>=-0.005, f"{m(B,'vi','7a')-m(A,'vi','7a'):+.4f}"),
    ("vu oan vi (vg + v03, tong 3 seed) <= +1", sum(B[s]["vi"]["vg"]+B[s]["vi"]["v03"] for s in S)-sum(A[s]["vi"]["vg"]+A[s]["vi"]["v03"] for s in S)<=1,
     f"{sum(A[s]['vi']['vg']+A[s]['vi']['v03'] for s in S)} -> {sum(B[s]['vi']['vg']+B[s]['vi']['v03'] for s in S)}"),
    ("(bao them) lai 7b duong o >= 2/3 nen", True,
     "; ".join(f"{s} {lg} {B[s][lg]['7b']-A[s][lg]['7b']:+.4f}" for s in S for lg in ("vi","en")))]
vu_en=f"(ngoai cong) vu oan en (vg + v03, tong 3 seed): {sum(A[s]['en']['vg']+A[s]['en']['v03'] for s in S)} -> {sum(B[s]['en']['vg']+B[s]['en']['v03'] for s in S)}"
q=all(o for _,o,_ in ok)
txt="\n".join(["","**Cong nhan W6 (dat truoc, CONTEXT #367, 19/11 19:00, nhu cong W12 #353): W6BE (LoRA doan 6 s seed 0, 3 nen) - FBGME3_FTBE3, thuoc cuoi**",""]+[f"- {k}: {v} {'OK' if o else 'X'}" for k,o,v in ok]+[f"- {vu_en}","",f"=> **W6 natvi: {'QUA' if q else 'TRUOT'}**",""])
open("experts/P4/dem/N1118_W6_TC.md","a").write(txt+"\n"); print(txt)
json.dump({"qua":q,"d7":d7},open("experts/P4/cache/n1118_vong/w6/CONG_w6_nat.json","w"))
open(f"experts/P4/cache/n1118_vong/w6/{'QUA' if q else 'TRUOT'}","w").write(txt)
