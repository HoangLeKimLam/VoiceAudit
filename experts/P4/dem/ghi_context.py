# -*- coding: utf-8 -*-
"""P4: ghi mot muc vao CONTEXT.md theo luat cua tep: dong nhat ky §0 so tiep theo CHEN XUONG CUOI bang + doan van o cuoi tep.
Dung: python experts/P4/dem/ghi_context.py "<muc>" "<tom tat §0>" < noi_dung"""
import re, sys, time
p = "CONTEXT.md"; L = open(p, encoding="utf-8").read().rstrip().split("\n")
idx = [k for k, l in enumerate(L) if re.match(r"^\| \d+ \| \d\d/\d\d", l)]
n = max(int(L[k].split("|")[1]) for k in idx) + 1
t = time.strftime("%d/%m %H:%M")
L.insert(idx[-1] + 1, f"| {n} | {t} | {sys.argv[1]} | {sys.argv[2]} |")
L += ["", f"**[#{n} · {t}] {sys.argv[1]}** — {sys.stdin.read().strip()}"]
open(p, "w", encoding="utf-8").write("\n".join(L) + "\n")
print("CONTEXT #", n)
