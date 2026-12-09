# -*- coding: utf-8 -*-
"""Tom tat bang bo ngoai (do_ngoai.py) theo nhom va so sanh nhieu mo hinh: thao tac MOT DOAN -> kenh dung loai (den / voi);
thao tac CA TEP va tep 01 -> "co dong 02 bat ky" (nhan tep). CLI: python experts/P3/p3_v3/tom_tat_ngoai.py a.md b.md ..."""
import sys, collections, os


def load(p):
    rows = {}
    for l in open(p, encoding="utf-8"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) == 13 and c[0] in ("p3nen", "p3giong", "p3vc", "p3haikenh"):
            rows[tuple(c[:7])] = (int(c[7]), [float(x) for x in c[8:]])
    return rows


def col_of(lab, kind):
    if lab == "02" and kind == "nen_cuc_bo":
        return 0
    if lab == "02" and kind == "giong_cuc_bo":
        return 1
    return 4


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tabs = [load(p) for p in sys.argv[1:]]
    g = collections.defaultdict(lambda: [0] + [0.0] * len(tabs))
    for k, (n, _) in tabs[0].items():
        if not all(k in t for t in tabs):
            continue
        bo, lg, lab, kind, tool, par, held = k
        grp = (bo, lg, lab, kind, "giu kin" if held == "co" else ("<2nc" if par in ("1.0", "1.5") else ""))
        g[grp][0] += n
        for j, t in enumerate(tabs):
            g[grp][j + 1] += n * t[k][1][col_of(lab, kind)]
    names = [os.path.basename(p).replace("p3v3_ngoai_p3v2_seq_", "").replace(".md", "") for p in sys.argv[1:]]
    print("| bo | ngon ngu | nhan | kieu | nhom | n | " + " | ".join(names) + " |")
    print("|---" * (6 + len(names)) + "|")
    for k, v in sorted(g.items()):
        print("| " + " | ".join(k) + f" | {v[0]} | " + " | ".join(f"{x / v[0]:.2f}" for x in v[1:]) + " |")


if __name__ == "__main__":
    main()
