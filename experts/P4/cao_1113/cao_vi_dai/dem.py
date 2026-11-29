# -*- coding: utf-8 -*-
"""cao_vi_dai buoc 9: dem theo o (tep / nguoi) tren manifest + danh sach nghe tay (>= 24 tep ngau nhien, rai deu o).
O: thao tac (xoa_loi / ghep_thay / ghep_chen / nguyen_ban) x nhom do dai (1-5 phut, >= 5 phut) ; 'cach_dau_5p' = co cho sua start > 300 s;
vi tri dau / giua / cuoi. DAT khi >= 10 tep va >= 5 nguoi.
  .venv/bin/python -X utf8 -B experts/P4/cao_1113/cao_vi_dai/dem.py data_labels/v6/p4_cao_vi_dai/manifest.json [--nghe ra.tsv] [--bo-co]"""
import collections, json, os, random, sys

import soundfile as sf

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
V4 = os.path.join(BASE, "data_labels", "realistic_v4")


def main():
    mp = sys.argv[1]
    recs = json.load(open(mp, encoding="utf-8"))
    if "--bo-co" in sys.argv:                                               # chi ban ghi dung_de_hoc (bo tam_loai / chinh_sach / ngoai_pham_vi)
        recs = [r for r in recs if not (r["meta"].get("tam_loai") or r["meta"].get("chinh_sach") or r["meta"].get("ngoai_pham_vi"))]
    o = collections.defaultdict(lambda: [0, set()])
    gio = collections.Counter()
    for r in recs:
        m = r["meta"]
        dur = sf.info(os.path.normpath(os.path.join(V4, r["wav"]))).duration
        r["_dur"] = dur
        nhom = ">=5p" if dur >= 300 else "1-5p" if dur >= 60 else "<1p"
        keys = [(r["kind"], nhom), (r["kind"], "1-10p")]
        if r["kind"] != "nguyen_ban":
            if dur >= 300 and any(e["start"] > 300 for e in m["edits"]):
                keys.append((r["kind"], ">=5p & sua cach dau >5p"))
            for e in m["edits"]:
                keys.append((r["kind"], "vi_tri_" + e["vi_tri"]))
        else:
            gio["that"] += dur
        for k in keys:
            o[k][0] += 1
            o[k][1].add(m["person"])
    print(f"| thao tac | o | tep | nguoi | dat (>=10 tep, >=5 nguoi) |\n|---|---|---|---|---|")
    for (kind, nhom), (n, ps) in sorted(o.items()):
        print(f"| {kind} | {nhom} | {n} | {len(ps)} | {'DAT' if n >= 10 and len(ps) >= 5 else 'chua'} |")
    np_ = sum(len(r['meta']['edits']) for r in recs if r['kind'] != 'nguyen_ban')
    print(f"\ntong {len(recs)} ban ghi; {np_} cho sua (duong); {len({r['meta']['person'] for r in recs})} nguoi (kenh); tep that {gio['that'] / 3600:.2f} gio")
    for k in ("xoa_loi", "ghep_thay", "ghep_chen"):
        print(f"  {k}: {sum(len(r['meta']['edits']) for r in recs if r['kind'] == k)} cho sua duong, "
              f"{sum(1 for r in recs if r['kind'] == k for e in r['meta']['edits'] if e['start'] > 300)} cho cach dau > 5 phut")
    if "--nghe" in sys.argv:
        rng = random.Random(13)
        by = collections.defaultdict(list)
        for r in recs:
            by[r["kind"]].append(r)
        pick = []
        for k in sorted(by):
            pick += rng.sample(by[k], min(6, len(by[k])))
        with open(sys.argv[sys.argv.index("--nghe") + 1], "w", encoding="utf-8") as f:
            f.write("id\tkind\tperson\tdur_s\twav\tcho_sua (start-end s, vi tri)\tcan nghe\n")
            for r in pick:
                ed = "; ".join(f"{e['start']:.2f}-{e['end']:.2f} {e['vi_tri']}" for e in r["meta"]["edits"])
                hoi = ("ca tep: mot lan ghi lien tuc? co nhac nen / cat dung / doi nguoi? dung tieng Viet?" if r["kind"] == "nguyen_ban"
                       else "nghe +-3 s quanh tung cho sua: co dung cho bao? lay tu vao giua tu? phan con lai sach?")
                f.write(f"{r['id']}\t{r['kind']}\t{r['meta']['person']}\t{r['_dur']:.1f}\t{os.path.normpath(os.path.join(V4, r['wav']))}\t{ed}\t{hoi}\n")
        print("nghe:", len(pick), "tep ->", sys.argv[sys.argv.index("--nghe") + 1])


if __name__ == "__main__":
    main()
