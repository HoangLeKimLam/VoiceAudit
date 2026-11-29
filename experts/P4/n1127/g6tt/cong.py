# -*- coding: utf-8 -*-
"""27/11 G6TT — cong DAT TRUOC (lanes/P4/moi_1116/BAO_G6TT.md): bo thuc te G6NT_FTBE (tt_rows_g6nt) so FBGE_FTBE ung vien (tt_rows_w6b2m3), nen vft4v.
  python experts/P4/n1127/g6tt/cong.py --md M"""
import argparse, json, os
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; VONG = os.path.join(KHO, "experts", "P4", "cache", "n1118_vong")
O = ["vi thay", "vi chen", "vi xoa", "vi vu oan", "en thay", "en chen", "en xoa", "en vu oan"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--md", required=True); a = ap.parse_args()
    R0 = json.load(open(os.path.join(VONG, "tt_rows_w6b2m3.json"))); R1 = json.load(open(os.path.join(VONG, "tt_rows_g6nt.json")))
    k0 = {k.split("|")[0]: v for k, v in R0.items() if k.endswith("|FBGE_FTBE")}; k1 = {k.split("|")[0]: v for k, v in R1.items()}
    bo = [b for b in k1 if b in k0]
    cell = lambda b, j: (k1[b][j], k0[b][j]) if (k0[b][j] and k1[b][j] and k0[b][j][1]) else None  # noqa: E731
    nv = [b for b in bo if (b.startswith("p4_that_ngoai_") or b == "p4_tepdai_dev_vi") and cell(b, 3)]
    tang = [f"{b} {cell(b, 3)[1][0]} → {cell(b, 3)[0][0]}" for b in nv if cell(b, 3)[0][0] - cell(b, 3)[1][0] > 1]
    s0, s1 = sum(cell(b, 3)[1][0] for b in nv), sum(cell(b, 3)[0][0] for b in nv)
    g = {}
    for j in range(8):
        a0 = a1 = n = 0
        for b in bo:
            c = cell(b, j)
            if c:
                a0 += c[1][0]; a1 += c[0][0]; n += c[1][1]
        g[j] = (a0, a1, n)
    gh = (g[0][0] + g[1][0], g[0][1] + g[1][1], g[0][2] + g[1][2])
    tut = [f"{b} {O[j]}: {cell(b, j)[1][0]}/{cell(b, j)[1][1]} → {cell(b, j)[0][0]}/{cell(b, j)[0][1]}" for b in bo for j in range(8)
           if cell(b, j) and "vu oan" not in O[j] and cell(b, j)[0][0] / cell(b, j)[0][1] - cell(b, j)[1][0] / cell(b, j)[1][1] < -0.02 and cell(b, j)[0][0] - cell(b, j)[1][0] < -1]
    goc = {j: k0.get("p4_dieukien_kenh:goc", [None] * 8)[j] for j in (0, 1)}; dk = []
    for b in bo:
        if b.startswith("p4_dieukien_kenh:") and b != "p4_dieukien_kenh:goc":
            for j in (0, 1):
                c = cell(b, j)
                if c and goc[j] and goc[j][0]:
                    r0, r1 = (c[1][0] / c[1][1]) / (goc[j][0] / goc[j][1]), (c[0][0] / c[0][1]) / (goc[j][0] / goc[j][1])
                    if r0 >= 0.6 > r1:
                        dk.append(f"{b} {O[j]} ×{r0:.2f} → ×{r1:.2f}")
    ok = [("5. vu oan tệp thật vi ngoài miền (that_ngoai vi + tepdai_dev_vi): tổng tăng ≤ 2 tệp VÀ không bộ nào tăng > 1 tệp", s1 - s0 <= 2 and not tang,
           f"{s0} → {s1}" + (f"; {', '.join(tang)}" if tang else "")),
          ("6. gộp vu oan vi / en tăng ≤ 1 điểm %", all(g[j][2] and (g[j][1] - g[j][0]) / g[j][2] <= 0.01 for j in (3, 7)), f"vi {g[3][0]} → {g[3][1]} / {g[3][2]}; en {g[7][0]} → {g[7][1]} / {g[7][2]}"),
          ("7. gộp bắt ghép (thay + chèn) vi không giảm", gh[1] >= gh[0], f"{gh[0]} → {gh[1]} / {gh[2]}"),
          ("8. không ô bắt nào tụt > 2 điểm % và > 1 tệp", not tut, f"{len(tut)} ô" + "".join(f"\n  - {x}" for x in tut)),
          ("9. không ô điều kiện kênh (ghép vi) rơi từ ≥ ×0,6 xuống < ×0,6", not dk, "; ".join(dk) or "không ô nào")]
    q = all(o for _, o, _ in ok)
    L = ["", "**Cổng thực tế G6TT (đặt trước, BAO_G6TT.md): G6NT_FTBE − FBGE_FTBE ứng viên** (nền vft4v, bao_kv, τ vi bỏ VSS)", ""] + \
        [f"- {k}: {v} {'✅' if o else '❌'}" for k, o, v in ok] + ["", f"⇒ **G6NT + A1R: {'QUA — đề nghị Long nhận' if q else 'TRƯỢT'}**", ""]
    open(a.md, "a", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
