# -*- coding: utf-8 -*-
"""WG ve (iii): cong bo thuc te tu tt_rows_<nen>.json / tt_rows_<ung>.json (du.py tt). Cot j: 0-2 vi thay / chen / xoa, 3 vi vu oan, 4-6 en, 7 en vu oan.
(a) #480 vu oan moi ngon ngu tang <= 1 diem %; (b) #480 khong bo nao them >= 3 tep that bi bao; (c) #430 o dieu kien kenh (ti le bat / o :goc cung
ngon ngu + loai) dang >= x0,6 van >= x0,6. Kem (khong phai cong): HUONG_NGOAI dong 36 — khong bo tang tep that > 1, khong o bat tut > 1 tep.
  python kiem_tt.py <nen> <ung> [--md M]"""
import json, os, sys
T = "/data/work/longvnm/local/VA_i8du/experts/P4/cache/n1205_tt_du"
NM = ("vi thay", "vi chèn", "vi xoá", "vi vu oan", "en thay", "en chèn", "en xoá", "en vu oan")


def main():
    n0, n1 = sys.argv[1], sys.argv[2]; R0, R1 = (json.load(open(os.path.join(T, f"tt_rows_{n}.json"))) for n in (n0, n1))
    keys = [k for k in R0 if k.endswith("|FBGE_FTBE") and k in R1]; L = [f"## Cổng bộ thực tế {n0} → {n1}", ""]
    vu = {}
    for j, lg in ((3, "vi"), (7, "en")):
        a0 = sum(R0[k][j][0] for k in keys if R0[k][j]); a1 = sum(R1[k][j][0] for k in keys if R1[k][j]); n = sum(R0[k][j][1] for k in keys if R0[k][j]); vu[lg] = (a0, a1, n)
    A = all((v[1] - v[0]) / v[2] <= 0.01 for v in vu.values())
    L.append(f"- (a) #480 vu oan mỗi ngôn ngữ tăng ≤ 1 điểm %: " + "; ".join(f"{lg} {v[0]}/{v[2]} → {v[1]}/{v[2]} ({(v[1] - v[0]) / v[2] * 100:+.2f})" for lg, v in vu.items()) + f" ⇒ {'✓' if A else '✗'}")
    th = [(k.split("|")[0], lg, R1[k][j][0] - R0[k][j][0]) for k in keys for j, lg in ((3, "vi"), (7, "en")) if R0[k][j] and R1[k][j] and R1[k][j][0] != R0[k][j][0]]
    B = not any(d >= 3 for _, _, d in th)
    L.append(f"- (b) #480 không bộ nào thêm ≥ 3 tệp thật bị báo: đổi {[f'{b} {lg} {d:+d}' for b, lg, d in th] or 'không'} ⇒ {'✓' if B else '✗'}")
    goc = next(k for k in keys if k.startswith("p4_dieukien_kenh:goc|")); bad, tx = [], []
    for k in keys:
        if not k.startswith("p4_dieukien_kenh:") or k == goc:
            continue
        for j in (0, 1, 2, 4, 5, 6):
            g0, g1, u, v = R0[goc][j], R1[goc][j], R0[k][j], R1[k][j]
            if not (g0 and g1 and u and v and g0[0] and g1[0]):
                continue
            r0, r1 = (u[0] / u[1]) / (g0[0] / g0[1]), (v[0] / v[1]) / (g1[0] / g1[1])
            if r0 >= 0.6 and r1 < 0.6:
                bad.append(f"{k.split('|')[0]} {NM[j]} ×{r0:.2f} → ×{r1:.2f}")
            if abs(r1 - r0) > 1e-9:
                tx.append(f"{k.split('|')[0].split(':')[1]} {NM[j]} ×{r0:.2f}→×{r1:.2f}")
    C = not bad
    L.append(f"- (c) #430 ô điều kiện kênh đang ≥ ×0,6 vẫn ≥ ×0,6: rơi {bad or 'không'}; ô đổi tỉ lệ: {tx or 'không'} ⇒ {'✓' if C else '✗'}")
    L.append(f"- ⇒ vế (iii) (#430 / #480): **{'QUA' if A and B and C else 'TRƯỢT'}**")
    up = [f"{b} {lg} {d:+d}" for b, lg, d in th if d > 1]
    dn = [f"{k.split('|')[0]} {NM[j]} {R0[k][j][0]}→{R1[k][j][0]}/{R0[k][j][1]}" for k in keys for j in (0, 1, 2, 4, 5, 6) if R0[k][j] and R1[k][j] and R0[k][j][0] - R1[k][j][0] > 1]
    ch = [f"{k.split('|')[0]} {NM[j]} {R0[k][j][0]}→{R1[k][j][0]}/{R0[k][j][1]}" for k in keys for j in (0, 1, 2, 4, 5, 6) if R0[k][j] and R1[k][j] and R0[k][j][0] != R1[k][j][0]]
    L += [f"- Kèm, không phải cổng (#589): HUONG_NGOAI dòng 36 — bộ tăng tệp thật > 1: {up or 'không'}; ô bắt tụt > 1 tệp: {dn or 'không'} ⇒ {'qua' if not up and not dn else 'trượt'}",
          f"- Mọi ô bắt đổi: {ch or 'không'}", ""]
    s = "\n".join(L); print(s)
    if "--md" in sys.argv:
        open(sys.argv[sys.argv.index("--md") + 1], "a", encoding="utf-8").write(s + "\n")


if __name__ == "__main__":
    main()
