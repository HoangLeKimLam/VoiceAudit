# q03 X1 (ban chep cong.py X0, cung luat dat truoc): cong §7 (dat truoc, lanes/P4/nghien_cuu_1111b/q03_xoa_tvien.md) tren N1111_Q03_X1.md + STACK (N1111_Q03_X1_STACK.md vs N1111_M01_A2_CHONG.md)
import re
import sys
OUT = sys.argv[1] if len(sys.argv) > 1 else "experts/P4/dem/N1111_Q03_X1.md"; NS = ("vft4v", "vft4vs1", "vft4vs2"); QD = ("0.002", "0.004", "0.0075", "0.01", "0.02")
R = {}
for l in open(OUT, encoding="utf-8"):
    m = re.match(r"\| (vft4v\w*) \| ([\d.]+) \| (\w+) \| \| \((b1?)\)", l)
    if m:
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        R[(m.group(1), m.group(2), {"q03x1": "x0", "q03x0": "ref"}.get(m.group(3).rsplit("_", 1)[0], "nen"), m.group(4))] = (c[5], float(c[-2]), float(c[-1]))
vo = lambda s: int(s.split("/")[0].replace("thô", "").strip())  # noqa: E731
try:
    b7 = [(R[(n, "0.005", "nen", "b")][2], R[(n, "0.005", "x0", "b")][2]) for n in NS]
    d7 = [x - b for b, x in b7]
    dai = [R[(n, q, "x0", "b")][2] - R[(n, q, "nen", "b")][2] for n in NS for q in QD]
    vu = [(vo(R[(n, "0.005", "nen", "b")][0]), vo(R[(n, "0.005", "x0", "b")][0])) for n in NS]
    en = [R[(n, "0.005", "x0", "b1")][2] - R[(n, "0.005", "nen", "b1")][2] for n in NS]
    entho = [vo(R[(n, "0.005", "x0", "b1")][0]) for n in NS]
    a7 = [R[(n, "0.005", "x0", k)][1] - R[(n, "0.005", "nen", k)][1] for n in NS for k in ("b", "b1")]
except KeyError as e:
    print(f"\n## CỔNG §7: THIẾU SỐ {e} ⇒ không kết luận"); raise SystemExit
def stack(fn, pre):
    t, cur = {}, None
    for l in open(fn, encoding="utf-8"):
        if l.startswith("## "): cur = l.split()[1]
        m = re.match(r"\| (vi|en) \| A1\+A2≤20s \|", l)
        if m and cur and cur.startswith(pre):
            c = [x.strip() for x in l.strip().strip("|").split("|")]
            t[(cur[len(pre):], m.group(1))] = [float(x) for x in c[2:8]]   # 7a 7b Req4 R10g R10x R11g
    return t
try:
    S0, S1 = stack("experts/P4/dem/N1111_M01_A2_CHONG.md", "m01_nen_vi_"), stack("experts/P4/dem/N1111_Q03_X1_STACK.md", "q03x1_")
    st = {(n, l): (S0[(n, l)], S1[(n, l)]) for n in NS for l in ("vi", "en")}
except Exception as e:  # noqa: BLE001
    st = {}; print(f"(STACK: không đọc được — {e})")
c1 = sum(d7) / 3 >= 0.03 and sum(d > 0 for d in d7) >= 2
c2 = sum(dai) / len(dai) >= 0.02 and sum(d > 0 for d in dai) >= 10
c3 = all(x <= b + 1 for b, x in vu) and all(v == 0 for v in entho)
tb_en = sum(en) / 3
c5 = all(sum(a7[k::2]) / 3 >= -0.005 for k in (0, 1))
if st:
    r10en = sum(st[(n, "en")][1][3] - st[(n, "en")][0][3] for n in NS) / 3
    r11 = min(sum(st[(n, l)][1][5] for n in NS) / 3 for l in ("vi", "en"))
    c5 = c5 and r10en >= -0.005 and r11 >= 0.80
print("\n## Tóm tắt @ 0,5 % (so đúng seed nền STACK = m01_nen_vi_<n>; cột «X0» trong bảng này là X1)")
print("| nền | 7b vi (b) nền → X0 | vu oan vi (b) nền → X0 | 7b en (b1) nền → X0 | vu oan en thô X0 |")
print("|---|---|---|---|---|")
for n, (b, x), (vb, vx), e, t in zip(NS, b7, vu, en, entho):
    print(f"| {n} | {b:.3f} → {x:.3f} ({x - b:+.3f}) | {vb} → {vx} | {R[(n, '0.005', 'nen', 'b1')][2]:.3f} → {R[(n, '0.005', 'x0', 'b1')][2]:.3f} ({e:+.3f}) | {t}/53 |")
if st:
    print("\n| STACK (giải mã A1 + A2 ≤ 20 s) | lang | 7a | 7b | Req 10 ghép | Req 10 xoá | Req 11 ghép |\n|---|---|---|---|---|---|---|")
    for (n, l), (a, b) in st.items():
        print(f"| {n} | {l} | {a[0]:.3f} → {b[0]:.3f} | {a[1]:.3f} → {b[1]:.3f} | {a[3]:.3f} → {b[3]:.3f} | {a[4]:.3f} → {b[4]:.3f} | {a[5]:.3f} → {b[5]:.3f} |")
print(f"\nΔ dải vi (b) f03 {'/'.join(QD)} × 3 nền: " + " ".join(f"{d:+.3f}" for d in dai))
ok = c1 and c2 and c3 and c5
en_qd = "NHẬN en" if tb_en >= 0.02 else ("giữ en" if tb_en >= -0.01 else "CHỈ bật vi")
print(f"\n## CỔNG §7: {'ĐẠT' if ok else 'BẠI'} — (1) 7b vi TB Δ {sum(d7)/3:+.3f} ≥ +0,03 & >0 ≥ 2/3 ({sum(d > 0 for d in d7)}/3): {'đạt' if c1 else 'TRƯỢT'}; "
      f"(2) dải TB {sum(dai)/len(dai):+.3f} ≥ +0,02 & ≥ 10/15 dương ({sum(d > 0 for d in dai)}/15): {'đạt' if c2 else 'TRƯỢT'}; "
      f"(3) vu oan vi (b) {'/'.join(str(x) for _, x in vu)} vs {'/'.join(str(b) for b, _ in vu)} (≤ +1), en thô {'/'.join(map(str, entho))}/53: {'đạt' if c3 else 'TRƯỢT'}; "
      f"(4) 7b en TB Δ {tb_en:+.3f} ⇒ {en_qd}; (5) 7a / Req 10 ghép en / Req 11: {'đạt' if c5 else 'TRƯỢT'}; (6) RTF, (7) T4.5: CHƯA ĐO trong job này")
# So X1 voi X0 (neu X0 da cham: dong arm q03x0_<n> trong cung bang)
if all((n, "0.005", "ref", "b") in R for n in NS):
    print("\n## X1 so với X0 @ 0,5 % (chỉ báo)\n| nền | 7b vi (b) X0 → X1 | vu oan vi (b) X0 → X1 | 7b en (b1) X0 → X1 | 7a vi X0 → X1 |\n|---|---|---|---|---|")
    for n in NS:
        r0, r1, e0, e1 = R[(n, "0.005", "ref", "b")], R[(n, "0.005", "x0", "b")], R[(n, "0.005", "ref", "b1")], R[(n, "0.005", "x0", "b1")]
        print(f"| {n} | {r0[2]:.3f} → {r1[2]:.3f} | {vo(r0[0])} → {vo(r1[0])} | {e0[2]:.3f} → {e1[2]:.3f} | {r0[1]:.3f} → {r1[1]:.3f} |")
    dx = [R[(n, q, "x0", "b")][2] - R[(n, q, "ref", "b")][2] for n in NS for q in QD + ("0.005",)]
    print(f"Δ X1 − X0 7b vi trên 6 mức f03 × 3 nền: TB {sum(dx) / len(dx):+.3f}, dương {sum(d > 0 for d in dx)}/{len(dx)}")
else:
    print("\n(X0 chưa có bound gt_p4_q03x0_*_ns005 lúc chấm ⇒ không so X1 với X0)")
