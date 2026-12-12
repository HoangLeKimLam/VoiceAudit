## Kết quả natvi (tự sinh, `a2s.py bao`)

Đếm trên tập định giá lưới (`cuc_bo.dem`): mối xoá vi bắt / tệp thật bị báo / tệp thật có dòng xoá

| seed | W6B2M3_DU | MULCQG_DU | MULCQS_DU |
|---|---|---|---|
| vft4v | 160 / 502 · 14 · 3 | 214 / 502 · 14 · 3 | 214 / 502 · 14 · 3 |
| vft4vs1 | 165 / 502 · 14 · 4 | 223 / 502 · 14 · 4 | 222 / 502 · 14 · 4 |
| vft4vs2 | 159 / 502 · 17 · 5 | 222 / 502 · 17 · 5 | 222 / 502 · 17 · 5 |

Thước cuối, A2X + A1R, TB 3 nền (Δ = MULCQS − MULCQG_DU; theo nền)

| lg | chỉ số | W6B2M3_DU | MULCQG_DU | MULCQS_DU | Δ vs MULCQG | Δ theo nền |
|---|---|---|---|---|---|---|
| vi | 7a | 0.8238 | 0.8228 | 0.8228 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 7b | 0.4739 | 0.5340 | 0.5341 | +0.0000 | +0.001 / -0.001 / +0.001 |
| vi | 10g | 0.7311 | 0.7292 | 0.7292 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 10x | 0.3453 | 0.4542 | 0.4535 | -0.0007 | +0.000 / -0.002 / +0.000 |
| vi | 11g | 0.8255 | 0.8258 | 0.8258 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | vg (tổng 3 nền) | 12 | 12 | 12 | | |
| vi | v03 (tổng 3 nền) | 19 | 20 | 20 | | |
| en | 7a | 0.8714 | 0.8715 | 0.8715 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 7b | 0.6773 | 0.6773 | 0.6773 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10g | 0.8332 | 0.8352 | 0.8352 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10x | 0.6124 | 0.6124 | 0.6124 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 11g | 0.8683 | 0.8698 | 0.8698 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | vg (tổng 3 nền) | 15 | 15 | 15 | | |
| en | v03 (tổng 3 nền) | 27 | 27 | 27 | | |

Thước cuối, A2X, TB 3 nền (Δ = MULCQS − MULCQG_DU; theo nền)

| lg | chỉ số | W6B2M3_DU | MULCQG_DU | MULCQS_DU | Δ vs MULCQG | Δ theo nền |
|---|---|---|---|---|---|---|
| vi | 7a | 0.8224 | 0.8212 | 0.8212 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 7b | 0.4742 | 0.5342 | 0.5343 | +0.0000 | +0.001 / -0.001 / +0.001 |
| vi | 10g | 0.7299 | 0.7281 | 0.7281 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 10x | 0.3453 | 0.4542 | 0.4535 | -0.0007 | +0.000 / -0.002 / +0.000 |
| vi | 11g | 0.8089 | 0.8088 | 0.8088 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | vg (tổng 3 nền) | 12 | 12 | 12 | | |
| vi | v03 (tổng 3 nền) | 19 | 20 | 20 | | |
| en | 7a | 0.8704 | 0.8704 | 0.8704 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 7b | 0.6773 | 0.6773 | 0.6773 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10g | 0.8302 | 0.8302 | 0.8302 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10x | 0.6124 | 0.6124 | 0.6124 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 11g | 0.8566 | 0.8566 | 0.8566 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | vg (tổng 3 nền) | 15 | 15 | 15 | | |
| en | v03 (tổng 3 nền) | 27 | 27 | 27 | | |

**Cổng natvi (đặt trước, BAO_A2S.md; A2X + A1R, TB 3 nền):**

- 7b vi ≥ MULCQG_DU − 0,005: 0.5341 >= 0.5290 ✅
- tệp thật vi bị báo (vg + v03, tổng 3 nền) ≤ MULCQG_DU: 32.0000 <= 32.0000 ✅
- 7a vi ≥ nền DU − 0,005: 0.8228 >= 0.8188 ✅
- 10g vi ≥ nền DU − 0,005: 0.7292 >= 0.7261 ✅

⇒ **MULCQS_DU natvi: QUA**


Z0 theo fold: {0: 4.25, 1: 4.25, 2: 4.2890625, 3: 4.25, 4: 3.939453125}
## Chọn X (tự sinh, `a2s.py chon`)

Đơn vị natvi = (seed, mối xoá) có ≥ 1 đỉnh được cộng lưới trong ±0.3 s: 512. Đỉnh rút lặng được cộng (z ±0,5 s quanh chỗ nối > Z0): 917 / 1741.

| fold k (X chọn bằng fold khác) | X=20: giữ mối / chặn rút lặng | X=25: giữ mối / chặn rút lặng | X=30: giữ mối / chặn rút lặng | X=35: giữ mối / chặn rút lặng | X=40: giữ mối / chặn rút lặng | X chọn |
|---|---|---|---|---|---|---|
| 0 | 0.932 / 619 | 0.946 / 548 | 0.997 / 471 | 1.000 / 371 | 1.000 / 216 | 30 |
| 1 | 0.959 / 675 | 0.979 / 569 | 1.000 / 473 | 1.000 / 381 | 1.000 / 217 | 30 |
| 2 | 0.913 / 634 | 0.941 / 549 | 0.998 / 469 | 1.000 / 367 | 1.000 / 205 | 30 |
| 3 | 0.929 / 680 | 0.949 / 577 | 0.998 / 484 | 1.000 / 387 | 1.000 / 226 | 30 |
| 4 | 0.924 / 680 | 0.948 / 605 | 0.998 / 531 | 1.000 / 426 | 1.000 / 240 | 30 |

Toàn bộ (báo, không dùng để chọn):

| X | mối natvi giữ | đỉnh rút lặng trong lặng: tất cả | p4_hoc_am_mien | natvi | naten | đỉnh tệp thật natvi bị chặn |
|---|---|---|---|---|---|---|
| 20 | 0.932 (477 / 512) | 822 / 917 | 477 / 477 | 216 / 311 | 129 / 129 | 0 / 14 |
| 25 | 0.953 (488 / 512) | 712 / 917 | 473 / 477 | 110 / 311 | 129 / 129 | 0 / 14 |
| 30 | 0.998 (511 / 512) | 607 / 917 | 434 / 477 | 48 / 311 | 125 / 129 | 0 / 14 |
| 35 | 1.000 (512 / 512) | 483 / 917 | 355 / 477 | 26 / 311 | 102 / 129 | 0 / 14 |
| 40 | 1.000 (512 / 512) | 276 / 917 | 209 / 477 | 10 / 311 | 57 / 129 | 0 / 14 |

X theo fold: {0: 30, 1: 30, 2: 30, 3: 30, 4: 30}

| bound | moi xoa vi bat / tong | tep that bao (moi dong) | tep that bao (dong xoa) |
|---|---|---|---|
| gt_p4_w6b2m3_vft4v_ns005 | 160 / 502 | 14 | 3 |
| gt_p4_w6b2m3mulcqg_vft4v_ns005 | 214 / 502 | 14 | 3 |
| gt_p4_w6b2m3mulcqs_vft4v_ns005 | 214 / 502 | 14 | 3 |
| gt_p4_w6b2m3_vft4vs1_ns005 | 165 / 502 | 14 | 4 |
| gt_p4_w6b2m3mulcqg_vft4vs1_ns005 | 223 / 502 | 14 | 4 |
| gt_p4_w6b2m3mulcqs_vft4vs1_ns005 | 222 / 502 | 14 | 4 |
| gt_p4_w6b2m3_vft4vs2_ns005 | 159 / 502 | 17 | 5 |
| gt_p4_w6b2m3mulcqg_vft4vs2_ns005 | 222 / 502 | 17 | 5 |
| gt_p4_w6b2m3mulcqs_vft4vs2_ns005 | 222 / 502 | 17 | 5 |

# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | W6B2M3_DU | 0.8224 | 0.4742 | 0.7299 | 0.3453 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.820 / 0.822 | 3/3 |
| cuoi | MULCQG_DU | 0.8212 | 0.5342 | 0.7281 | 0.4542 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.818 / 0.821 | 3/3 |
| cuoi | MULCQS_DU | 0.8212 | 0.5343 | 0.7281 | 0.4535 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.818 / 0.821 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

```
X theo fold: {0: 30.0, 1: 30.0, 2: 30.0, 3: 30.0, 4: 30.0}
h6w6b2m3mulcqs_vft4v: {'ung': 2769, 'cong': 453, 'bo_ghep': 412, 'bo_lang': 7} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqs_vft4v.pkl
h6w6b2m3mulcqs_vft4vs1: {'ung': 2769, 'cong': 489, 'bo_ghep': 368, 'bo_lang': 8} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqs_vft4vs1.pkl
h6w6b2m3mulcqs_vft4vs2: {'ung': 2769, 'cong': 490, 'bo_ghep': 378, 'bo_lang': 4} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqs_vft4vs2.pkl
kiem X=1e9 vs h6w6b2m3mulcqg_vft4v: {'ung': 2769, 'cong': 460, 'bo_ghep': 412}; tep lech 0 / 9010 []
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqs_vft4v_ns005.pkl
GOC vft4v 10g vi 0.7401 7a vi 0.8249
A1R vft4v 10g vi 0.7435 7a vi 0.8268
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqs_vft4vs1_ns005.pkl
GOC vft4vs1 10g vi 0.7209 7a vi 0.8179
A1R vft4vs1 10g vi 0.7164 7a vi 0.8196
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqs_vft4vs2_ns005.pkl
GOC vft4vs2 10g vi 0.7232 7a vi 0.8209
A1R vft4vs2 10g vi 0.7277 7a vi 0.8221
```
