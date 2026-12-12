## Kết quả en (tự sinh, `a3k/du.py bao --lg en`)

Thước cuối, giải mã A2X, TB 3 nền (Δ theo nền so nền DU):

| lg | chỉ số | nền DU | MULCQG DU | MULCQKE | Δ so nền | Δ theo nền |
|---|---|---|---|---|---|---|
| vi | 7a | 0.8224 | 0.8212 | 0.8224 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 7b | 0.4742 | 0.5342 | 0.4742 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 10g | 0.7299 | 0.7281 | 0.7299 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 10x | 0.3453 | 0.4542 | 0.3453 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 11g | 0.8089 | 0.8088 | 0.8089 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 4 | 0.0242 | 0.0248 | 0.0242 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | vg (tổng 3 nền) | 12 | 12 | 12 | | 9 / 8 / 14 |
| vi | v03 (tổng 3 nền) | 19 | 20 | 19 | | 9 / 8 / 14 |
| en | 7a | 0.8704 | 0.8704 | 0.8693 | -0.0011 | +0.001 / -0.002 / -0.002 |
| en | 7b | 0.6773 | 0.6773 | 0.6389 | -0.0384 | -0.030 / -0.039 / -0.046 |
| en | 10g | 0.8302 | 0.8302 | 0.8299 | -0.0003 | +0.000 / +0.000 / -0.001 |
| en | 10x | 0.6124 | 0.6124 | 0.5551 | -0.0573 | -0.037 / -0.072 / -0.063 |
| en | 11g | 0.8566 | 0.8566 | 0.8573 | +0.0007 | -0.000 / +0.001 / +0.001 |
| en | 4 | 0.0251 | 0.0251 | 0.0246 | -0.0005 | -0.002 / +0.000 / +0.000 |
| en | vg (tổng 3 nền) | 15 | 15 | 15 | | 15 / 12 / 14 |
| en | v03 (tổng 3 nền) | 27 | 27 | 26 | | 15 / 12 / 14 |

Thước cuối, giải mã A2X + A1R, TB 3 nền (Δ theo nền so nền DU):

| lg | chỉ số | nền DU | MULCQG DU | MULCQKE | Δ so nền | Δ theo nền |
|---|---|---|---|---|---|---|
| vi | 7a | 0.8238 | 0.8228 | 0.8238 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 7b | 0.4739 | 0.5340 | 0.4739 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 10g | 0.7311 | 0.7292 | 0.7322 | +0.0011 | +0.000 / +0.003 / +0.000 |
| vi | 10x | 0.3453 | 0.4542 | 0.3453 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | 11g | 0.8255 | 0.8258 | 0.8253 | -0.0003 | +0.000 / -0.001 / +0.000 |
| vi | 4 | 0.0242 | 0.0248 | 0.0242 | +0.0000 | +0.000 / +0.000 / +0.000 |
| vi | vg (tổng 3 nền) | 12 | 12 | 12 | | 9 / 8 / 14 |
| vi | v03 (tổng 3 nền) | 19 | 20 | 19 | | 9 / 8 / 14 |
| en | 7a | 0.8714 | 0.8715 | 0.8699 | -0.0014 | +0.001 / -0.003 / -0.002 |
| en | 7b | 0.6773 | 0.6773 | 0.6389 | -0.0384 | -0.030 / -0.039 / -0.046 |
| en | 10g | 0.8332 | 0.8352 | 0.8328 | -0.0003 | +0.001 / -0.001 / -0.001 |
| en | 10x | 0.6124 | 0.6124 | 0.5551 | -0.0573 | -0.037 / -0.072 / -0.063 |
| en | 11g | 0.8683 | 0.8698 | 0.8690 | +0.0007 | +0.001 / -0.000 / +0.001 |
| en | 4 | 0.0251 | 0.0251 | 0.0246 | -0.0005 | -0.002 / +0.000 / +0.000 |
| en | vg (tổng 3 nền) | 15 | 15 | 15 | | 15 / 12 / 14 |
| en | v03 (tổng 3 nền) | 27 | 27 | 26 | | 15 / 12 / 14 |

**Cổng nhận en (đặt trước, BAO_A3K.md; A2X + A1R, TB 3 nền):**

- G1 tệp thật en bị báo (vg + v03, tổng 3 nền) 41 ≤ nền 42 + 1: ĐẠT
- G2 10x en 0.5551 ≥ nền 0.6124 + 0,02 VÀ 7b en 0.6389 ≥ nền 0.6773 − 0,005: TRƯỢT
- G3 7a en 0.8699 / 10g en 0.8328 ≥ nền 0.8714 / 0.8332 − 0,005: ĐẠT

⇒ **MULCQKE en: TRƯỢT**


| chỉ tiêu | bản | TB 3 nền | theo nền |
|---|---|---|---|
| Req 10 phần P4 en | nền DU | 0.7559 | 0.7568 / 0.7620 / 0.7490 |
| Req 10 phần P4 en | MULCQKE | 0.7357 | 0.7445 / 0.7361 / 0.7264 |

# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | W6B2M3_DU | 0.8224 | 0.4742 | 0.7299 | 0.3453 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.820 / 0.822 | 3/3 |
| cuoi | MULCQG_DU | 0.8212 | 0.5342 | 0.7281 | 0.4542 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.818 / 0.821 | 3/3 |
| cuoi | MULCQKE_DU | 0.8224 | 0.4742 | 0.7299 | 0.3453 | 12 | 0.8693 | 0.6389 | 0.8299 | 0.5551 | 0.825 / 0.820 / 0.822 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

```
Z0 theo fold: {0: 53.21875, 1: 53.21875, 2: 3.0, 3: 53.21875, 4: 53.21875}
h6w6b2m3mulcqg_vft4v: {'ung': 2342, 'bo_ghep': 690, 'cong': 239} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqke_vft4v.pkl
h6w6b2m3mulcqg_vft4vs1: {'ung': 2342, 'bo_ghep': 724, 'cong': 240} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqke_vft4vs1.pkl
h6w6b2m3mulcqg_vft4vs2: {'ung': 2342, 'bo_ghep': 736, 'cong': 233} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqke_vft4vs2.pkl
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqke_vft4v_ns005.pkl
GOC vft4v 10g vi 0.7401 7a vi 0.8249
A1R vft4v 10g vi 0.7424 7a vi 0.8256
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqke_vft4vs1_ns005.pkl
GOC vft4vs1 10g vi 0.7243 7a vi 0.8199
A1R vft4vs1 10g vi 0.7186 7a vi 0.8211
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqke_vft4vs2_ns005.pkl
GOC vft4vs2 10g vi 0.7254 7a vi 0.8223
A1R vft4vs2 10g vi 0.7356 7a vi 0.8246
```
