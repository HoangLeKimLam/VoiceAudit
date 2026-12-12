## 2b. Kết quả natvi (tự sinh, `luoi_du.py bao`)

Đếm trên đúng tập định giá lưới (natvi gốc không VSS; `cuc_bo.dem`):

| seed | mối xoá vi bắt: nền DU → MULCQG DU (thêm) | tệp thật bị báo: nền → MULCQG | tệp thật có dòng xoá |
|---|---|---|---|
| vft4v | 160 → 214 / 502 (+54) | 14 → 14 | 3 → 3 |
| vft4vs1 | 165 → 223 / 502 (+58) | 14 → 14 | 4 → 4 |
| vft4vs2 | 159 → 222 / 502 (+63) | 17 → 17 | 5 → 5 |

Thước cuối, giải mã A2X (GOC, tc.py), TB 3 seed (Δ theo seed):

| lg | chỉ số | nền DU | MULCQG DU | Δ | Δ theo seed |
|---|---|---|---|---|---|
| vi | 7a | 0.8224 | 0.8212 | -0.0012 | +0.000 / -0.002 / -0.001 |
| vi | 7b | 0.4742 | 0.5342 | +0.0601 | +0.049 / +0.057 / +0.073 |
| vi | 10g | 0.7299 | 0.7281 | -0.0019 | +0.000 / -0.003 / -0.002 |
| vi | 10x | 0.3453 | 0.4542 | +0.1089 | +0.096 / +0.106 / +0.125 |
| vi | 11g | 0.8089 | 0.8088 | -0.0000 | +0.000 / -0.000 / +0.000 |
| vi | 4 | 0.0242 | 0.0248 | +0.0007 | +0.000 / +0.000 / +0.002 |
| vi | vg (tổng 3 seed) | 12 | 12 | +0 | |
| vi | v03 (tổng 3 seed) | 19 | 20 | +1 | |
| en | 7a | 0.8704 | 0.8704 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 7b | 0.6773 | 0.6773 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10g | 0.8302 | 0.8302 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10x | 0.6124 | 0.6124 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 11g | 0.8566 | 0.8566 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 4 | 0.0251 | 0.0251 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | vg (tổng 3 seed) | 15 | 15 | +0 | |
| en | v03 (tổng 3 seed) | 27 | 27 | +0 | |

7a vi theo seed (sàn P0 ≥ 0,80): nền 0.825 / 0.820 / 0.822; MULCQG 0.825 / 0.818 / 0.821

Thước cuối, giải mã A2X + A1R, TB 3 seed (Δ theo seed):

| lg | chỉ số | nền DU | MULCQG DU | Δ | Δ theo seed |
|---|---|---|---|---|---|
| vi | 7a | 0.8238 | 0.8228 | -0.0009 | +0.001 / -0.001 / -0.002 |
| vi | 7b | 0.4739 | 0.5340 | +0.0601 | +0.049 / +0.057 / +0.073 |
| vi | 10g | 0.7311 | 0.7292 | -0.0019 | +0.001 / +0.001 / -0.008 |
| vi | 10x | 0.3453 | 0.4542 | +0.1089 | +0.096 / +0.106 / +0.125 |
| vi | 11g | 0.8255 | 0.8258 | +0.0002 | -0.001 / +0.004 / -0.002 |
| vi | 4 | 0.0242 | 0.0248 | +0.0007 | +0.000 / +0.000 / +0.002 |
| vi | vg (tổng 3 seed) | 12 | 12 | +0 | |
| vi | v03 (tổng 3 seed) | 19 | 20 | +1 | |
| en | 7a | 0.8714 | 0.8715 | +0.0002 | +0.000 / -0.000 / +0.001 |
| en | 7b | 0.6773 | 0.6773 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 10g | 0.8332 | 0.8352 | +0.0020 | +0.002 / +0.000 / +0.004 |
| en | 10x | 0.6124 | 0.6124 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | 11g | 0.8683 | 0.8698 | +0.0014 | +0.002 / -0.001 / +0.003 |
| en | 4 | 0.0251 | 0.0251 | +0.0000 | +0.000 / +0.000 / +0.000 |
| en | vg (tổng 3 seed) | 15 | 15 | +0 | |
| en | v03 (tổng 3 seed) | 27 | 27 | +0 | |

7a vi theo seed (sàn P0 ≥ 0,80): nền 0.826 / 0.821 / 0.825; MULCQG 0.827 / 0.820 / 0.822

**Cổng natvi (đặt trước, mục 2a):**

- C1 Req 4 vi — tệp thật bị báo không tăng ở cả 3 seed: ĐẠT
- C2 bắt thêm ≥ +40 mối xoá vi ở cả 3 seed: ĐẠT
- C3 7a vi / 10g vi (TB 3 seed) không tụt quá −0,005, cả A2X lẫn A2X + A1R: ĐẠT (A2X (GOC, tc.py) 7a -0.0012; A2X (GOC, tc.py) 10g -0.0019; A2X + A1R 7a -0.0009; A2X + A1R 10g -0.0019)

⇒ **MULCQG DU natvi: QUA**


| bound | moi xoa vi bat / tong | tep that bao (moi dong) | tep that bao (dong xoa) |
|---|---|---|---|
| gt_p4_w6b2m3_vft4v_ns005 | 160 / 502 | 14 | 3 |
| gt_p4_w6b2m3mulcqg_vft4v_ns005 | 214 / 502 | 14 | 3 |
| gt_p4_w6b2m3_vft4vs1_ns005 | 165 / 502 | 14 | 4 |
| gt_p4_w6b2m3mulcqg_vft4vs1_ns005 | 223 / 502 | 14 | 4 |
| gt_p4_w6b2m3_vft4vs2_ns005 | 159 / 502 | 17 | 5 |
| gt_p4_w6b2m3mulcqg_vft4vs2_ns005 | 222 / 502 | 17 | 5 |

# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | W6B2M3_DU | 0.8224 | 0.4742 | 0.7299 | 0.3453 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.820 / 0.822 | 3/3 |
| cuoi | MULCQG_DU | 0.8212 | 0.5342 | 0.7281 | 0.4542 | 12 | 0.8704 | 0.6773 | 0.8302 | 0.6124 | 0.825 / 0.818 / 0.821 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

```
Z0 theo fold: {0: 4.25, 1: 4.25, 2: 4.2890625, 3: 4.25, 4: 3.939453125}
h6w6b2m3mulcqg_vft4v: {'ung': 2769, 'cong': 460, 'bo_ghep': 412} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_vft4v.pkl
h6w6b2m3mulcqg_vft4vs1: {'ung': 2769, 'cong': 497, 'bo_ghep': 368} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_vft4vs1.pkl
h6w6b2m3mulcqg_vft4vs2: {'ung': 2769, 'cong': 494, 'bo_ghep': 378} -> /data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_vft4vs2.pkl
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqg_vft4v_ns005.pkl
GOC vft4v 10g vi 0.7401 7a vi 0.8249
A1R vft4v 10g vi 0.7435 7a vi 0.8268
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqg_vft4vs1_ns005.pkl
GOC vft4vs1 10g vi 0.7209 7a vi 0.8179
A1R vft4vs1 10g vi 0.7164 7a vi 0.8196
A1R -> /data/work/longvnm/local/VA_i8du/experts/P4/cache/giai_ma_hoc_w6b2m3mulcqg_vft4vs2_ns005.pkl
GOC vft4vs2 10g vi 0.7232 7a vi 0.8209
A1R vft4vs2 10g vi 0.7277 7a vi 0.8221
```
