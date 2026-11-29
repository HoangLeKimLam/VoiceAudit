# N1113 — các bản theo thước ghép cuối của P0 (giải mã A2X, @ 0,5 %/kênh, vi = (b) không VSS, en = naten)

Thước: **hiện hành** = phân vị linear, gộp dòng xoá / ghép; **tách** = linear + tách dòng xoá (P0 bật lúc ghép cuối); **cuối** = phân vị higher + tách (đúng thước P0 dùng lúc ghép cuối).

| thước | bản | 7a vi | 7b vi | 10g vi | 10x vi | vg vi | 7a en | 7b en | 10g en | 10x en | 7a vi (b) theo seed | seed ≥ 0,80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cuoi | FBGME3_FTBE3 | 0.8168 | 0.4614 | 0.7126 | 0.3353 | 9 | 0.8598 | 0.6168 | 0.8318 | 0.5299 | 0.817 / 0.808 / 0.825 | 3/3 |
| cuoi | H1BE | 0.8168 | 0.4460 | 0.7126 | 0.3181 | 9 | 0.8595 | 0.6251 | 0.8315 | 0.5465 | 0.817 / 0.808 / 0.825 | 3/3 |

Cột «vg vi» = tổng 3 seed số tệp thật (b) có dòng ghép (vu oan kênh ghép).

**Cổng sàng lọc H1 (đặt trước; LoRA seed 0 trên 3 nền, thước cuối, so FBGME3_FTBE3)**

- 7b vi HOẶC 7b en (TB 3 nền) ≥ +0,02: 7b vi -0.0154 · 7b en +0.0083 ❌
- 7a vi ≥ −0,005: +0.0000 ✅
- vu oan natvi vi (vg + v03, tổng 3 nền) ≤ +1: 28 → 28 (+0) ✅
- Δ theo nền (vft4v): 7a vi +0.0000, 7a en -0.0013, 7b vi -0.0123, 7b en +0.0114, 10g vi +0.0000, 10g en +0.0000, 10x vi -0.0139, 10x en +0.0259
- Δ theo nền (vft4vs1): 7a vi +0.0000, 7a en +0.0005, 7b vi -0.0206, 7b en -0.0179, 10g vi +0.0000, 10g en +0.0000, 10x vi -0.0219, 10x en -0.0296
- Δ theo nền (vft4vs2): 7a vi +0.0000, 7a en -0.0001, 7b vi -0.0134, 7b en +0.0313, 10g vi +0.0000, 10g en -0.0010, 10x vi -0.0159, 10x en +0.0536

⇒ **TRƯỢT**

