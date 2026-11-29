# N1112 — nhóm vang theo định nghĩa «vang có sẵn TRƯỚC khi sửa» (p4_vangtruoc), bản nộp REF, gộp 3 seed nền @ 0,5 %/kênh

Mức gốc = % bắt đúng của REF trên tệp sửa natvi / naten gốc (không VSS) cùng ngôn ngữ / thao tác, cùng ngưỡng. So với bảng «vang áp SAU khi sửa» ở N1112_R3_DIEUKIEN.md.

| lang | thao tác | bắt / n (vang trước) | % | mức gốc % | × | ≥ 0,6? |
|---|---|---|---|---|---|---|
| en | chen | 54 / 84 | 64 | 90 | 0.71 | ✅ |
| en | thay | 12 / 27 | 44 | 81 | 0.55 | ❌ |
| en | xoa | 24 / 126 | 19 | 42 | 0.46 | ❌ |
| vi | chen | 19 / 36 | 53 | 62 | 0.84 | ✅ |
| vi | thay | 12 / 39 | 31 | 47 | 0.65 | ✅ |
| vi | xoa | 3 / 36 | 8 | 13 | 0.66 | ✅ |

**Vu oan trên tệp thật đã vang (hợp kênh 03):** en 1 / 210 · vi 0 / 60

Ghi chú: bộ nhỏ (206 tệp, vi 57 / en 149), mỗi ô 9–42 tệp × 3 seed ⇒ KTC rộng; RT60 theo `meta.rt60` của bộ.
