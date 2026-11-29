# C2 — LoRA đoạn 6 s cột xoá học có TĂNG CƯỜNG KÊNH (W6B2K)

Viết 22/11 ~21:40, **TRƯỚC khi có bất kỳ số nào** của W6B2K. Việc #3 trong phân việc Long chốt 22/11 (`TRANG_THAI_2211.md` §6).

## Vì sao

- Chỉ tiêu P0 «nhóm điều kiện ≥ 0,6 × gốc» chưa đạt ở cột xoá: vi qua app gọi / VoLTE / Zalo ×0,42–0,50, en ×0,60–0,64, vang en ×0,46. Long hỏi 22/11: «đem ra ngoài thực tế có thất thường không» — đây đúng là chỗ tụt.
- Ba LoRA 6 s của ứng viên (`_w6b2`, `_s1`, `_s2`) học trên đoạn SẠCH. LoRA 3 s cũ có tăng cường («ba», `ft_ben`) khi thêm vào TB điểm dày đưa xoá en qua kênh gọi ×0,51 → ×0,64 (proxy 22/11, tập chỉ chấm ⇒ chỉ là gợi ý).
- Lưu ý trung thực 1: ô `p4_dieukien_kenh` vi xoá chỉ có 40 mối, gốc bắt 12 ⇒ ×0,42 và ×0,60 cách nhau 2–3 mối. Ô đơn lẻ là nhiễu; cổng dùng số GỘP.
- Lưu ý trung thực 2 (như `BAO_ft_ben.md`): `p4_dieukien_kenh` sinh bằng cùng `v6/phone/channels` với phần tăng cường ⇒ lát kênh có thể lạc quan; kiểm độc lập là `p4_tachkenh`, `p4_vangtruoc`, `p4_suatay_*`, `p4_catlang_B`, tệp thật ngoài.

## Bản (một bản, không quét)

- Học `_w6b2k`: y nguyên `_w6b2` (bảng `cache/n1120_b2/tam_b2.pkl`, cấu hình W6: `FT8_K=6 FT8_DOAN=6 FT8_TAM=0.75 FT8_ONLINE=1`, 2 epoch, seed 0, 5 fold theo người), chỉ khác: mỗi hàng HỌC, xác suất 0,5 dùng bản tăng cường cố định của hàng đó thay bản sạch. Hàng chấm OOF luôn sạch.
- Tăng cường = đúng `ft_ben.tang1` (vang RIR p 0,5 · ồn MUSAN 5–25 dB p 0,4 · kênh p 0,6: WebRTC NS, HPF, 1–3 chặng codec Opus / AMR-WB / AAC / MP3, mất gói), áp sau khi sửa trên cửa sổ rộng [s0 − 1 s, s0 + 6 s + 0,25 s] rồi cắt lại đúng đoạn; 1 biến thể / hàng (seed = chỉ số hàng). Không dùng tệp nào của tập chỉ chấm.
- **W6B2M3K:** cột ft = TB logit 4 LoRA (`_w6b2`, `_w6b2_s1`, `_w6b2_s2`, `_w6b2k`), dựng cột như ứng viên (`h6ft8.py --vi a2z,x1x,x1g,ft --en --enm ft`). Cột 0 giữ `fbgme3_<s>`.
- Mã: `experts/P4/n1122/c2/c2.py` (`tang` → `cache/n1122_c2/aug_b2.npy`; `hoc` = bọc `ssl_ft8.hoc`, chỉ thay hàm nạp đoạn).

## Cổng (so ứng viên)

Natvi (thước cuối, TB 3 nền, so `gt_p4_w6b2m3_{s}_ns005`) — KHÔNG HẠI:
1. 7b vi và 7b en ≥ −0,01; 10x ≥ −0,02.
2. 7a / 10g / 11g vi, en ≥ −0,005 (cột 0 không đổi nên chỉ là kiểm).
3. Vu oan (vg + v03, tổng 3 nền) ≤ +1 mỗi ngôn ngữ; Req 4 en không tăng.

Bộ thực tế (nền vft4v, so `tt_rows_w6b2m3`) — PHẢI LÃI:
4. Bắt xoá GỘP qua điều kiện kênh / phòng (5 kênh không-gốc của `p4_dieukien_kenh` + `p4_vangtruoc` + `p4_tachkenh`), vi + en: tăng ≥ 10 % tương đối, và không ngôn ngữ nào giảm.
5. Riêng phần độc lập với bộ mã tăng cường (`p4_tachkenh` + `p4_vangtruoc`), vi + en: không giảm.
6. Không ô bắt nào tụt > 2 điểm % và > 1 tệp.
7. Vu oan gộp mỗi ngôn ngữ tăng ≤ 1 điểm % và ≤ 3 %; catlang_B en ≤ 3 / 23; ICSI en ≤ 5 / 100.

Qua cả 7 ⇒ đề nghị Long nhận (RTF cột ft ×4/3). Trượt ⇒ ghi lại, không chỉnh cổng. 1 seed × 5 fold theo luật; nếu qua sát nút sẽ xin Long 2 seed nữa.
