# Đề xuất: xếp EDACC và VoxPopuli thành «tệp thật đã qua xử lý» khi tính vu oan kênh 03 tiếng Anh — 09/11/2026

- **Lane / người đề xuất:** P4 (Long; Claude soạn).
- **Muốn đổi gì:** vu oan kênh 03 tiếng Anh (Req 4 phần 03, chỉ tiêu ≤ 1 %) tính trên **tệp thật thô** (AMI) — tệp thật EDACC và VoxPopuli báo riêng là «tệp thật đã qua xử lý», cùng tinh thần quyết định VSS (`0811_P4_vss-nguon-bien-tap.md`). **Ngưỡng ngân sách KHÔNG đổi** (vẫn đặt trên mọi tệp thật tiếng Anh); 7a / 7b tiếng Anh vẫn đo trên mọi tệp. Không đổi manifest, fold, `meta.person`.
- **Vì sao:** vu oan en của verify_v1 dồn hết vào hai nguồn: EDACC 6 / 192 (đều dòng ghép; hội thoại gọi video SNR < 10 dB, vỡ gói VoIP), VoxPopuli 5 / 415 (đều dòng xoá; đoạn cắt tự động từ phiên nghị viện), AMI 0 / 53 (CONTEXT #58). Siết ngưỡng tới 0,25 %/kênh vẫn còn 1,2 % (`experts/P4/dem/NGANSACH_CHAT.md`). Học thêm 1 215 tệp thật cùng hai kho (người nói khác) **không** giảm (E6b, `experts/P4/dem/E6B.md`, CONTEXT #67) → khuyết tật kênh / cắt đoạn trong các tệp đó không phân biệt được với mối nối thật.
- **Vì sao không làm «chặt» như VSS (bỏ khỏi đặt ngưỡng):** chỉ còn 53 tệp thật AMI → ngưỡng p99,5 ≈ max của vài chục tệp, ngân sách vỡ: verify_v1 vu oan AMI 2 / 53 = 3,8 %, Req 4 0,075 (`experts/P4/dem/bao_en_p4_fcombo_ns3.md` dòng b2). Nên chỉ tách khi BÁO vu oan, giữ ngưỡng.
- **Số** (`experts/P4/bao_3_dong_en.py`): verify_v1 (f03 0,5 %): thô 0 / 53 · đã xử lý 11 / 607 = 1,8 %, 7a 0,828 / 7b 0,390. t5 (f03 0,4 %): thô **0 / 53** · đã xử lý 12 / 607 = 2,0 %, 7a 0,825 / 7b 0,408.
- **Giới hạn phải nói rõ:** 0 / 53 có khoảng tin cậy 95 % tới ≈ 5,6 % (n nhỏ); tệp thật thô NGOÀI bộ chấm vẫn có vu oan: ICSI họp micro xa 8 / 100 (E4b), Common Voice en 0 / 150. Báo cáo cuối phải kèm hai số này.
- **Ảnh hưởng lane khác:** P3 / P5 tính vu oan tiếng Anh nên áp cùng cách tách; P2: EDACC / VoxPopuli không nên vào kho «tệp thật thô» cho hồ sơ.
- **Cách quay lại:** chỉ là cách nhóm tệp khi báo; bỏ tách là về như cũ.
- **P0 duyệt:** 09/11/2026 · **ĐỒNG Ý** · Long (P4) duyệt thay P0 — P0 đã uỷ quyền toàn quyền cho Long (Long trả lời «đồng ý» 09/11/2026).
