# 3011 · P2 · Hai đầu cả tệp: học cặp đối chứng ngoài đời + vector ba tầng — báo kết quả và hai câu hỏi

Không đề nghị đổi ngay thứ gì. Đây là kết quả thăm dò để P0 / P3 cân nhắc khi học lại hai đầu cả tệp, và thay cho việc 1 của `2711_P2_mau-am-that-va-kho-phan-vi.md`: phép đo 29–30/11 trên nhóm kênh chưa thấy cho thấy «chỉ thêm tệp thật» chỉ hạ mức điểm, không tách tốt hơn. Số liệu đầy đủ: `lanes/P2/BAO_CAO_3011.md` mục 5 và 7, `lanes/P2/dau_ca_tep/KET_QUA_CAP.md`.

- **Lane / người báo:** P2 / Nhật
- **Đã thử gì:** học lại bản sao đầu «đổi giọng cả tệp» và «khử ồn cả tệp» bằng đúng `heads2.fit_final` (không sửa gì của P3), thêm **cặp đối chứng ngoài đời** (bản gốc = âm, bản sửa đúng loại = dương, bản sửa loại kia = âm; 3 460 đoạn / 81 nhóm kênh, fold theo nhóm kênh) và dùng vector gộp **cả ba tầng 8 / 12 / 16**. Có biến thể đối chứng cho từng yếu tố. Giữ riêng 10 nhóm kênh mới không vào tập học nào.
- **Thấy gì — khả năng tách** (hiệu mức bắt ở cùng vu oan 3 %, điểm phần trăm; khoảng 95 % theo nhóm kênh):

| Quần thể (nhóm kênh mô hình chưa thấy) | Đổi giọng: riêng cặp | Đổi giọng: riêng ba tầng | Khử ồn: riêng cặp | Khử ồn: riêng ba tầng |
|---|---|---|---|---|
| vi mới, 10 nhóm giữ riêng | +4,7 (−3,9 … +22,8) | +1,2 (−6,8 … +8,2) | +10,3 (+0,9 … +46,8) | +7,5 (−17,4 … +20,7) |
| vi mới, 27 nhóm còn lại | +13,2 (+3,1 … +16,5) | +2,3 (−15,7 … +19,9) | +10,6 (+4,4 … +21,9) | +9,1 (−5,3 … +19,2) |
| en cũ, bản sửa bằng công cụ của nhóm | +6,1 (+0,0 … +10,2) | +6,1 (+0,8 … +13,0) | +21,1 (+12,7 … +32,7) | +8,3 (−2,6 … +15,4) |
| vi cũ, bản sửa bằng công cụ của nhóm (8 nhóm) | +4,4 (−20,1 … +20,5) | +4,4 (−9,6 … +27,2) | −0,9 (−7,4 … +15,9) | −1,9 (−9,5 … +15,4) |

  Rõ nhất: dữ liệu cặp giúp đầu khử ồn tiếng Anh (+21 điểm trên bản sửa của nhóm). Ở tiếng Việt chỉ thấy lợi trên bản sửa do P2 sinh; trên bản sửa của nhóm không thấy.
- **Thấy gì — ở mức hệ thống** (mô phỏng trên 37 nhóm kênh mới: thay quyết định hai đầu, kênh đoạn giữ nguyên, luật điểm, không vùng xám; ngưỡng đặt trên tệp thật tự nhiên + tệp thật ngoài đời của fold khác):

| Hai đầu cả tệp | fh 0,005: Req 2 / Req 4 | fh 0,01 | fh 0,03 |
|---|---|---|---|
| Bản sao không thêm gì | 48,7 % / 1,1 % | 50,5 % / 2,2 % | 54,2 % / 7,0 % |
| Học cặp + ba tầng | 49,5 % / 1,1 % | 52,6 % / 1,8 % | 58,8 % / 6,6 % |
| Hiệu Req 2 | +0,8 (−0,9 … +2,8) | +2,1 (−0,1 … +4,5) | +4,6 (+0,9 … +8,4) |

  Mốc: đầu sản phẩm theo luật điểm 58,4 % / 12,8 %. Cách học mới chỉ thêm **1–5 điểm Req 2 ở cùng mức vu oan**; vu oan không khác. Phần lớn chênh lệch vu oan so với sản phẩm đến từ cách đặt ngưỡng có tính tệp thật ngoài đời (việc 3 của đề xuất 27/11), không phải từ cách học.
- **Phải biết trước nếu dùng:**
  - Đầu khử ồn học cặp bắt buộc đi kèm ngưỡng có tính tệp thật ngoài đời: ở ngưỡng tự nhiên nó vu oan gấp đôi trên ghi âm ngoài đời (vi mới 25,5 % so với 13,7 %).
  - Ngưỡng đó làm mức bắt trên natvi / naten giảm với mọi biến thể (fh 0,005: đổi giọng vi 69 → 43–48 %, khử ồn vi 22 → 9–11 %): `ghep_thu` sẽ thấy Req 2 tụt ở hai loại này.
  - Vẫn gần như mù với họ V4 (PSOLA), V6 và N5: muốn hơn phải đổi đặc trưng.
- **Giới hạn:** bộ cào là tập kiểm thử (đã giữ fold theo nhóm kênh và giữ riêng 10 nhóm); mẫu dương của tập học và bản sửa của bộ đo mới do cùng bộ công cụ P2 sinh (dựng lại vì gói P2 không có `v6/tools/backends.py`; đối chứng 227 cặp cho điểm trùng bản của nhóm; thiếu họ N4, N7); mỗi biến thể chạy một lần; vector GPU fp32; bản sao học trên gói P2 (thiếu cover / tts / aug). Rà soát mã độc lập không tìm thấy rò rỉ dữ liệu.
- **P2 cấp được ngay nếu P3 muốn thử trên tập đầy đủ:** bộ sinh cặp (`lanes/P2/dau_ca_tep/sinh_cap.py`, `lanes/P2/cao/cong_cu_02.py`), vector 10 161 bản kèm nhóm kênh và fold (`.tmp_v6/cache/p2_cap_ca_tep.npz`), danh sách 10 nhóm giữ riêng.
- **Câu hỏi cho P0:**
  1. Có cho P2 nhận `v6/tools/backends.py` để sinh cặp bằng đúng công cụ của nhóm (đủ họ N4, N7) không?
  2. Tập khoá: `python -m v6.data.lockbox check` trả ok cho `scrapeen`, nhưng luật bản 1 trong `v6.common.lockbox_reason` (người nói tiếng Anh có `crc32 % 2 == 1`) gắn cờ 16 / 36 nhóm kênh cào tiếng Anh. P2 đang hiểu luật bản 1 không áp cho dữ liệu cào và đã dùng các nhóm này (đúng fold) trong các phép thử 27/11 và 30/11. Nếu hiểu sai, P2 sẽ bỏ các nhóm đó và chạy lại.
  3. 10 nhóm kênh giữ riêng có nên thành tập đo chung của cả nhóm cho «ghi âm ngoài đời chưa thấy» không?
- **Tái tạo:** `sinh_cap.py` (GPU, khoảng 70 phút) rồi `hoc_cap.py` (CPU 4 luồng, khoảng 10 phút).
- **P0 trả lời:**
