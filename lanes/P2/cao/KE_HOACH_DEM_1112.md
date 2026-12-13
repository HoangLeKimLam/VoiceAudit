# P2 — kế hoạch chạy qua đêm 11–12/12: thêm nhóm kênh tiếng Anh

Mục tiêu: giảm vu oan trên ghi âm thật tiếng Anh ở ngân sách F (10,2 %, đích ≤ 8 %). Nguyên nhân là fold 3 phải đặt ngưỡng từ quá ít nhóm kênh. Cách làm: cào thêm kênh tiếng Anh không chuyên (`kenh_en_1112.tsv`, 68 kênh, 64 có video CC), dựng bộ `p2x_caoen`, chạy e2e và đo lại.

Mọi lệnh đều chạy với `P2_LANG=en` và từ `D:/AI002/VoiceAudit`.

## Ranh giới (không vượt khi chạy tự động)
- **Không commit, không push.**
- Không đụng tập khoá hay bộ kiểm thử chung (`scrapevi`, `scrapeen`, `natvi`, `naten`). Không chạy `v6.scrape.hosts`, `build_sets`, `gate`.
- Không xoá dữ liệu. Muốn gỡ thì chuyển vào `_quarantine` và ghi nhật ký.
- Việc nào ước tính trên 6 giờ thì dừng và hỏi Nhật.
- Chỉ dùng GPU, không chạy int8 trên CPU.
- YouTube đòi xác minh (tai.sh thoát mã 3) thì **ngừng tải cả đêm**: không thử lại, không đổi cách.
- Mỗi lô tải chỉ `VONG=3 RATE=1M`. Hai lô cách nhau **≥ 3,5 giờ**.
- Không gọi `python -` hay heredoc vào python. Script nháp đặt trong scratchpad.
- Sửa mã xong phải chạy selftest. Sửa lớn thì gọi agent code-reviewer.

## Các bước (đánh dấu khi xong; ghi giờ và kết quả vào Nhật ký)
1. [x] Lô tải 1 (23:00 11/12): 30 tệp / 15 kênh; kiểm định dạng 30/30; lọc nội dung 13/30, 11 kênh có tệp qua.
2. [x] Lô tải 2 (sớm nhất 02:45 12/12): `P2_LANG=en VONG=3 RATE=1M TAG=en2_ bash lanes/P2/cao/tai.sh 2 3 10800`, sau đó `P2_LANG=en bash lanes/P2/cao/sau_tai.sh probe filter`.
3. [x] Lô tải 3 (sớm nhất 3,5 giờ sau lô 2): như lô 2, `TAG=en3_`.
4. [ ] Lô 4, và tải bù cho kênh chưa có tệp qua (`tinh_trang.py --thieu`, rồi `P2_CHI_KENH`): chỉ làm khi còn thời gian trong đêm.
5. [x] Các bước GPU cho phần đã tải: `P2_LANG=en bash lanes/P2/cao/sau_tai.sh segment align lid spk`. Chạy được ngay trong lúc chờ giữa hai lô tải.
6. [x] Mở rộng `dung_bo.py` / `the_bo.py` cho en, ra bộ `p2x_caoen`:
   - đường dẫn và tên tệp trạng thái có đuôi `_en`;
   - **kiểm tên nhóm sau khi gộp giọng**: fold ≠ 0 và crc32 chẵn (luật khoá tiếng Anh). Không đạt thì đổi tên nhóm hoặc không gộp;
   - selftest, rồi gọi agent code-reviewer.
7. [x] Dựng bộ: `kiem_bo --moi` phải ĐẠT, `lockbox check` phải đạt.
8. [x] Chạy e2e GPU fp32 trên `p2x_caoen` (ước tính thời gian trước; trên 6 giờ thì dừng hỏi).
9. [x] Đo lại (thăm dò): thêm `p2x_caoen` vào quần thể đặt ngưỡng «max» (bản sao riêng của `mo_phong.py`, không sửa tệp đang dùng cho báo cáo cũ). Báo vu oan tiếng Anh F / ns3 theo fold, và Req 4 naten.
10. [x] Viết `lanes/P2/BAO_CAO_1212.md` và cập nhật `TIEN_DO.md`. Dừng để Nhật xem.

## Nhật ký
- 23:12 11/12: dựng kế hoạch; lô 1 xong (xem bước 1).
- 23:25 11/12: bước 5 (segment, align, lid) cho 13 tệp đã qua lọc đang chạy nền (GPU).
- 23:30 11/12: bước 6, phần mã:
  - `dung_bo.py` lấy ngôn ngữ từ `P2_LANG`: tên bộ `p2x_cao{vi|en}`, đường dẫn `p2x_hosts_{lang}`, tệp trạng thái có đuôi `_en`;
  - `_crc_khoa` thêm luật khoá tiếng Anh; `ban_do_nhom` kiểm cả tên nhóm sau gộp (tên rơi vào khoá thì dùng khoá kênh thành viên ngoài khoá; nhóm cũ thuộc khoá thì báo lỗi);
  - selftest đạt cả vi lẫn en; `p2x_caovi` cũ không nhóm nào ở fold 0, nên thay đổi không ảnh hưởng bộ cũ.
  - Còn lại: `the_bo.py` (thẻ bộ en) và gọi agent code-reviewer.
- 23:59 11/12: bước 5 cho lô 1 xong.
  - Cắt đoạn: 13 video, ra 390 đoạn chuẩn và 39 đoạn dài, từ 11 kênh.
  - Căn chữ: lần đầu lỗi vì thiếu `facebook/wav2vec2-base-960h`. Đã tải vào `.hf_cache/hub`; lần tải đầu lỡ rơi vào `D:/hf-cache`, bản thừa để nguyên. Chạy lại xong 429 đoạn.
  - Nhận dạng ngôn ngữ: 34/429 đoạn dưới ngưỡng tiếng Anh 0,5.
  - Gom giọng để sau khi tải đủ.
- 00:05 12/12: review `dung_bo.py` duyệt, không có lỗi CRITICAL hay HIGH.
  - Làm theo gợi ý MEDIUM: thêm `kiem_khong_khoa`, chốt cuối trước khi ghi host và manifest. Bản ghi nào bị `lockbox_reason` gắn cờ hoặc ở fold 0 thì dừng.
  - Selftest đạt cả vi lẫn en; chạy thử trên manifest `p2x_caovi` cũ: sạch.
  - Ghi chú LOW: gom giọng bỏ qua kênh tập khoá, nên không bắt được trường hợp một kênh mới trùng giọng với một kênh khoá cũ. Giới hạn này cũng có sẵn ở luồng vi.
  - Chưa làm: thẻ bộ en (`the_bo.py` còn ghi cứng vi), làm ở bước 7.
- 01:10 12/12: `the_bo.py` nhận `P2_LANG`. Các đoạn chữ riêng từng ngôn ngữ nằm trong bảng `CHU`; thẻ en có thêm dòng về luật khoá người nói tiếng Anh. Selftest đạt cả vi lẫn en. Không ghi lại thẻ `p2x_caovi`. **Bước 6 xong.**
- 03:18 12/12: lô 2 xong (02:46–03:15), không bị chặn.
  - Tải 29 tệp; kiểm định dạng 29/29.
  - Cộng dồn: 59 tệp / 31 kênh tải về; 28 tệp / 22 kênh qua lọc nội dung, giữ 16,1 h. Lý do loại: chủ yếu `too_many_cuts` (30).
  - Còn 78 tệp trong kế hoạch.
  - Lô 3 sớm nhất 06:45.
  - Đang chạy bước 5 (segment, align, lid) cho phần mới qua lọc.
- 03:20 12/12: bước 5 cho lô 2 xong.
  - Cắt đoạn 15 video; căn chữ 489 đoạn; nhận dạng ngôn ngữ: 2 đoạn dưới ngưỡng.
  - Kiểm tay: 918/918 đoạn của kênh mới có chữ tiếng Anh thật, trung vị 32 từ / đoạn. Căn chữ nhanh vì chạy trên GPU, không phải lỗi.
  - Lệnh dự kiến cho bước 8: `PYTHONPATH=.cache/gpu_lib bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/lanh_tinh/chay_gpu.py chay --tag _p2_caoen_gpu -- --sets p2x_caoen --n-real 5000 --n-app 0 --no-pdf --threads 2`. Lượt `p2x_caovi` 273 tệp chạy dưới 1 giờ.
- 03:20 12/12: vòng lặp đêm dừng khi phiên kết thúc; lô 3 không chạy lúc 06:45.
- ~16:00–16:28 12/12 (Nhật bảo tiếp tục): lô 3 xong, không bị chặn. Cộng dồn 89 tệp / 46 kênh tải về; 44 tệp / 34 kênh qua lọc nội dung (26,1 h). Còn 46 tệp trong kế hoạch. **Bước 3 xong.** Bước 4 không làm.
- 12/12: bước 5 (segment, align, lid, spk) cho toàn bộ phần đã tải: không kênh mới nào bị gộp giọng. **Bước 5 xong.**
- 12/12: dựng `p2x_caoen` — 251 tệp, 32 nhóm, 0,83 h; `kiem_bo --moi` ĐẠT, `lockbox check` ok; thẻ bộ đã viết. **Bước 7 xong.**
- 12/12: e2e GPU fp32 `_p2_caoen_gpu` 251/251 tệp, không lỗi. **Bước 8 xong.**
- 12/12: đo lại bằng `lanes/P2/tham_do/vu_oan_en_caoen.py` (review: APPROVE có góp ý, đã sửa). ns3: vu oan `scrapeen` 1,9 %, Req 4 naten 1,3 %. F: 8,3 % và Req 4 naten 4,2 %. **Bước 9 xong.**
- 12/12: viết `lanes/P2/BAO_CAO_1212.md`, cập nhật `TIEN_DO.md`. **Bước 10 xong.** Dừng để Nhật xem.
- 22:14–22:44 12/12 (Nhật đồng ý chạy lô 4 và dựng lại bộ): lô 4 tải 29 tệp, không bị chặn. Cộng dồn 118 tệp / 60 kênh, 59 tệp / 45 kênh qua lọc (34,0 h). Bước 5 cho phần mới: 15 video, 479 đoạn, 106 đoạn dưới ngưỡng LID (5 video không phải tiếng Anh), không kênh mới bị hợp giọng.
- 12/12 tối: bộ cũ, host, tệp trùng lặp → `_quarantine/*_1212` (ghi `moved.jsonl`). Dựng lại `p2x_caoen`: 337 tệp, 43 nhóm, 1,15 h; `kiem_bo --moi` ĐẠT, `lockbox check` ok, thẻ bộ viết lại. E2e `_p2_caoen2_gpu` 337/337. Đo lại hai bài thăm dò; ns3 vu oan `scrapeen` 1,3 %, Req 4 naten 1,3 %.
- 18:11–18:20 13/12 (Nhật bảo chạy lô 5 và dựng lại): lô 5 tải 8 tệp, hết kế hoạch, không bị chặn. Cộng dồn 126 tệp / 64 kênh, 66 tệp / 49 kênh qua lọc (37,3 h). Bước 5: 7 video, 231 đoạn, 9 dưới ngưỡng LID, không kênh mới bị hợp giọng.
- 13/12: bộ 337 tệp → `_quarantine/*_1312`. Dựng lại `p2x_caoen`: 379 tệp, 47 nhóm, 1,29 h; ĐẠT, lockbox ok. E2e `_p2_caoen3_gpu` 379/379. ns3 «max» 4 bộ: vu oan `scrapeen` 1,3 %, Req 4 naten 1,1 %, Req 2 naten 47,9 %.
