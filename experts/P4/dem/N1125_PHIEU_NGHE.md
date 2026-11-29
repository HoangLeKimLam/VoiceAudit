# N1125 — phiếu nghe cho Long: nghe gì, chấm theo tiêu chí gì, ghi gì cho từng tệp

Tổng hợp mọi việc nghe đã giao (`N1124_TONG_HOP_NGHE.md`). Ba việc, theo thứ tự nên làm.

## Việc 1 — 24 tệp thật đang đặt ngưỡng (bắt buộc, ≈ 20 phút)

Danh sách + giây cần nghe: `N1124_DANH_SACH_NGHE.md`.
Câu hỏi: tệp được gán nhãn THẬT (không ai sửa); hệ thống nghi có chỗ bị xoá / ghép ở các giây ghi sẵn. **Tại giây đó có dấu vết biên tập thật không?**

Cách nghe: tai nghe; nghe ±2 s quanh mỗi giây, tối đa 3 lần; chấm TRƯỚC khi xem ảnh phổ.

Mỗi giây ghi đúng một mã:
| mã | nghĩa | hệ quả |
|---|---|---|
| CAT | nghe rõ chỗ cắt / nối: lời bị cụt giữa âm tiết, tiếng «tách», tắt tiếng đột ngột, nền / nhạc / không khí phòng đổi tức thì | tệp có vết biên tập trước khi vào bộ ⇒ đề nghị P0 loại khỏi tập đặt ngưỡng (như VSS) |
| LA | có âm lạ nhưng là sự kiện tự nhiên: ho, hắt hơi, chạm micro, tiếng động, nhạc nền vốn có, cười | giữ làm tệp thật khó; P4 dùng làm mẫu âm khó |
| KHONG | không nghe thấy gì bất thường | giữ; lỗi là của mô hình |
| ? | không chắc | tính như KHONG trong số chính, báo riêng |

Ghi thêm 1 dòng mô tả (vd «chữ "được" bị cụt mất nửa sau», «nền nhạc tắt ngang»). Bảng: id · giây · mã · mô tả · số lần nghe.

Kết luận P4 sẽ rút: tệp CAT ⇒ đề xuất P0 loại (kèm mô tả của Long); nếu ≥ 1/2 nhóm ưu tiên 1 là CAT ⇒ đề nghị P0 soát thêm một mẫu NGẪU NHIÊN tệp thật cùng nguồn (vox / celeb / vsasv / voxp / edacc) cho công bằng, không chỉ danh sách mô hình chọn ra.

## Việc 2 — bộ nghe mù VSS (P0 yêu cầu từ 24/10; Long + Nhật, ≈ 30–60 phút mỗi người)

84 đoạn trong `VoiceAudit_dl/gui_nghe_vss/` (kèm phiếu trống; Claude không được mở thư mục này). Đoạn đã xáo, người nghe không biết đoạn nào bị báo.
Cách nghe (P0 mục 6.1): tai nghe, ≤ 3 lần / đoạn, KHÔNG xem ảnh phổ, hai người nghe ĐỘC LẬP, nộp phiếu thẳng cho P0, ghi rõ đã từng thấy danh sách tệp bị báo hay chưa.
Mỗi đoạn ghi: **có / không / không chắc** «có vết cắt nghe được»; nếu «có» thì ghi loại tiếng lạ: nhạc hiệu · cười / vỗ tay · đổi micro hoặc nền · khác.
P0 chấm (từng người): «có vết cắt» khi đoạn bị báo ≥ 40 % «có», hơn đối chứng âm ≥ 25 điểm, và < 1/2 số «có» là nhạc hiệu / cười / đổi micro ⇒ P0 coi VSS là tệp đã biên tập (phương án C). «Không nghe ra» khi chênh ≤ 5 điểm VÀ bắt ≥ 60 % đối chứng dương ⇒ giữ VSS là tệp thật khó. Khác ⇒ P0 quyết. Hai người phải cùng kết luận; báo kappa.

## Việc 3 — nghe tay bộ dữ liệu (chỉ khi P0 KHÔNG nhận «nghe máy»; ≈ 70 phút)

P0 §2.5 mục 6: ≥ 20 tệp ngẫu nhiên mỗi bộ, rải đều các ô; ghi tỉ lệ sai vào thẻ bộ. Claude đã làm thay bằng máy 15/11 (0 cờ), nhưng máy không trả lời được câu chỗ sửa. Thư hỏi P0: `lanes/P4/thay_nguoi_1115/THU_P0_NGHE_MAY.md` (chưa gửi) — gửi thư trước, P0 nhận thì bỏ việc này.
7 bộ (danh sách sẵn, lấy 20 tệp đầu sau khi xáo): cào vi dài, cào en dài, hội thoại vi, 5 bộ mô phỏng, sửa tay mô phỏng, Luận Sách (2 nguồn), app_zoom (45 nguồn). Đường dẫn: `N1124_TONG_HOP_NGHE.md`.
Mỗi tệp chấm **nhãn đúng / sai**. Sai khi có một trong:
| mã | nghĩa |
|---|---|
| MOC | tại mốc ghi trong nhãn không có thao tác, hoặc thao tác lệch > 0,5 s |
| LOAI | thao tác khác loại ghi (ghi «xoá» mà thực ra là ghép lời người khác, v.v.) |
| BAN | tệp «thật» / phần ngoài mốc đã có dấu biên tập sẵn (như việc 1) |
| MAY | có giọng máy (TTS) mà nhãn không ghi |
| NGUOI | nhiều người nói trong khi ô yêu cầu một người |
| NHAC | có nhạc nền trong khi ô yêu cầu không nhạc |
| NGOAI | ngoài phạm vi: phát lại qua loa, tiếng không phải vi / en |
Ghi: bộ · id · đúng / sai · mã · mô tả. «Chỗ sửa nghe ra hay không» KHÔNG phải tiêu chí sai nhãn (sửa kỹ thì không nghe ra là bình thường) — ghi riêng cột «nghe ra: có / không» để báo độ kín của bộ sinh.
Riêng Luận Sách: chỉ một câu «giọng người thật hay giọng máy». Riêng app_zoom: «tiếng có bị cổng ồn cắt cụt đầu / cuối từ không».
