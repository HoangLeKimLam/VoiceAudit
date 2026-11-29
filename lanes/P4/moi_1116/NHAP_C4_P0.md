# NHÁP — CHƯA GỬI. P4 báo P0: Req 7b vi (và mốc xoá) không đạt ở ngân sách 0,5 %/kênh

Soạn 22/11 (Claude, lane P4). Long duyệt và quyết có gửi hay không.

## Đề nghị P0 quyết

1. Ghi nhận **7b vi không đạt 0,65** ở 0,5 %/kênh với ứng viên hiện tại và mọi hướng đã thử; cho biết P0 muốn (a) giữ chỉ tiêu và ghi «không đạt», hay (b) báo thêm 7b ở ngân sách khác.
2. Soát nhãn THẬT của một số tệp natvi đang quyết định ngưỡng (danh sách và ảnh phổ: `experts/P4/dem/N1122_A1_PHO.md`), cùng một mẫu ngẫu nhiên tệp thật nguồn vox / celeb / vsasv để tránh thiên lệch chọn.
3. Xác nhận nhãn của 140 tệp `nen_cuc_bo_ky` (100 vi + 40 en; nhãn thật, `edits` rỗng): kênh `02_nen_cuc_bo` báo 16 / 100 tệp vi loại này, bằng một nửa Req 4 vi.

## Số hiện tại (thước cuối P0, TB 3 nền, ứng viên FBGME3_W6B2M3)

| | chỉ tiêu | vi | en |
|---|---|---|---|
| 7b F1 xoá | ≥ 0,65 | **0,469** | 0,678 (P giữ ngưỡng 0,95; ngưỡng dời 1 hạng tệp thật → 0,649) |
| 10 mốc xoá | ≥ 0,78 | **0,342** | **0,618** |
| 10 mốc ghép | ≥ 0,78 | **0,713** | 0,831 |
| Req 4 | ≤ 3 % | **5,56 %** (P4 góp 1,1–1,2 %) | 3,03 % (20 / 660) |

## Vì sao tin là không đạt được bằng mô hình

- F1 xoá vi: 502 mối, bắt 172, dòng sai 58. Muốn 0,65 phải bắt ≈ 270 mối (+100) mà không thêm dòng sai. Phân rã phần hụt: 160 mối có ứng viên nhưng dưới ngưỡng, 140 mối không thành viên nào chạm tới, 30 mối bị gán thành dòng ghép.
- Ngưỡng 0,5 % = tệp thật hạng 3 trong ~456 tệp. 6 / 13 tệp đứng đầu có vết gián đoạn thấy rõ trên phổ (cắt cứng, lặng số, đổi nền). Giả định loại top-5 mỗi cột (trần): 7b vi 0,519, 10g vi 0,763, vẫn dưới chỉ tiêu.
- Hướng mô hình đã thử 20–22/11, đều đặt cổng trước: LoRA đoạn 6 / 8 / 12 s, âm khó B2, gộp 3 seed (đang dùng); TB điểm dày 3 và 6 mô hình (7b vi +0,055..+0,062 nhưng 7b en −0,017..−0,022; bản chỉ-vi trượt bộ thực tế vì vu oan tệp thật ngoài miền 2,7 → 3,1 %); bộ lọc loại mối (AUC 0,935 mà 7b vi −0,040); đổi loại dòng (chết khi định giá); LoRA 6 s cho cột ghép (10g vi +0,025 nhưng vu oan +10 tệp / 3 nền).
- Cộng lạc quan mọi thứ có lãi: 0,469 + 0,05 (soát tệp ngưỡng) + 0,055 (điểm dày chỉ-vi) ≈ 0,57 < 0,65.

## Không đề nghị

Không xin đổi thước, không xin loại tệp chỉ vì bộ dò chấm cao.
