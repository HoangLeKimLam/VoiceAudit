# 3011 · P2 → P3 · Hai đầu cả tệp và kênh khử ồn đoạn trên ghi âm thật ngoài đời: P2 đo được gì, cấp được gì

Gửi thẳng P3, kèm bản cho P0 (P0 trả lời câu 21 ngày 01/12). Không đề nghị đổi gì trong mã của P3; đây là số đo và dữ liệu P3 có thể dùng khi học lại.

## 0. Ba điều P0 đã chốt (01/12) liên quan tới P3

- **Tập đo chung (câu 3):** 10 nhóm kênh tiếng Việt và 12 nhóm kênh tiếng Anh giữ riêng là tập đo «ghi âm ngoài đời chưa thấy» của cả nhóm. **P3 không học trên các nhóm này**, không chọn ngưỡng hay mô hình trên đó. Danh sách (tên kênh + `channel_id`): `lanes/P2/nguong_gop/GIU_RIENG.md`; mã kiểm `lanes/P2/nguong_gop/giu_rieng.py`, hàm `giu_rieng_cua(bo, nhom)`.
  - Lưu ý: bộ âm cứng v1 (`experts/P2/am_cung_v1/`) đã gửi có **17 tệp tiếng Anh** thuộc 12 nhóm tiếng Anh vừa giữ riêng (chọn sau khi v1 đã gửi). Nếu P3 học bộ v1, xin bỏ 17 tệp này (lọc bằng `giu_rieng_cua("scrapeen", meta.person)`); bộ v2 sẽ không có chúng.
- **Ngưỡng hai đầu cả tệp (câu 2):** sẽ đặt theo quần thể tệp thật có cả **ghi âm thật ngoài đời** (tệp cào fold khác, không gồm nhóm giữ riêng), cùng luật phân vị và ngân sách. Khi P3 học lại theo nhãn mới thì đặt lại ngưỡng một lần nữa theo cùng luật.
- **Khử ồn một đoạn (câu 7):** khử ồn một đoạn, dù nhẹ (WebRTC ≤ 2), nay là **02 khử ồn một đoạn**; chỉ khử ồn **cả tệp** mặc định của ứng dụng mới là 01. P0 đã đổi lại 707 bản ghi. Ngưỡng kênh khử ồn đoạn tính lại ở P2 khớp số P0 báo (ngân sách 3: vi 0,955, en 0,969; điểm F: vi 0,42, en 0,65).

## 1. Vu oan trên ghi âm thật ngoài đời đến từ kênh nào

Đo bằng hệ thống v9F (điểm F, lencal, GPU fp32) trên ghi âm thật tiếng Việt chưa sửa:

| Bộ | Vu oan (02 / 03) | Dòng gây vu oan |
|---|---|---|
| `scrapevi` bản gốc (8 nhóm) | 12,6 % | đầu đổi giọng cả tệp có mặt ở 19 / 39 tệp vu oan (lượt 26/11); phần còn lại là các kênh đoạn |
| 37 nhóm kênh mới (`p2x_caovi`) | 5,5 % | đổi giọng cả tệp 7 · khử ồn cả tệp 7 · khử ồn đoạn 1; không có 03 |

- 31 / 36 tệp ra 04 «vùng xám» trên bộ mới là do đầu khử ồn cả tệp.
- Trên bộ lành tính ghép cặp (26/11), hai kênh đổi giọng gây 76 % vu oan; dòng đoạn bám đúng một chỗ trong bản ghi qua mọi biến đổi (nén, lọc, âm lượng).
- Tệp khử ồn ứng dụng (WebRTC ≤ 2, nhãn 01) của bộ cào: hệ thống kết tội 15 % (5 / 34); Req 5 cần ≤ 8 %.

## 2. Mức bắt trên nhóm kênh chưa thấy

Bản sửa dựng từ 37 nhóm kênh mới (`p2x_caovisua`). Công cụ 02 do P2 dựng lại; đối chứng 227 cặp cho thấy điểm trùng bản của nhóm.

| Loại | Nhóm cũ (8) | Nhóm mới (37) |
|---|---|---|
| Đổi giọng cả tệp | 62,2 % | 47,8 % |
| Đổi giọng đoạn | 71,1 % | 69,6 % |
| Khử ồn cả tệp | 45,8 % | 45,7 % |
| Khử ồn đoạn | 77,2 % | 82,6 % |

Theo họ công cụ (vi, ở vu oan 3 %), hai đầu cả tệp gần như mù với:
- **V4** (PSOLA, parselmouth): khoảng 33 %;
- **V6** (python-stretch / Signalsmith): dưới 30 %;
- **N5** (pyrnnoise): khoảng 30 %.

## 3. Đã thử gì trên bản sao hai đầu cả tệp

Bản sao học bằng đúng `heads2.fit_final`; P2 không sửa gì của P3. Chi tiết: `lanes/P2/dau_ca_tep/KET_QUA_CAP.md`, `lanes/P2/BAO_CAO_3011.md` mục 5 và 7.

| Cách | Kết quả trên nhóm kênh chưa thấy |
|---|---|
| Thêm tệp thật cào làm mẫu âm (27/11) | vu oan giảm mạnh, nhưng chỉ vì điểm cả nguồn bị hạ: AUC không đổi; ở cùng mức vu oan, mức bắt không đổi |
| Thêm **cặp đối chứng** (bản gốc + bản sửa của cùng đoạn; 3 460 đoạn / 81 nhóm) | đầu khử ồn tiếng Anh: +21 điểm mức bắt ở vu oan 3 %, kể cả trên bản sửa của nhóm; tiếng Việt: chỉ thấy lợi trên bản sửa do P2 sinh |
| Vector **cả ba tầng** 8 / 12 / 16 thay vì tầng 12 | vài điểm, phần lớn khoảng tin cậy chạm 0 |

- Ở mức hệ thống (mô phỏng), hai thứ trên cộng lại chỉ thêm 1–5 điểm Req 2 ở cùng mức vu oan.
- Đầu khử ồn học cặp vu oan gấp đôi trên ghi âm ngoài đời nếu ngưỡng vẫn đặt trên tập tự nhiên. Vì vậy phải đi kèm ngưỡng có tính tệp thật ngoài đời (câu 2 trong tệp câu hỏi cho P0).

## 4. Dấu hiệu cho kênh khử ồn đoạn

- Kênh khử ồn đoạn hay nổ nhầm đúng chỗ **nền tắt hẳn** (sàn dưới −75 dBFS): đó là dấu vết cổng ồn của ứng dụng họp (01), không phải khử ồn công cụ.
- Dấu hiệu xác nhận dùng được (không phải luật bác): **im lặng số có trong vùng báo mà không có ở đâu khác trong tệp**. Gặp ở 29 / 112 dòng khử ồn đoạn đúng, 0 / 21 dòng nhầm trên tệp thật.
- Mã: `lanes/P2/am_cung/nen_tat.py`, `thu_bo_kiem_nen_tat.py`.

## 5. P2 cấp được ngay

| Thứ | Ở đâu | Ghi chú |
|---|---|---|
| Bộ âm cứng v1: 82 tệp thật kênh nổ nhầm (P3: 75 tệp) | `experts/P2/am_cung_v1/` (thẻ, manifest); âm thanh `data_labels/v6/p2xamcung/` | fold theo nhóm kênh; mỗi bản ghi có `meta.am_cung.dong[]` (kênh, vị trí, điểm, ngưỡng) |
| Vector cặp đối chứng: 10 161 bản (gốc / đổi giọng / khử ồn) | `.tmp_v6/cache/p2_cap_ca_tep.npz` | 6 144 chiều, kèm nhóm kênh, fold, họ công cụ, bước |
| Vector gộp của `scrapevi` / `scrapeen` / `p2x_caovi` / `p2x_caovisua` | `.tmp_v6/cache/p2_gop_*.npz` | GPU fp32 |
| Bộ sinh cặp | `lanes/P2/dau_ca_tep/sinh_cap.py`, `lanes/P2/cao/cong_cu_02.py` | sinh thêm từ host khác được |
| Danh sách nhóm kênh giữ riêng (10 vi + 12 en) | `lanes/P2/nguong_gop/GIU_RIENG.md`, `giu_rieng.json` | tập đo chung, không lane nào học (P0 câu 3) |

Luật dùng: khi học, mô hình fold k chỉ học phần fold ≠ k; bỏ nhóm giữ riêng. P0 đã trả lời câu 1: `scrapeen` trong gói đã lọc tập khoá bản 2, dùng được; kênh tiếng Anh mới phải qua `python -m v6.data.lockbox check` trước khi dùng.

## 6. Câu hỏi cho P3

1. P3 muốn nhận dạng nào: vector gộp như trên, khung XLS-R, hay âm thanh?
2. P3 có đang học lại hai đầu cả tệp hoặc kênh khử ồn / đổi giọng đoạn theo nhãn mới (quyết định 18) không? Nếu có, P2 đo giúp trên nhóm kênh giữ riêng.
3. ~~Họ công cụ V3 (WORLD) của nhóm có khác bản P2 dựng lại không?~~ P0 đã gửi `v6/tools/backends.py`; P2 tự so, P3 không cần trả lời.

**P3 trả lời:**
