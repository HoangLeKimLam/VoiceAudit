# Gemini soát nội dung `p1_tunhien_v2` (26/11): chấm theo luật đã chốt ở NHAT_KY 2.28 (c)

- **Nguồn:**
  - kết quả `F:\CODING\Voiceaudit_ai002\gemini\KQ_SOAT_V2_2611.jsonl`: 162 dòng, 0 dòng lỗi, ghi 04:18, trước khi có báo cáo K1 v2 (04:58);
  - bảng đối chiếu `gemini_soat_v2_2611_map.json`.
- Đây là kết quả **nghe sơ bộ**. Chưa gỡ tệp nào; muốn gỡ thì Huấn nghe xác nhận, rồi chuyển vào `_quarantine/` kèm lý do.

## 1. Ca đối chứng (12)

| trường | đúng | ghi chú |
|---|---|---|
| có lời nói | 12/12 | |
| ngôn ngữ | 12/12 | sách nói Đức / Pháp / Tây Ban Nha → `khac`, có ghi tên tiếng |
| nhạc | 12/12 | |
| loại | 11/12 | FLEURS vi (`v020`, câu đọc) bị nghe là `noi_tu_nhien` |

Không trường nào sai ≥ 3/12, nên **giữ mọi trường**.

## 2. Đoạn thật bị gắn cờ, cần Huấn nghe xác nhận (9/150)

| đoạn | nhóm | fold | Gemini | tự tin | K1 v2 dev (26/11) |
|---|---|---|---|---|---|
| `vi/p1n2_vi_5OrhSJL2Ro4_1` | 16–64 s | 1 | `khong_loi`: chủ yếu tiếng động cơ, máy móc, vài câu ngắn | cao | 04 «quá ít tiếng nói» |
| `vi/p1n2_vi_Wm3fvLhgjCQ_2` | 16–64 s | 2 | `nhac_hat`: khoảng 16 s đầu nói, còn lại chỉ nhạc | cao | 04 «quá ít tiếng nói» |
| `en/p1n2_en_Bie-aw7to4E_2` | 16–64 s | 2 | `nhac_hat`: nhạc hát xen tiếng đám đông | vừa | nhận (đoạn `_1` cùng video: 04 «không phải ghi âm lời nói») |
| `vi/p1n2_vi_4uLaQTs1zcw_1` | 16–64 s | 2 | `doc_van_ban` | cao | nhận |
| `vi/p1n2_vi_hhfBu4Dnv1E_1` | 3–16 s | 1 | `doc_van_ban` | cao | nhận |
| `en/p1n2_en_wEEMxQ9BKjI_1` | 16–64 s | 1 | `doc_van_ban` | cao | nhận |
| `vi/p1n2_vi_Oin9BzsP8tQ_2` | 16–64 s | 4 | `doc_van_ban`, nghi giọng máy, có nhạc nền | vừa | test, không xem |
| `vi/p1n2_vi_3uq8AqIsksg_2` | 16–64 s | 4 | `chuong_trinh` | cao | test, không xem |
| `en/p1n2_en_zoHUd8Iiiec_1` | 3–16 s | 4 | `doc_van_ban` | vừa | test, không xem |

- Fold tra từ `cases.json`. Cột K1 chỉ ghi cho đoạn dev (fold 0–2); đoạn test không xem kết quả K1.
- Không có đoạn nào bị gắn trẻ em hay tôn giáo. Ngôn ngữ Gemini nghe khớp với ngôn ngữ khai ở 150/150 đoạn.
- **Ngoài luật gắn cờ, chỉ để biết:** nhạc nền `nen` 31/150, `chinh` 6/150. Hàng «nền ≤ 10 %» có thể chặn các đoạn này. Nhãn mức nền của Gemini không dùng để đếm.
