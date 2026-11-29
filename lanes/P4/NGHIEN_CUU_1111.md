# P4 — Tổng hợp đợt nghiên cứu 10 hướng n1111 (11/11/2026): requirement P0 chưa đạt

> Tài liệu đề xuất. Đợt này không học, không chấm đầy đủ. Mọi số là thăm dò CPU của agent trên OOF dev (5 fold theo người nói), chưa phải `ghep_thu`, trừ khi ghi khác.
> Brief: [`nghien_cuu_1111/BRIEF.md`](nghien_cuu_1111/BRIEF.md). Báo cáo từng khoá: `nghien_cuu_1111/m01…m10.md`.
> Chỉ tiêu theo `VoiceAudit_6Muc.html` mục 3 + `lanes/P4/CLAUDE.md` §2 + `lanes/CHUNG.md` §3 (đính chính CONTEXT #150).

## 0. Kết luận ngắn

1. **Chỉ có hai chỉ tiêu chưa đạt mà còn đường thật:**
   - **Req 10 ghép en:** A2 kênh cặp đỉnh trên vft4v, TB 3 seed **0,779** @ 0,5 %, P ≈ 50 %.
   - **7a ghép vi:** chỉ đạt khi cộng nhiều thứ; P ≈ 15–25 %.
2. **Không đạt được trong khung nộp** (một FT XLS-R, ngưỡng chung, RTF 0,06), theo oracle của m10 và chẩn đoán m03 / m04 / m07 / m08 / m09:
   - 7b xoá vi / en ≥ 0,65 và Req 10 xoá.
   - vang06 / vang10 / chong, cùng Zalo / gọi ghi lại cho vi.
   - Tập sửa tay vi ≥ 60 %.
   
   ⇒ cần đưa bằng chứng cho P0.
3. **Hai lỗi đo đã lộ ra, phải sửa trước khi báo P0:**
   - **(m08)** ồn 10 dB dùng đúng 60 tệp MUSAN đã có trong tập học FT-4v, nên số dev lạc quan.
   - **(m06)** cách tính phân vị ngưỡng lệch một bậc: ở q = 0,5 %, vu oan kỳ vọng 0,62–0,72 %/kênh ngay cả khi dữ liệu hoán đổi được. Đây là mã P0; Claude chưa tự kiểm dòng mã.
   
   Ngoài ra số 7a / 7b đang báo @ 0,4 % (P4 tự chọn); thước chính thức là 0,5 %.

## 1. Số @ 0,5 %/kênh chính thức (`experts/P4/dem/CHINH_THUC_NS005.md`, `ghep_thu`)

| bản | 7a vi (b) / (a) | 7b vi (b) / (a) | 7a en | 7b en | vu oan vi (b) | en thô |
|---|---|---|---|---|---|---|
| vft4v | 0,706 / 0,684 | 0,356 / 0,230 | 0,854 | 0,383 | 6/570 | 0/53 |
| vft4vs1 | 0,701 / 0,685 | 0,310 / 0,198 | 0,855 | 0,467 | 8/570 | 0/53 |
| vft4vs2 | (đang chấm) | | | | | |

## 2. Bảng requirement — trần và khả năng (m10, kèm từng khoá)

| requirement (6Muc) | ngưỡng | hiện tại (TB seed) | trần trong khung (oracle) | P(đạt) | hướng |
|---|---|---|---|---|---|
| 7a ghép vi | ≥ 0,80 | ≈ 0,70 (b) @ 0,5 % | verify hoàn hảo 0,945; bỏ 15 tệp đuôi 0,79–0,80 | 15–25 % | K2 (đang lặp seed) + m01 A + m02 nghe mù |
| 7a ghép en | ≥ 0,80 | 0,85 | — | ✅ | |
| 7b xoá vi | ≥ 0,65 | ≈ 0,33 (b) | nới ngân sách ×10 chỉ 0,47–0,50; bắt mọi cắt cứng / fade 5 ms đã đề cử: ≈ 0,61 | < 2 % | m04 A + B (+0,03…+0,07), m03 entropy CTC (+0…+0,03) |
| 7b xoá en | ≥ 0,65 | ≈ 0,43 | nới ×10: 0,62–0,64 | < 5 % | như trên |
| Req 10 ghép en | ≥ 78 % | 0,742 (A1, 3 seed @ 0,5 %) | giải mã 0,810 | **≈ 50 %** | **m05 A2 kênh cặp: 0,779** |
| Req 10 ghép vi | ≥ 78 % | 0,522 | — | < 5 % | theo 7a vi |
| Req 10 xoá | ≥ 78 % | 0,22–0,24 | verify hoàn hảo: vi 0,767–0,783 | ≈ 0 % | — |
| Req 11 | ≥ 0,80 | 0,83 / 0,86 | | ✅ | |
| ngân sách 0,5 %/kênh | | vi (b) ghép 0,70 % / xoá 0,58 % (TB 3 seed); en seed 2 vượt (fold 4) | | phụ thuộc P0 quyết thước | m06 |
| điều kiện ≥ 60 % mức gốc | | | | | |
| — nén ≥ 24 kbps | | ghép đạt; mp3_32 xoá vi ×0,57 | | gần đạt | |
| — ồn 10 dB | | vi ghép ×0,63–0,67; en xoá ×0,54 (số lạc quan) | | ≈ 26–30 % | m08: đo lại, rồi FT với ngân hàng ồn rộng |
| — vang03 | | vi ×0,2, en ×0,39 | biết điều kiện: ghép ×0,73–0,75 | ≈ 10 % | m07 K3b định tuyến đúng họ RIR |
| — vang06 / vang10 / chong | | ×0–0,18 | ≤ ×0,45 | < 3 % | giới hạn vật lý (C50 1–5 dB) |
| — Zalo / gọi ghi lại | | vi ×0,40–0,49 | | < 5 % | NS WebRTC xoá tin |
| — WhatsApp (Opus 16), AMR-WB 12,65 | | | | báo riêng (< 24 kbps) | |
| — VoLTE | | | | P0 phán bitrate | |
| tập sửa tay (báo riêng) | ≥ 60 % | vi 27 % (b) / 19 % (a), en 47 % (vft4v 3 seed, đã có sẵn trong MOPHONG_*) | | vi < 5 %, en ≈ 15 % | 0/150 ca người thật |
| Req 4 / Req 6 / RTF | | 6–7 % (hệ thống) / 0 % ✅ / +0 ✅ | | | |

## 3. Xếp hạng hướng đi

| hạng | hướng | chỉ tiêu | ước lượng | chi phí | khoá |
|---|---|---|---|---|---|
| 1 | **A2 kênh cặp đỉnh trên vft4v** (`experts/P4/kenh_cap.py`, cấu hình khoá 09/11) | Req 10 ghép en / vi | en TB 0,742 → 0,779, vi +0,03…+0,06; Δ > 2SE mọi ô; 17/18 ô đuôi dương; xáo nhãn âm. vu oan vi (b) tổng 3 seed 20 → 22 | 0 GPU, RTF ≈ 0; cần Long duyệt thêm dòng | m05 |
| 2 | **Sửa phép đo:** báo @ 0,5 %; ồn không trùng tập học; thêm 4 codec P0 (aac_24 / 32, opus_32, mp3_128); tăng n; phán VoLTE | điều kiện, ngân sách | không lãi điểm, nhưng số báo P0 phải đúng | 1 h CPU + 1–1,5 GPU-giờ suy luận | m06, m08 |
| 3 | **K2 lặp seed** (đang chạy) + m01 A (thành viên khác nền có tinh chỉnh, gộp muộn chỉ vi) | 7a vi | K2 seed 0 +0,032; m01 A +0,03…+0,05; P(0,80) 5–10 % riêng A | A: 0,6 GPU-giờ tới cổng, 3–5 GPU-giờ đủ; RTF +0,01–0,03 | m01 |
| 4 | **Nghe mù 15 đỉnh đuôi vi** (+ 15 đối chứng + 10 mép ghép thật) do P0 / người ngoài | 7a vi, ngân sách vi | nếu qua: trần 7a vi 0,77–0,80; P(qua) ≈ 20 % | 0 GPU, ≈ 1 giờ người | m02 |
| 5 | m04 A + B: sinh dữ liệu đúng ô yếu (fade ≥ 20 ms, mức kỹ, trong lặng; xin P0 mã bộ sinh) + nhãn `ignore` phần lặng chứa mối | 7b | vi +0,03…+0,07, en +0,02…+0,05 | pilot 6 GPU-giờ, đủ 27 | m04 |
| 6 | FT-4v học với ngân hàng ồn rộng (nếu on10 đo lại < 0,6) | ồn 10 dB | P ≈ 30 % | ≈ 7 GPU-giờ / seed | m08 |
| 7 | K3b: định tuyến vang (bao sóng + mức FT-4v cả tệp, học trên thật ⊛ `rir_k02`, ánh xạ mức theo họ `rir_k02`) | vang03 | vi ×0,2 → 0,3, en ×0,39 → 0,46; P(≥ 0,6) ≈ 10 % | 0,6 GPU-giờ, RTF +0,002 | m07 |
| 8 | entropy CTC tại mối làm cột HGB xoá (bản Apache espeak-phoneme; mô hình đo là NC nên chỉ đo) | 7b | +0…+0,03 | bước 0 CPU 40 phút; RTF 0,02–0,09 cần đo lại khi máy rảnh | m03 |

**Đã đóng đợt này:**
- đổi nền đóng băng (whisper, XLS-R, Zipformer-vi: AUC đuôi 0,49–0,60);
- whisper đóng băng cho kênh / vang;
- chồng hai nguồn trong crossfade, click / dư LPC (AUC gộp +0,000);
- dấu cắt phân biệt xoá với rút lặng (AUC 0,46–0,62, cùng một phép cắt);
- ngưỡng riêng theo điều kiện;
- phân vị conformal (−0,031), bootstrap theo người (−0,07);
- hạ ngưỡng vi về 0,70 (vu oan 2,1–3,0 %);
- kênh vùng cột 4 (`fspl`);
- k10 FT-4v + âm khó vi (cổng fold 0 trượt, #152).

## 4. Việc cần Long / P0 quyết
1. Thước vận hành **0,5 %** (bỏ 0,4 % tự chọn).
2. Cách tính phân vị ngưỡng: lệch một bậc (m06).
3. Kiểm ngân sách theo từng kênh (TB seed + CI) hay theo hợp 2 kênh.
4. Mẫu số Req 10: bỏ tệp chuyển 04, theo «Điều kiện chấm».
5. Duyệt **A2 kênh cặp** (thêm dòng; vu oan vi +2 / 3 seed).
6. Nghe mù 15 tệp đuôi vi (m02 §3); luật dời phải áp cả lockbox.
7. VoLTE tính theo chặng thấp nhất (12,65 kbps, báo riêng) hay theo tệp cuối (AAC 64).
8. Xin mã bộ sinh dữ liệu xoá của P0 (m04).
9. Tập sửa tay người thật: cần 8 người ngoài nhóm × 1,5 giờ; thêm `p4_suatay` vào `BO` của `ft3_ghep.py`.
10. Bằng chứng cho P0 về các chỉ tiêu ngoài tầm: 7b, Req 10 xoá, vang ≥ 0,6 s / chong, Zalo / gọi vi, sửa tay vi. Hạ chỉ tiêu hay không là quyết định của Long.
