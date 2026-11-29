# P4 — Nghiên cứu 18/11/2026: tài liệu mới 2025–2026 và hướng có chủ đích cho các requirement còn hở

Long, 18/11: «research dự án tương tự / vấn đề req chưa đạt, giải pháp của họ, mô hình mã nguồn mở làm tốt; cần hướng giải quyết có chủ đích hơn».

Đọc kèm 4 đợt trước: `NGHIEN_CUU_2510.md` (tài liệu tới 10/2026), `NGHIEN_CUU_0711.md` §6 (20 hướng đóng), `NGHIEN_CUU_0911.md`, `NGHIEN_CUU_1111.md` §3. Đợt này chỉ ghi cái **mới** hoặc cái đổi kết luận.

## 0. Kết luận ngắn

1. **Không có mô hình mở nào làm được bài của P4.** Mọi hệ định vị công khai (BAM, SAL, BISL, CFPRF, LOCO, T3-Tracer, ISA/MIST, ThinkOmni) học và chấm trên đoạn **TTS / VC chèn vào**. Ghép lời thật–thật và **xoá** không nằm trong benchmark nào, trừ ADD23 track 2 (zh, F1 đoạn 0,61–0,74 trong miền). Chuyển miền từ các bộ này đã đo ở P4: EER 34–57 % (h17, đóng). ⇒ «cắm mô hình có sẵn» không phải lối ra.
2. **Hai bài 2026 nói đúng lỗi của P4.**
   - *Temporal Anchors* (arXiv 2610.04479): mối nối thật–thật có đánh đổi giữa vu oan và bỏ sót. Xếp hạng trên ca tự dựng tốt lên **không** kéo theo bỏ sót ở ngưỡng cố định tốt lên. Thứ hạng tầng encoder đổi theo bộ dữ liệu. Đây đúng là triệu chứng của de_cu_ft (#343) và D1 (#341).
   - *SAL* (arXiv 2601.21925): mô hình học biên thì chỉ bắn ở chỗ chuyển tiếp, không nhìn nội dung; sửa bằng nhãn vị trí trong đoạn + Cross-Segment Mixing.
3. **Giải phẫu của P4 (#344–#345) chỉ ra một cơ chế cụ thể.** Gai giả trên tệp thật nằm ở chỗ ngắt lặng nông và lời liền mạch, không thuộc loại âm riêng nào. Ở đó LoRA (z_ft 3,6) và X1 (z_x1g 4,4) cùng bắn. Nghĩa là mô hình học «có chỗ ngắt / chuyển âm ⇒ xoá», không học «có bước nhảy so với chính chỗ đó khi chưa sửa». Mọi lần học lại trước đều dùng **âm không ghép cặp** (ngẫu nhiên, âm khó khai thác) nên không ép được phân biệt này.
4. **Ba hướng có chủ đích** (mục 2): (H1) học cột xoá bằng **cặp sinh đôi** cùng vị trí, sửa / chưa sửa; (H2) bộ kiểm chứng **liền mạch** học tự giám sát trên tiếng thật đã cào, cắt đúng chỗ người sửa thật hay cắt; (H3) chép công thức **SAL** cho cột ghép, nhắm Req 10g vi.
5. **7b vi ≥ 0,65 vẫn nằm trên trần của cả ngành.** Hướng nào ở đây cũng chỉ kỳ vọng thêm vài điểm. Chỉ tiêu gần nhất là **7b en (0,617 → 0,65, thiếu 0,033)** và **10g vi (0,713 → 0,78)**.

## 1. Tài liệu mới (sau 25/10)

| Bài | Bài toán | Điều dùng được cho P4 | Mã |
|---|---|---|---|
| SAL — Mao, Huang, Qian, ICASSP 2026 ([2601.21925](https://arxiv.org/abs/2601.21925)) | định vị đoạn giả | Nhãn vị trí trong đoạn (S/M/E) + **Cross-Segment Mixing** (trộn đoạn hai câu khi học, 2 vòng tốt nhất); vượt baseline chéo bộ (LPS) | [SentryMao/SAL](https://github.com/SentryMao/SAL) (kiểm giấy phép trước khi chép) |
| BISL ([2609.25822](https://arxiv.org/abs/2609.25822)) | định vị đoạn giả | Nhánh biên mô hình **hiệu đặc trưng khung kề** để tách chuyển-thật khỏi biến thiên âm học thường + nhánh nhất quán trong đoạn | hứa công bố |
| Temporal Anchors ([2610.04479](https://arxiv.org/abs/2610.04479)) | chẩn đoán | Ghép thật–thật: đánh đổi vu oan / bỏ sót; tăng cường hạ vu oan trên mối thật nhưng thứ hạng ≠ ngưỡng cố định; thứ hạng tầng đổi theo bộ | [mysxs/partial-spoof-diagnostics](https://github.com/mysxs/partial-spoof-diagnostics) |
| Forensic Similarity for Speech ([2510.02864](https://arxiv.org/abs/2510.02864)) | so cặp đoạn | Mạng Siamese chấm «hai đoạn có cùng dấu vết pháp chứng không», tổng quát sang dấu vết chưa thấy; có thử cho ghép | — |
| CPNet (video, AAAI 2022) | tự giám sát | Ba pretext về liền mạch; **định vị chỗ gián đoạn** là pretext hiệu quả nhất | — |
| MIST / ISA ([2605.02223](https://arxiv.org/abs/2605.02223)) | nhiều vùng sửa mức từ | Cửa trượt thô→tinh + đề cử vùng chịu khe hở + tinh biên; chỉ có thay, không xoá | công bố (chưa kiểm link) |
| LENS-DF ([2507.16220](https://arxiv.org/abs/2507.16220)) | tệp dài ồn nhiều người | Công thức sinh dữ liệu dài; P4 đã thử học tệp dài cào (DD) và bại | — |
| Zero-shot hội thoại nhiều người ([2609.10051](https://arxiv.org/abs/2609.10051)) | tệp dài thật | Vu oan trên lời thật < 6 % nhưng lệch biên ~3,5 s — chưa tới mức pháp chứng | — |
| SINE / Detecting the Undetectable ([2501.03805](https://arxiv.org/abs/2501.03805)) | sửa liền mạch bằng Voicebox | Cắt-dán dễ hơn sửa ngữ cảnh; SSL bắt tốt sửa neural | hứa công bố |
| Audio-LLM: ThinkOmni ([2607.26553](https://arxiv.org/abs/2607.26553)), PELM ([2601.21463](https://arxiv.org/abs/2601.21463)) | phát hiện + định vị sửa (có xoá) | Dựa nội dung, RTF ×50–1 000 ⇒ trái luật nhãn theo dấu vết kỹ thuật (đã đóng h19) | — |

## 2. Ba hướng (đề xuất; chờ Long duyệt, chưa chạy)

### H1 — Cặp sinh đôi cho cột xoá (ưu tiên 1)

- **Giả thuyết:** gai giả ở chỗ ngắt nông là do mô hình chưa từng phải phân biệt «chỗ ngắt bị cắt» với «chính chỗ ngắt đó khi chưa cắt».
- **Cách làm:** bản sao `ssl_ft.py` (LoRA w2v-BERT, như FTBE). Mỗi hàng xoá natvi / naten có `meta.host_file` và `edits[].start/end/joint` ⇒ lấy đoạn 3 s quanh đúng vị trí đó trên tệp gốc `nguyen_ban` làm **âm sinh đôi**, đặt cùng batch.
  - Loss = BCE + margin xếp hạng giữa cặp: s(sửa) − s(sinh đôi) ≥ m.
  - Thêm âm «ngắt nông» tự nhiên của tệp gốc cùng người.
- **Khác các lần đã đóng:**
  - loss đuôi h08 dùng L12 đóng băng, không ghép cặp;
  - X1HN, ft_ben và âm khó khai thác đều không ghép cặp;
  - Temporal Anchors chỉ dùng tăng cường.
- **Cổng đặt trước** (thước cuối 3 seed, so FBGME3_FTBE3):
  - sàng 1 seed: 7b vi hoặc en ≥ +0,02;
  - xác nhận trên 2 seed **chưa xem**;
  - 7a vi ≥ −0,005, vu oan ≤ +1;
  - bộ thực tế `bao_kv.py`: không ô tụt > 2 điểm %, vu oan tệp thật ngoài không tăng.
- **Chi phí:** ≈ 0,5 ngày mã; GPU như LoRA 8 s (5 fold × ~2 h ≈ 10 GPU-giờ / seed).
- **Khả năng qua:** ~25 %. Mục tiêu thật là **7b en +0,033**.

### H2 — Bộ kiểm chứng liền mạch tự giám sát trên tiếng thật cào (ưu tiên 2)

- **Giả thuyết:** bộ sinh của nhóm đặt mối xoá **trong dòng lời** (0 % trong lặng), còn người sửa thật cắt 84–97 % trong lặng (NGHIEN_CUU_0711 §0.4). Tập sửa tay vi chỉ 19 % xoá là hệ quả.
- **Cách làm:** pretext kiểu CPNet / forensic-similarity: «đoạn phải có phải là phần tiếp nối liền ngay sau đoạn trái trong cùng bản ghi không».
  - Dương: nhảy cóc k = 0,2–3 s, điểm cắt đặt **theo phân bố của người sửa thật** (trong lặng, bám qua 0, fade 0–30 ms).
  - Âm: tiếp nối tự nhiên, gồm vấp, ngắt, thở.
  - Dữ liệu không giới hạn từ bộ cào CC đã qua kiem_bo (`p4_dd_*`, `p4_cao_*`), fold theo người.
  - Dùng làm thành viên cột xoá (chấm tại ứng viên + dày).
- **Khác h13 (A|B|A, đặc trưng tay, AUC 0,69):** học, quy mô lớn, đúng phân bố cắt của người.
- **Rủi ro:** trùng thông tin với LoRA FTBE. Bước 0 rẻ là đo AUC trên `p4_suatay_*` / `p4_catlang_*` (chỉ chấm) **trước** khi ghép vào cột.
- **Chi phí:** 1–1,5 ngày mã + ~10 GPU-giờ.
- **Khả năng:** ~15–20 %. Mục tiêu: tập sửa tay vi xoá, 7b.

### H3 — Công thức SAL cho cột ghép, nhắm Req 10g vi (ưu tiên 3)

- **Giả thuyết:** 10g vi 0,713 hụt vì mốc biên lệch. Nhãn vị trí trong đoạn + CSM cho biên rõ hơn mà không chỉ dựa vết chuyển (đúng chẩn đoán của SAL).
- **Cách làm:** chép đầu SAL (nhãn S/M/E + CSM 2 vòng khi học) lên khung w2v-BERT LoRA hiện có. Học trên ghép natvi / naten + CSM từ đoạn thật khác người. Làm thành viên gộp muộn cột 0 như bg của FBG.
- **Cổng:** 10g vi ≥ +0,02 trên 2 seed chưa xem; 7a vi, 11g vi ≥ −0,005; vu oan ≤ +1; bộ thực tế không tụt.
- **Chi phí:** 1 ngày chép (kiểm giấy phép repo) + ~10 GPU-giờ.
- **Khả năng:** ~20 %.

### Không làm

- Cắm trọng số công khai (BAM / SAL / CFPRF / LOCO) để chấm thẳng: miền TTS (h17).
- Audio-LLM: nội dung + RTF (h19).
- Học tệp dài kiểu LENS-DF: DD đã bại.
- Tăng cường kiểu Temporal Anchors một mình: chính bài đó nói không chuyển thành ngưỡng cố định.

## 3. Thứ tự đề nghị

1. Chờ LoRA 8 s (`9v_34..36`, bảng `experts/P4/dem/N1118_W8_TC.md` ~21:30–22:00).
2. **H1** (rẻ nhất, cơ chế khớp giải phẫu nhất). Có thể chạy song song **H2 bước 0** (CPU / GPU nhẹ, chỉ đo AUC).
3. **H3** nếu còn GPU.

Trần 6 job / 600 % CPU giữ nguyên.
