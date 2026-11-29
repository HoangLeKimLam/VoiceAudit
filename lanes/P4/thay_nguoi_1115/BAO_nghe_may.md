# Báo cáo agent `nghe_may`: «nghe máy» thay nghe tay (15/11/2026)

**Đây không phải nghe tay người.** Claude không nghe được âm thanh. Mọi phán xét dưới đây đến từ mô hình chạy cục bộ. Âm thanh không rời máy và không gửi lên API ngoài nào.

## 0. Tóm tắt

- Mỗi câu hỏi mà người nghe trả lời được hỏi bằng **bộ đo chuyên dụng** (theo chỉ đạo của chủ lane chiều 15/11) và bằng **audio-LLM** Qwen2.5-Omni-3B. Mọi câu đều được **hiệu chỉnh trên dữ liệu biết chắc nhãn** trước khi dùng.
- Luật «dùng được để gắn cờ» đặt **trước khi xem số**: cận dưới KTC 95 % của AUC ≥ 0,80 **và** đặc hiệu giữ-ngoài ≥ 0,90, xét riêng từng ngôn ngữ.
  - AUC 0,65–0,80: chỉ báo.
  - Dưới 0,65: không dùng.
- **Chỉ một câu đạt luật: nhạc nền bằng AST, tiếng Anh** (AUC 0,991 [0,981–0,999]).
- **Câu quan trọng nhất của nghe tay, «chỗ sửa có nghe ra không», máy KHÔNG trả lời được:**
  - audio-LLM: AUC 0,46–0,58;
  - bộ lọc vết cắt: 0,50–0,52.

  Detector P4 có AUC cao trên natvi / naten (OOF), nhưng **chưa có điểm** cho các bộ trong danh sách nghe (mục 4.3).
- **Áp lên 364 nguồn** (mọi danh sách nghe + Luận Sách + `app_zoom` + nguồn đối chứng): **0 cờ `nghe_may:` mới.** Không xoá, không sửa manifest nào.
  - Đề xuất `app_zoom`: **nhận 23 / 43 nguồn** qua mọi phép đo máy, **giữ cờ 20 nguồn** (mục 5.3).
  - Luận Sách: bộ chống giả mạo xếp **cả 35 / 35 cửa sổ** của 2 nguồn vào vùng «giọng máy», cao hơn 38 / 40 kênh tiếng Việt khác. Nhưng câu này chỉ ở mức «chỉ báo», và có nhiễu do hậu kỳ. **Giữ cờ cũ** `nghi_giong_may_chua_nghe` (mục 5.2).
- Thư hỏi P0 (bản nháp, **chưa gửi**): `lanes/P4/thay_nguoi_1115/THU_P0_NGHE_MAY.md`.

## 1. Mô hình và cài đặt

| câu hỏi | bộ đo | giấy phép | ghi chú |
|---|---|---|---|
| tất cả (audio-LLM) | **Qwen2.5-Omni-3B**, chỉ phần «thinker», nf4 (bitsandbytes), rev `f75b40e3` | **Qwen Research License**: chỉ nghiên cứu / đánh giá, không thương mại | MMAU 63,3, hơn Qwen2-Audio-7B (49,2, Apache-2.0); chọn vì vừa VRAM. Chỉ dùng để đo dữ liệu, không đưa vào sản phẩm. Nếu P0 coi dự án là thương mại, đổi sang Qwen2-Audio-7B |
| nhạc nền | AST `MIT/ast-finetuned-audioset-10-10-0.4593`, p(Music) | BSD-3 | đã có trong cache HF của nhóm; kiem_may của các agent cào cũng dùng, nhưng **chưa hiệu chỉnh** |
| giọng máy | `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`, p(fake) | Apache-2.0 | XLS-R tinh chỉnh trên ASVspoof2019. Lane P5 **không có** bộ phát hiện TTS trong kho: nhánh `lane/p5` chỉ có bộ sinh `v6/tts_multi`, đã kiểm read-only. Không tìm thấy checkpoint AASIST / RawNet2 cục bộ |
| số người nói | `microsoft/wavlm-base-plus-sv` (x-vector) | MIT | điểm = 1 − cos nhỏ nhất giữa các khúc 2 s không chồng |
| vết cắt | bộ lọc vết cắt `experts/P4/cao_1113/cao_en_dai/kiem.su_kien` (đọc, không sửa) | — | số sự kiện trong cửa sổ: số 0, nhảy nền / mức, click, cắt đỉnh, lặng dài |

- **Venv riêng:** `VoiceAudit_dl/models_ngoai/nghe_may/venv` (uv, Python 3.11, torch 2.5.1, transformers 4.52.4). Không đụng `KHO/.venv`.
- **Cách cài:** `cai.sh`. Trọng số ở `models_ngoai/nghe_may/Qwen2.5-Omni-3B/` (`tai_mohinh.sh`).
- **Cách hỏi audio-LLM:**
  - không sinh chữ, chỉ đọc logit của token trả lời đầu: s = logsumexp(Yes, yes) − logsumexp(No, no);
  - với câu số người: P(chữ số ≥ 2);
  - 5 câu hỏi (tiếng Anh) nằm trong `nghe.py`.
- **Bảng nhúng và lm_head đặt trên CPU**, khung đệm bị cắt:
  - đầu ra trùng **từng bit** với bản đặt cả lên GPU (job thử 1 so với thử 3, 50 / 50 câu);
  - VRAM đo bằng nvidia-smi: **3 086 MiB** (job `16_nghe_may_chay`, 11 164 câu, 1 h 51 phút);
  - job bộ đo chuyên dụng `17_nghe_may_ast`: **1 544 MiB**.
- **VRAM, ghi thật:**
  - Job thử `15_nghe_may_thu` khai 4 000 nhưng dùng 4 580 MiB: **khai thiếu**, trước khi tối ưu.
  - Job chính khai 3 400, dùng 3 086 MiB: khai đủ phần thật nhưng thiếu lề 500 theo chỉ đạo mới. Khi nhận chỉ đạo, đã sửa đầu job đang chạy thành 3 600.
  - Job `52_ziphn_s2_f0` của agent chính OOM lúc 17:05 trên cuda0, khi job chính của tôi đang chạy. Có thể tôi góp phần.
  - Từ đó: khai VRAM thật + 500 MiB, tối đa 1 job GPU cùng lúc (các job nối nhau bằng `# DEP`).

## 2. Bộ hiệu chỉnh (nhãn biết chắc từ cách tạo tệp)

`experts/P4/thay_nguoi/nghe_may/dung_bo.py` → `experts/P4/cache/thay_nguoi_nghe_may/muc.jsonl` (4 098 cửa sổ).

**Loại khỏi hiệu chỉnh:**
- bản ghi có `meta.lockbox`, `tam_loai` hoặc `ngoai_pham_vi`;
- nguồn `vss` (podcast, có thể nhiều người / có nhạc).

`chinh_sach` chỉ được giữ cho `may_*`: chỉ đo trên máy này, không học, không chia.

| bộ | dương | âm | n (vi + en) |
|---|---|---|---|
| S: mối nối / nghĩa, natvi / naten `cfg = goc` | cửa sổ 6 s quanh chỗ sửa (ghép: `start`; xoá: `joint`), mức thường / kỹ / vụng | cửa sổ `nguyen_ban` (+ `nguyen_ban_vsasv` cho vi) | 408 + 408 |
| D: mối nối **trong tệp cào dài** (cùng miền áp dụng) | cửa sổ quanh 1 chỗ sửa của `p4_cao_vi_dai` / `p4_cao_en_dai` (1 tệp / người) | cửa sổ cách mọi chỗ sửa ≥ 10 s, **cùng tệp** | 86 + 200 |
| M: nhạc nền | lời thật + nhạc MUSAN (76 bài fma, 4,99 h; tải từ openslr, chỉ phần music) ở SMR 26 / 20 / 14 dB (nhạc 5 % / 10 % / 20 % biên độ lời) | lời sạch (40) + lời có **ồn không phải nhạc** MUSAN-noise SNR 10–20 dB (40) | 161 + 161 |
| K: số người | 2 người khác nhau cùng kho, nối A ~4 s + khe 0,25 s + B ~4 s, khớp RMS | 1 người, cửa sổ 8 s | 200 + 200 |
| T: giọng máy | vi: natvi `may_*` viXTTS (38 tệp còn trên đĩa: 7 cả tệp, 13 chèn, 18 thay) + 60 MMS-TTS-vie. en: 60 Kokoro (8 giọng mặc định) | `nguyen_ban` | 218 + 180 |

- TTS chung (MMS, Kokoro) dùng giọng mặc định của mô hình, **không nhái ai**. Lời đọc lấy từ `orig_text`. Script: `sinh_tts.py`. Kokoro chạy bằng venv P5, chỉ đọc. MMS tiếng Anh bị dừng vì quá chậm trên CPU.
- **Thống kê:** AUC kèm KTC 95 % bootstrap 2 000 lần, rút theo **cụm người nói**. TTS chung lấy cụm theo giọng: Kokoro 8 cụm, MMS theo tệp.
- **«Giữ-ngoài»:** chọn ngưỡng ở nửa A (chia theo băm `person`), đo ở nửa B, rồi đảo lại.
- **Ngưỡng gắn cờ:** đặc hiệu 95 % trên âm tính cùng ngôn ngữ.
- Mã: `cham.py`, có tự kiểm. Bảng đầy đủ, kể cả từng nhóm con: `experts/P4/cache/thay_nguoi_nghe_may/cham.md`.

## 3. Độ tin từng câu hỏi

| câu | bộ đo | ngôn ngữ | n dương / âm (người) | **AUC [KTC 95 %]** | nhạy / đặc giữ-ngoài | nhạy ở đặc 95 % | xếp |
|---|---|---|---|---|---|---|---|
| **nhạc nền** | **AST** | en | 81 / 80 (125) | **0,991 [0,981–0,999]** | 0,98 / 0,94 | 0,96 [0,90–0,99] | **dùng để gắn cờ** |
| nhạc nền | AST | vi | 81 / 80 (69) | 0,737 [0,653–0,825] | 0,69 / 0,71 | 0,02 | chỉ báo (*) |
| nhạc nền | audio-LLM | en / vi | như trên | 0,713 [0,626–0,794] / 0,611 [0,526–0,702] | | | không dùng |
| giọng máy | XLS-R chống giả mạo | vi | 98 / 120 (125) | 0,845 [0,765–0,933] | 0,71 / 0,94 | 0,70 [0,61–0,79] | chỉ báo |
| giọng máy | XLS-R chống giả mạo | en | 60 / 120 (108) | 0,810 [0,651–0,973] | 0,48 / 0,67 | 0,47 | chỉ báo |
| giọng máy | audio-LLM | en / vi | | 0,889 [0,788–0,971] / 0,625 [0,529–0,718] | | | chỉ báo / không dùng |
| số người | WavLM-SV | en | 100 / 100 (186) | 0,915 [0,874–0,948] | 0,85 / **0,76** | 0,59 | chỉ báo (đặc hiệu < 0,90) |
| số người | WavLM-SV | vi | 100 / 100 (138) | 0,803 [0,728–0,870] | 0,72 / 0,69 | 0,21 | chỉ báo |
| số người | audio-LLM | en / vi | | 0,610 / 0,689 | | | không dùng; đếm đúng số 60 % [55–65 %] |
| **chỗ sửa nghe ra** (tệp dài, D) | audio-LLM | vi / en | 43 / 43; 100 / 100 | 0,547 [0,441–0,647] / 0,482 [0,408–0,555] | | | **không dùng** |
| chỗ sửa nghe ra (D) | bộ lọc vết cắt | vi / en | | 0,523 [0,465–0,581] / 0,505 [0,490–0,520] | | | **không dùng** |
| chỗ sửa nghe ra (natvi / naten, S) | audio-LLM | vi / en | 204 / 204 | 0,458 [0,409–0,503] / 0,584 [0,533–0,630] | | | không dùng (cả mức «vụng»: vi 0,455, en 0,529) |
| câu sau sửa còn nghĩa (D / S) | audio-LLM | vi / en | | D 0,460 / 0,602; S 0,524 / 0,629 | | | không dùng |

(*) **AST tiếng Việt thấp là do nhãn âm tính bẩn, không phải do bộ đo.** Cùng một nhạc MUSAN trộn vào, tiếng Anh đạt 0,99. Còn bản «sạch» tiếng Việt (VietCeleb / VSASV / vox, gốc YouTube) đã có nhạc thật:
- p(Music) > 0,5 ở 39 % cửa sổ VSASV sạch (trung vị 0,45) và 22 % cửa sổ celeb sạch;
- tiếng Anh (VoxPopuli / EdAcc / AMI): 0 %, trung vị ≤ 0,02.

Theo đúng luật, vi vẫn chỉ ở mức «chỉ báo». Muốn dùng cho vi thì cần âm tính tiếng Việt chắc chắn không nhạc, ví dụ tự thu.

**Chi tiết theo mức nhạc (AST, en):** 26 dB 0,980; 20 dB 0,996; 14 dB 0,998. audio-LLM ở cùng các mức: 0,59 / 0,69 / 0,86.

**Chi tiết giọng máy (XLS-R):**
- TTS cả tệp: MMS-vie 0,981 [0,957–0,996]; viXTTS 0,848; Kokoro-en 0,810.
- **Đoạn TTS chèn / thay trong lời thật** (đúng kiểu 03 giọng máy cục bộ): **0,54 / 0,61**, gần ngẫu nhiên.
- audio-LLM ở chèn / thay: 0,29 / 0,49.

**Nhận xét chung về audio-LLM:**
- Mô hình gần như luôn trả lời «No» với vết cắt (p(yes/no) ≈ 1, nhạy ở ngưỡng 0 = 0–1 %).
- Với giọng máy thì gần như luôn trả lời «Yes»: đặc hiệu ở ngưỡng 0 chỉ 4 % (en) / 32 % (vi).
- Thứ hạng của nó chỉ có ích một phần ở TTS tiếng Anh. Câu «câu còn nghĩa» tiếng Việt không hơn ngẫu nhiên.

## 4. Áp dụng

`ap_dung.py`. Mỗi nguồn (`host_file` trong một bộ) được nghe:
- tệp sửa: ±3 s quanh mọi chỗ sửa + 3 cửa sổ cách chỗ sửa ≥ 10 s;
- tệp thật: 5 cửa sổ ngẫu nhiên;
- Luận Sách: 12 cửa sổ / nguồn;
- `app_zoom`: 6 cửa sổ + 4 cửa sổ quanh chuỗi số 0.

**Luật cờ:** chỉ dùng câu «dùng để gắn cờ» của đúng ngôn ngữ, khi ≥ 2 cửa sổ **và** ≥ 40 % cửa sổ vượt ngưỡng. Cờ lan sang mọi bản ghi cùng nguồn. Nhạc là điều kiện có chủ đích của bộ sinh (ví dụ `p4_sau_sua … nen_nhac`) thì không tính.

### 4.1 Danh sách đã nghe máy

| danh sách | nguồn | cờ mới |
|---|---|---|
| `p4_cao_vi_dai/nghe_tay.tsv` + `nghe_tay_lo2b.tsv` (48 bản ghi) | 19 + 18 | 0 |
| `cao_1113/BAO_cao_en_dai.md` §5 (`meta/nghe_ds.txt`, 34) + đợt 5 (`nghe_ds_d5.txt`, 8) | 29 + 7 | 0 |
| `BAO_cao_vi_hoithoai.md` (`meta/ds_nghe24.txt`, 24; `p4_cao_vi_hoithoai` + `_ngoaile`) | 22 | 0 |
| **thêm theo điều phối:** `experts/P4/thay_nguoi/sinh_o/danh_sach_nghe.tsv` (100: `p4_haikenh`, `p4_haimicro_vi_mophong`, `p4_sau_sua`, `p4_trung_loi`, `p4_vitri_gan`) | 93 | 0 |
| `p4_suatay_mp/nghe_may.tsv` (24) | 23 | 0 |
| `experts/P4/n1115/dz_hoithoai/dem_o_p4_cao_vi_hoithoai_dz.md` / `…_ngoaile_dz.md` (24 + 24) | 21 + 24 | 0 |
| Luận Sách (8 bản ghi, 2 nguồn) | 2 | 0 |
| `app_zoom` (`p4_cao_en_dai_d5`) | 43 (+ 2 nằm trong `nghe_ds_d5`) | 0 |
| nguồn đối chứng: 40 kênh `p4_cao_vi_dai`, 45 tệp thật `p4_cao_en_dai` | 85 | 0 |

**Bảng từng bản ghi** (410 dòng): `experts/P4/cache/thay_nguoi_nghe_may/ap_dung_ban_ghi.tsv`. Mỗi dòng gộp:
- phán xét phổ của Claude (`kiem_pho*`, `kiem_tong.tsv`);
- cờ cũ của kiểm máy / phổ;
- số cửa sổ vượt ngưỡng của từng bộ đo;
- điểm audio-LLM ở chỗ sửa so với chỗ ngẫu nhiên.

**Vì sao 0 cờ:** câu duy nhất đủ tin là nhạc nền tiếng Anh, và không nguồn tiếng Anh nào có ≥ 2 cửa sổ nhạc.
- 8 nguồn tiếng Anh có đúng 1 cửa sổ vượt ngưỡng. Trong đó có 1 nguồn nhạc trộn có chủ đích của `p4_sau_sua` và 1 nguồn vỗ tay FOSDEM đã có cờ phổ.
- Các bộ tiếng Việt không có câu nào đủ tin, nên không có cờ.

**So với cờ cũ:**
- Cờ cũ `nghi_nhac_nen_pho` / `nghi_nhac_nen_ast` của `p4_cao_vi_dai` (Claude nhìn phổ / AST ngưỡng 0,1 chưa hiệu chỉnh) gần như không vượt ngưỡng vi 0,652: 0–1 cửa sổ / nguồn. Ngưỡng vi bị đẩy lên cao chính vì âm tính tiếng Việt có nhạc (mục 3 (*)).
- **Không gỡ cờ cũ nào.** Nghe máy chỉ được thêm cờ, không được bác cờ của cách khác.

### 4.2 Gộp với kiểm máy và phổ
- Phổ (Claude): 115 bản ghi trong danh sách có phán xét (đúng 84, nghi 28, sai 3). Các phán xét này giữ nguyên, chỉ được gộp vào bảng.
- Câu «nghi» vì nhạc / nhiều người của tiếng Việt không kiểm lại được bằng máy (vi chỉ ở mức chỉ báo).

### 4.3 Vết cắt bằng detector P4 (chỉ đạo (c)): **chưa có điểm, không gắn cờ**
- **Trên natvi / naten, đo được và đáng tin.** Bản H6I8_DAYDU, OOF, thước cuối ở ngân sách 0,5 %/kênh (`experts/P4/dem/N1113_H6I8_DAYDU.md`):
  - 7a F1 ghép: vi 0,786, en 0,859;
  - 7b F1 xoá: vi 0,426, en 0,509.

  Tức là phát hiện ghép tốt, xoá còn yếu.
- **Không có điểm OOF / điểm khung nào trên đĩa** cho các bộ trong danh sách nghe (`experts/P4/oof/` không có `*_p4_cao_*`, `*_p4_haikenh*` …). Lý do:
  - `cham_bo_moi` / `trich_khung` của agent chính chưa chạy cho các bộ này;
  - các bộ cào tiếng Việt lại **nằm trong tập học** của X1 / Zipformer (`x1c.py`: fold −1), nên điểm trên chúng không phải OOF.
- Gói chấm tệp đơn `h6i8_v1/score.py` đang tạm dừng, chưa qua cổng kiểm khớp (`lanes/P4/dong_goi_1115/BAO_DONG_GOI.md`), nên tôi không dùng.
- Bộ lọc vết cắt (cùng loại bộ lọc đã dùng chọn nguồn sạch) **không thấy** chỗ sửa: AUC 0,50–0,52. Đây là điều dự kiến, vì bộ sinh nối ở khe lặng có fade, còn nguồn đã được chọn để không có sự kiện.
- **Đề xuất:** khi agent chính chạy `cham_bo_moi` cho các bộ này với người nói ngoài fold học, đọc điểm tại mốc. Ngưỡng chọn theo ngân sách natvi / naten.

## 5. Ba câu hỏi riêng

### 5.1 Đánh giá chung: thay được gì của nghe tay

| việc của người nghe | thay bằng máy? |
|---|---|
| nhạc nền | **được với tiếng Anh**; tiếng Việt chưa hiệu chỉnh được (thiếu âm tính sạch) |
| nhiều người nói | chỉ báo (WavLM-SV en 0,915 nhưng đặc hiệu 0,76) |
| giọng máy cả tệp | chỉ báo (0,81–0,98 tuỳ máy TTS) |
| đoạn TTS chèn trong lời thật | **không** (0,54–0,61) |
| chỗ sửa có lộ / mốc có đúng | **không** bằng LLM / bộ lọc; mốc đã kiểm bằng mã từ trước (`kiem_sua`: ncc / trùng mẫu 100 %) |
| câu sau sửa còn nghĩa | **không** (0,46–0,63) |

### 5.2 Luận Sách (8 bản ghi, `p4_cao_vi_dai`, 2 nguồn `3W3jnc7FqwM`, `e4Ax19pbGxU`)

| bộ đo (xếp) | Luận Sách | 40 kênh tiếng Việt khác |
|---|---|---|
| XLS-R chống giả mạo (chỉ báo, vi) | **35 / 35 cửa sổ** vượt ngưỡng đặc hiệu 95 % (0,141); trung bình p(fake) **0,81 / 0,86** | trung vị 0,08; 38 / 40 kênh thấp hơn |
| audio-LLM giọng máy (không dùng, vi) | 5 / 14 và 8 / 21 cửa sổ; bách phân vị 80 / 88 | — |
| AST nhạc | 0 / 35 | — |
| WavLM 2 người | 0 / 35 (một giọng, đều) | — |

- **Kết luận: bằng chứng nghiêng về «giọng máy hoặc hậu kỳ rất nặng», nhưng chưa đủ để kết luận.** Lý do:
  - câu này chỉ ở mức «chỉ báo» (cận dưới AUC vi 0,765);
  - hai kênh tiếng Việt khác cũng có p(fake) ≈ 0,88: `yt_pCb6ucnYrxM`, `yt_OUqFc1PbHbM`, kênh sau đã có cờ ECAPA;
  - `app_zoom` (cổng ồn ứng dụng) bị xếp «giả» ở 16,7 % cửa sổ, so với 4 % ở FOSDEM. Tức là bộ chống giả mạo **phản ứng cả với xử lý tín hiệu**. Luận Sách có lặng số 0 và nén phẳng (thẻ bộ).
- **Đề xuất: giữ nguyên `tam_loai = nghi_giong_may_chua_nghe`.** Không học, không tính vào ô. Không cần người nghe nữa nếu chấp nhận bỏ 8 bản ghi này: bỏ chúng không làm ô nào thiếu (thẻ bộ: mọi ô ≥ 5 phút vẫn ĐẠT).
- Hai kênh `pCb6ucnYrxM`, `OUqFc1PbHbM` nên được agent cào xem lại (chỉ báo, chưa gắn cờ).

### 5.3 `app_zoom` (`p4_cao_en_dai_d5`, 45 nguồn, 315 bản ghi, `tam_loai = chua_nghe_cong_on`)

Đo thêm (`so0_zoom.py`, `ap_dung.py`):
- **Chuỗi số 0 (≥ 5 ms) so với mốc từ ASR:**
  - 3 290 chuỗi trên 43 tệp thật, chỉ **36 (1,1 %) rơi vào trong một từ**, ở 10 tệp. Mốc từ whisper lệch vài chục ms, nên chừng này hợp với **cổng ồn của ứng dụng** (chỉ tắt tiếng ở khe nghỉ), không giống vết cắt giữa lời;
  - 45 tệp FOSDEM đối chứng: 0 chuỗi số 0.
- **Nhạc (AST, đủ tin):** 1 / 258 cửa sổ, so với đối chứng 3 / 278. 0 nguồn có cờ.
- **2 người (WavLM, chỉ báo):** 19 / 258 cửa sổ, 4 nguồn ≥ 2. Đối chứng 27 / 278, 8 nguồn. Không khác đối chứng.
- **Giọng máy (XLS-R, chỉ báo):** 43 / 258 cửa sổ, 10 nguồn ≥ 2. Đối chứng 11 / 278, 2 nguồn. Cao hơn, nhiều khả năng do cổng ồn / khử ồn của ứng dụng (xem 5.2).
- **audio-LLM «có vết cắt»:** điểm TB ở cửa sổ quanh chuỗi số 0 −0,95, ở cửa sổ ngẫu nhiên −1,00. Không khác nhau, mà câu này cũng không dùng được.

**Đề xuất: không bỏ hẳn, cũng không nhận cả.**
- **Nhận 23 nguồn** qua mọi phép đo (không số 0 trong từ; < 2 cửa sổ nhạc / 2 người / giọng máy) làm ô riêng: «01 kênh ứng dụng, có khả năng», `kenh = app_zoom`. Đổi `tam_loai` thành không cờ, hoặc giữ cờ riêng `kenh_app_zoom` nếu muốn tách khỏi tập học:
  `BkObqn-ViUs, JrGjZ8ncZJE, 5mVZEeReUCI, Bd_nHhPJUvc, 0d5vt7viNgs, DzZNYUzbfQs, _5mCHFPrC3I, DUCyYAYVCNM, 8vd_EfK_H3Q, V67wTksIpVM, IqxJdG5wRFc, 3JIT-2lYbQc, HCSM-3HXRt8, TsVM97Ut2KQ, 5B9CGMSWOek, F4YCQ5xIMJc, KZv1ZFD30Ew, 21QHOW_zhb8, VJ1aTBFgwdU, _BmLwfKTLl8, cgxz7fvicRo, xcMY8Rq2LHE, uhWQf_GI0Ys` (tiền tố `yt_`, hậu tố `_l00`). Tệp `kFpqL9placI` trong `nghe_ds_d5` cũng qua.
- **Giữ cờ 20 nguồn:** 10 có số 0 trong từ, 10 có ≥ 2 cửa sổ «giả», 4 có ≥ 2 cửa sổ hai người (một nguồn có thể dính nhiều lý do). Thêm `Oji880Wa3BI` (4 / 5 «giả»). Danh sách và lý do: `experts/P4/cache/thay_nguoi_nghe_may/ap_dung.json` và `so0_zoom.json`.
- **Rủi ro còn lại:** máy không phân biệt được «cổng ồn» với «cắt ở khe lặng» (câu vết cắt không dùng được). Tệp có cổng ồn sẽ làm detector P4 dễ vu oan. Nên đo vu oan riêng trên ô này trước khi cho học.
- **Không đổi cờ trong manifest:** quyết định 2 của BRIEF dành cho Long.

## 6. Thẻ bộ

Đã thêm mục «Nghe máy — không phải tai người» (bảng độ tin + số nguồn đã nghe + số cờ) vào README của 13 bộ:
- `p4_cao_vi_dai`, `p4_cao_en_dai`, `p4_cao_en_dai_d5`;
- `p4_cao_vi_hoithoai`, `_ngoaile`, `_dz`, `_ngoaile_dz`;
- `p4_haikenh`, `p4_haimicro_vi_mophong`, `p4_sau_sua`, `p4_trung_loi`, `p4_vitri_gan`, `p4_suatay_mp`.

Hai bộ `_dz` chưa có README, nên tôi tạo README chỉ có mục này kèm dòng ghi chú (agent tạo bộ viết phần chính). **Không manifest nào bị sửa** (0 cờ), nên không cần chạy lại `kiem_bo` / `lockbox`.

## 7. Chỗ yếu, ghi rõ

- **Không thay được tai người ở câu chính:** chỗ sửa có lộ không, mốc có nghe đúng chỗ không. Mốc vẫn chỉ được kiểm bằng mã (khớp mẫu / ncc).
- **Hiệu chỉnh khác miền:** cửa sổ ngắn natvi / naten, nhạc MUSAN trộn số, TTS chung. Riêng bộ D cùng miền tệp dài, nhưng chỉ có 43 người vi.
- **K (2 người) là nối nhân tạo:** đổi kênh ghi có thể giúp bộ đo, nên AUC có thể lạc quan so với hội thoại thật.
- **Âm tính tiếng Việt «sạch» có nhạc thật**, làm hỏng hiệu chỉnh nhạc vi (mục 3).
- **KTC của TTS chung:** Kokoro chỉ có 8 giọng (cụm), MMS-vie 1 giọng (tính theo tệp), nên KTC lạc quan.
- **Bộ chống giả mạo phản ứng với hậu kỳ** (cổng ồn / nén). Không dùng nó để kết luận một mình.
- **Audio-LLM dùng giấy phép nghiên cứu.** Chỉ thử một mô hình (3B). Qwen2.5-Omni-7B (Apache-2.0) chưa thử, vì cần ~6 GB VRAM ở nf4.
- **Cờ cũ dễ bị ghi đè:** `p4_cao_vi_dai` dùng `gan_co.py` ghi đè `tam_loai`. Nếu sau này có cờ `nghe_may:` thì chạy lại `gan_co.py` sẽ xoá mất. Hiện chưa có cờ nào nên chưa ảnh hưởng.

## 8. Tệp

- **Mã** (`experts/P4/thay_nguoi/nghe_may/`):
  - `dung_bo.py`: cửa sổ + nhãn;
  - `sinh_tts.py`: TTS chung;
  - `nghe.py`: audio-LLM;
  - `chuyen_gia.py`: AST / chống giả mạo / WavLM-SV;
  - `loc_cat.py`: bộ lọc vết cắt;
  - `so0_zoom.py`: chuỗi số 0 `app_zoom`;
  - `cham.py`: hiệu chỉnh, có tự kiểm;
  - `ap_dung.py`: áp dụng, bảng, thẻ bộ.
- **Kết quả** (`experts/P4/cache/thay_nguoi_nghe_may/`):
  - `muc.jsonl`, `cua_so/`;
  - `tra_loi.jsonl` (11 164 câu LLM), `chuyen_gia.jsonl`, `loc_cat.jsonl`;
  - `cham.json` / `cham.md`;
  - `ap_dung.json`, `ap_dung_ban_ghi.tsv`, `so0_zoom.json`.
- **Job:**
  - `experts/P4/dem/hang/xong/15_nghe_may_thu*.job`, `16_nghe_may_chay.job`, `17_nghe_may_ast.job`;
  - log ở `experts/P4/dem/hang/log/`.
- **Mô hình / venv:** `VoiceAudit_dl/models_ngoai/nghe_may/`. Nhạc MUSAN: `musan/musan/music/fma/`, 76 tệp, CC theo từng bài, chỉ dùng đo.
