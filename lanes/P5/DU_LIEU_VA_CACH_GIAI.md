# P5 — Dữ liệu và cách giải (cập nhật 12/12/2026)

P5 phát hiện **giọng do máy tạo** (TTS / nhân bản giọng), dù chỉ chèn hay thay một đoạn hoặc làm cả tệp, với nhãn `03_chen_giong_may`. Kênh không được gọi nhầm lời thật là máy. Tài liệu này trả lời ba câu hỏi:
1. Dữ liệu đánh giá lấy từ đâu, nhãn từ đâu.
2. Gán nhãn và dựng dữ liệu thế nào, theo chỉ số nào.
3. Cách giải sơ bộ.

Số liệu mới nhất ở [`BAO_CAO_1212.md`](BAO_CAO_1212.md).

---

## 1. Dữ liệu đánh giá: lấy từ đâu

| Tập | Ai làm | Dùng để | Nhãn từ đâu |
|---|---|---|---|
| **natvi / naten** | P0 (gói chung) | **Thước chính:** mọi số Req trong báo cáo | P0 dựng bằng thao tác có kiểm soát trên bản ghi thật, nên vị trí và loại sửa biết chính xác. P5 không sửa nhãn. Từ 04/12 bỏ nguồn VSS khỏi thước. |
| **Bộ P5 phần đã học** | P5 tự sinh (mục 2) | **Chọn phương án:** so cấu hình, trộn, ngưỡng | Nhãn theo cách dựng (mục 3) |
| **Bộ P5 phần chưa thấy** | P5 tự sinh, nhưng công cụ không bao giờ dùng khi học | Đo **công cụ chưa thấy** (tụt ≤ 10 điểm) | Như trên. Công cụ: `vieneu`, `styletts2` (P0 để dành) và `kokoro` (P5 tự giữ kín) |
| **Tệp thật của P5** | P5 lấy từ kho mở | Đo vu oan ngoài natvi | Bản ghi gốc của kho nghiên cứu, nhãn 01 |

**Cách chấm:**
- Mọi số là **OOF 5 fold theo người nói**: fold = `crc32(person) % 5`, khớp với thước `ghep_thu`. Một người không bao giờ vừa ở tập học vừa ở tập chấm.
- Ngưỡng đặt ở **ngân sách vu oan 0,25 % mỗi kênh**, tính trên tệp thật của các fold khác: `ghep_thu --f03 0.005 --freg 0.005 --fh 0.0025 --ftts 0.0025`.

**Kỷ luật chọn:**
- natvi chỉ để báo cáo. Phương án được chọn theo bộ P5 và phép giấu từng họ công cụ.
- Có một ngoại lệ đã ghi rõ: đầu cả tệp của bản chính được chọn theo natvi (`BAO_CAO_1212` mục 3).
- Đã soát và lọc rò dữ liệu: trùng người, fold sai, công cụ cùng họ (xem `BAO_CAO_0112` mục 2).

---

## 2. Nguồn dữ liệu

### 2.1 Bản ghi thật (chỉ kho nghiên cứu công khai)

| Nguồn | Ngôn ngữ | Dùng làm |
|---|---|---|
| VIVOS (đọc, phòng thu) | vi | Nền ghép, âm bản, người bị nhái giọng |
| VoxVietnam (`vox`, YouTube) | vi | Nền ghép ngoài đời, người bị nhái giọng |
| LibriSpeech test-clean (đọc sách) | en | Âm bản, nền ghép |
| VoxPopuli (`voxp`, phát biểu nghị viện) | en | Nền ghép, người bị nhái giọng |
| AMI (họp), EdAcc (hội thoại, nhiều giọng) | en | Nền ghép ngoài đời, âm bản tệp dài |
| MUSAN | — | Tiếng ồn tăng cường |

**Luật nhái giọng** (`lanes/P5/CLAUDE.md` §6):
- Chỉ nhái người trong kho nghiên cứu.
- Không Vietnam-Celeb, không VSS / VSASV / viVoice, không người trong dữ liệu cào.
- Mẫu giọng lấy từ bản ghi **khác** của cùng người, không bao giờ từ chính tệp nền.
- Mỗi người ≤ 6 % số tệp của một bộ.

### 2.2 Công cụ sinh giọng máy (`v6/tts_multi/engines.json`)

| Vai trò | vi | en |
|---|---|---|
| **Học** | viXTTS, F5-vi, ViZipVoice, MMS-vie, VietTTS (CosyVoice), Qwen3-TTS | XTTS-v2, F5-en, ZipVoice-distill, Spark-TTS, Qwen3-TTS, MMS-eng |
| **Để dành (P0)**, không bao giờ dùng để học | VieNeu | VieNeu, StyleTTS2 |
| **P5 giữ kín**, chỉ dùng để chấm | — | Kokoro (cùng kiến trúc StyleTTS2) |

- Ngoài ra còn bộ "tái tổng hợp qua vocoder / codec": HiFi-GAN, BigVGAN, Mimi, SNAC, WavTokenizer, BigCodec, Qwen 12 Hz. Bộ này chỉ dùng làm tăng cường nội bộ.
- Không dùng codec cùng họ với công cụ để dành (SpeechTokenizer, NeuCodec, DAC, EnCodec trong bản chấm).
- `lockbox check` chặn các mục trong **tập khoá** khỏi dữ liệu học: công cụ để dành, kênh cào có `crc32 % 5 == 0`, người mới.

### 2.3 Dữ liệu cào (YouTube, chỉ giấy phép CC)

- **Mục đích:** có một tập chấm **công cụ thương mại chưa thấy** như FPT.AI, Vbee, Zalo AI, Viettel AI, CapCut, ElevenLabs, Google.
- **Script:** `experts/P5/du_lieu/cao_giong_may.py`.
- **Quy trình:**
  1. `tim`: tìm theo truy vấn kiểu "giọng đọc AI…", lọc giấy phép CC.
  2. `meta`: lọc giấy phép, độ dài, kênh không chuyên, chủ đề; bỏ tôn giáo và trẻ em.
  3. `tai`: tải về, cắt đoạn 16 kHz.
- **Hiện có:** khoảng 1 900 đoạn (vi 1 175, en 737). Bảng nghe kiểm có 134 dòng (vi 54, en 80).
- **Trạng thái: chưa dùng ở đâu.** Bản cào chỉ là "có khả năng là giọng máy". Mỗi kênh phải được **người nghe kiểm** (bảng `nghe_kiem_<vi|en>.csv`) mới được vào manifest, và bảng này chưa ai điền.
- Không dùng làm mẫu giọng, không phát tán.

---

## 3. Quy trình gán nhãn và dựng một bộ giọng máy

Nhãn **không gán tay**. Mọi tệp sửa do P5 dựng nên biết chính xác loại sửa, vị trí (giây), công cụ, vai trò và người bị nhái. Rủi ro nằm ở chỗ tệp sinh ra có thật đúng như nhãn nói hay không, nên mỗi bước đều có **cổng kiểm**.

```
B1 kế hoạch   v6/tts_multi/plan.py   chọn tệp nền + người bị nhái + mẫu giọng (bản ghi khác) + lời mới; chia đều
              theo công cụ × mức che giấu (vung / trung_binh / ky) × thao tác × fold người.
              Thao tác: may_thay (thay 1–12 từ) · may_chen (chèn 1–8 từ) · may_ca_file (đọc lại cả tệp). Đoạn ≤ 5 s, cách mép ≥ 0,5 s.
              Mốc từ của tệp nền: ASR + dóng hàng cưỡng bức; chỉ cắt ở vùng từ "tin được"
              (tu_tin.py: nhiều ASR ra giống hệt; en dùng lời chuẩn của kho, en_gold.py).
B2 sinh + QA  run_engine.py sinh 3 ứng viên / mục → qa.py chấm từng ứng viên; mục phải qua MỌI cổng:
              G1 đọc đúng   ASR → CER so với lời dự định (vi ≤ 0,15 · en ≤ 0,10; đoạn dài 0,20 / 0,15)
              G2 giống người   cosine resemblyzer với ≤ 6 bản ghi thật khác của chính người đó (z ≥ −1,5)
              G3 chất lượng  DNSMOS P.835, không cắt đỉnh, không lặng > 0,7 s
              G4 ngữ điệu    tốc độ âm tiết, F0, khoảng lặng so với chính người đó; tỉ lệ thời lượng trong [0,6; 1,67]
              Chọn ứng viên có điểm tổng (Borda) tốt nhất. QA dùng mô hình độc lập với bộ đo của P5.
B3 ghép       splice.py ghép vào bản ghi thật theo 3 mức che giấu:
              vung (cắt cứng) · trung_binh (khớp mức âm + làm mượt) · ky (khớp phổ LTAS, băng thông, vang RT60,
              room tone, nối equal-power, có thể mã hoá lại cả tệp aac / mp3 / opus).
              Ngoài vùng sửa, tệp trùng từng mẫu với bản gốc.
B4 đóng bộ    manifest theo định dạng chung (lanes/DU_LIEU.md mục 2–3): level2, edits[{op, kind, start, end,
              engine, role, ref_person, tier, qa…}] → `python -m v6.data.kiem_bo <manifest> --moi` phải ĐẠT
              + `python -m v6.data.lockbox check`.
```

- **Âm bản** (nhãn khác 03 máy): **song sinh**, giữ cùng tệp nền, cùng chỗ cắt, cùng cách che giấu, chỉ thay đoạn máy bằng **giọng thật** của chính người đó. Mô hình buộc phải phân biệt bằng chất giọng máy, không thể dựa vào dấu vết ghép.
- **Đặc trưng** (`trich_l4.py`, `trich_l12.py`, `trich_whisper.py`), mỗi khung 20 ms:
  - Gustking XLS-R lớp 4 và lớp 12 PCA64: dùng chung với hệ thống;
  - whisper-base lớp 6: riêng của P5.

---

## 4. Dựng dữ liệu theo chỉ số: mỗi bộ trả lời một lỗ hổng đo được

Mỗi bộ chỉ được làm khi một chỉ số trên bộ P5 hoặc natvi chỉ ra lỗ hổng. Hiệu quả cũng đo lại bằng chính chỉ số đó.

| Bộ | Số mục | Chỉ số / lỗ hổng nhắm tới | Cách dựng |
|---|---|---|---|
| `ttsmulti_vi/en`, `p5tts2_*`, `p5tts3_*`, `p5tts4_en` | 469 / 425 / 290 / 346 / 84 | 8a, 8b, công cụ chưa thấy: cần ≥ 2 công cụ, nhiều họ (khớp dòng, LM-codec, VITS) | B1–B4 đầy đủ, nhiều công cụ |
| `p5_vivos_that`, `p5_libri_that` | 1 363 / 2 620 | **Req 4 / vu oan:** nền ghép là VIVOS / LibriSpeech nhưng natvi không có tệp thật nguồn này, mô hình học lối tắt "giọng đọc sạch = máy" | Tệp thật nguyên bản làm âm bản |
| `p5_ghep_that_doi`, `p5_ghep_that` | 431 / 558 | **Req 6** (ghép thật không bị gọi máy): dòng máy sai nằm đúng chỗ sửa của tệp ghép thật | Song sinh giọng thật của từng đoạn máy |
| `p5_xu_ly` | 3 225 | Điều kiện ngoài đời: mã hoá, ứng dụng nhắn tin, ghi lại; chặn lối tắt "đã qua xử lý = máy" | Cùng biến thể kênh cho cả tệp máy lẫn tệp thật |
| `p5_sua02`, `p5_sua02b` | 999 / 921 | Vu oan trên tệp **đổi giọng / khử ồn** (nhãn 02 của P3/P4) và tệp xoá lời | Sửa tín hiệu trên lời thật: đổi cao độ 5 thuật toán, khử ồn, cắt lời |
| `vcmulti` | 220 | **Ô đổi giọng AI ≥ 0,71:** VC là 02, không phải máy | SeedVC / FreeVC / OpenVoice. P5 giữ hạ tầng sinh, P3 dùng |
| `p5_codec_doan`, `p5_voc_doan` | 3 000 / 2 376 | **Công cụ chưa thấy:** máy đời mới dùng codec / vocoder, cần dấu hiệu chung chứ không phải vân tay của một công cụ | Đoạn lời thật tái tổng hợp qua codec / vocoder (tăng cường nội bộ) |
| `p5_tts_truot` | 1 248 | Bắt đoạn của công cụ codec đã học chỉ ≈ 0,55; dữ liệu học quá ít | Mục TTS đã sinh nhưng **trượt cổng QA**. Vẫn là giọng máy thật, ghép bằng đúng mã B3 |
| `p5_may_dai` | 435 | **Req 10 / 11:** đoạn máy natvi dài TB 2,3 s, có ngắt nghỉ; đoạn của bộ P5 chỉ ≈ 1 s | Cắt khúc dài 1,6–4,6 s từ tệp máy cả tệp của cùng người, ghép đúng chỗ cũ |
| `p5_may_hoang` + `p5_ghep_hoang` | 796 + 796 | **Nền ngoài đời:** tỉ lệ bắt đoạn phụ thuộc nền (vi: nền VIVOS 0,93, nền vox 0,48; en: voxp 0,83, edacc 0,47) | Đoạn máy trên nền vox / ami / edacc, kèm song sinh giọng thật |
| `p5_ami_hop` | 335 | Vu oan trên tệp **dài, nhiều người** | Cửa sổ họp AMI 20 s – 10 phút. Chỉ dùng để kiểm, không học |

---

## 5. Cách giải sơ bộ

```
âm thanh ─► đặc trưng khung 20 ms (đóng băng): Gustking XLS-R L4 + L12-PCA64 (dùng chung) + whisper-base L6 (riêng P5)
         ─► TCN nhỏ (experts/P5/e6_l4/train_tcn.py) → xác suất "máy" mỗi khung
         ─► trung bình 21 lượt học (khác tổ hợp đặc trưng / dữ liệu thêm / máy học)   [tron_nhieu.py]
         ─► làm mượt 25 khung (0,5 s)                                                [e3_moi/lam_muot.py]
         ─► cột giong_may (đoạn)  +  tts_file = q90 điểm cả tệp (đầu cả tệp)          → nộp theo hợp đồng H3
         ─► P0 đặt ngưỡng ở 0,25 % vu oan, cắt vùng vượt ngưỡng thành dòng 03_chen_giong_may
```

- **Vì sao đặc trưng đóng băng + TCN nhỏ:**
  - Ngân sách thời gian chạy của lane là RTF 0,06. Gustking dùng chung với hệ thống; phần riêng của P5 chỉ có whisper-base, RTF CPU ≈ 0,049.
  - Dữ liệu ít, nên tinh chỉnh cả mô hình nền dễ học thuộc công cụ.
- **Vì sao trộn nhiều lượt:**
  - Lượt đơn dao động rất mạnh: cùng cấu hình, Req 10 có thể là 0,61 hoặc 0,77.
  - Báo nhầm trên tệp thật của từng lượt gần như ngẫu nhiên; lấy trung bình thì triệt tiêu, nên 8a tăng từ 0,6–0,8 (lượt đơn) lên 0,88.
  - Thêm lượt đến khoảng 21 thì bão hoà; thêm nữa thì 8a giảm.
- **Những gì giúp nhiều nhất:**
  - Dữ liệu codec (Qwen3-TTS, `p5_codec_doan`) cho công cụ chưa thấy.
  - Âm bản song sinh và tệp thật VIVOS / LibriSpeech cho vu oan và Req 6.
  - Tăng trọng số khung thật đã bị sửa.
  - Đoạn máy dài cho Req 10 / 11.
- **Chống học lối tắt:**
  - Mọi biến đổi đều áp cho cả hai lớp: xử lý kênh, codec, mức che giấu.
  - Âm bản song sinh giữ cùng nền và cùng chỗ cắt.
  - Mỗi họ công cụ được giấu lần lượt để đo khái quát (`lofo_cham.py`).

**Còn hở** (chi tiết `BAO_CAO_1212` mục 4–5):
- **Req 10 (24/31):** lỗi do mép đoạn của TCN cụt hoặc gãy.
- **Req 4:** vài tệp thật nguồn celeb bị mọi mô hình chấm là máy.
- **kokoro / vieneu tiếng Anh:** tụt 12–13 điểm.

---

## 6. Dựng lại

| Việc | Lệnh |
|---|---|
| Sinh một bộ TTS | `python -m v6.tts_multi.plan --set <bộ>` → `run_engine` → `python -m v6.tts_multi.qa --set <bộ>` → `python -m v6.tts_multi.splice --set <bộ>` |
| Bộ riêng của P5 | `experts/P5/du_lieu/<tên>.py` (đầu mỗi tệp ghi lý do và cách chạy) |
| Kiểm bộ | `python -m v6.data.kiem_bo <manifest> --moi` · `python -m v6.data.lockbox check <manifest>` |
| Học một lượt | `experts/P5/e6_l4/train_tcn.py` (biến môi trường `P5_E6_*`, `P5_T_*`; lưu trọng số từng fold) |
| Trộn và đánh giá | `experts/P5/e6_l4/danh_gia.sh <tên> <oof…>` · ghép đầu cả tệp: `experts/P5/tron/dau_rieng.sh` |
| Chấm theo thước | `experts/P5/tron/cham_t4.sh <tên>` · Req 4: `phan_tich/req4_chi_tiet.py` · Req 10: `phan_tich/req10_tung_doan.py` · công cụ chưa thấy: `phan_tich/cong_cu_chua_thay.py` |

Âm thanh, đặc trưng, OOF và trọng số không có trong git; chúng nằm ở máy nhóm và Kaggle.
