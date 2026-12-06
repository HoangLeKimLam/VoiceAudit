# Bối cảnh P1 VoiceAudit để làm tiếp sau khi tải lại (03/12/2026)

**Ai đọc:** Huấn, nhóm trưởng hoặc phiên Claude mới trên máy khác / server, sau khi tải mã và dữ liệu về.
**Đọc tệp này trước**, rồi mới đọc các tệp nó chỉ tới. Mọi số ở đây lấy từ báo cáo trong git và nhật ký trên máy P1.

## 1. Lấy mã và dữ liệu

**Mã:** repo `HoangLeKimLam/VoiceAudit`, nhánh **`lane/p1`**, commit `3e48335` trở đi.
- Nhánh `lane/p1-bao-cao-2611` đã gộp vào `lane/p1` (fast-forward) và xoá ngày 03/12.

**Dữ liệu:** Google Drive của Huấn, thư mục `VoiceAudit_P1_du_lieu_0312/`.
- `du_lieu/<bộ>.tar`: 20 bộ, mỗi bộ một tệp, khoảng 16,6 GB, 18 963 wav.
- `du_lieu/SHA256SUMS.txt`: mã băm để kiểm.
- `mo_hinh/cond_rt60.joblib` (1 748 043 B, sha256 `8c5d6990…eeefde`): bộ ước vang hàng 21 mà `vaudit/cond.py` đọc. Chép vào `vaudit/cond_rt60.joblib`. Học bằng scikit-learn 1.9.1, nên dùng đúng bản này để nạp.
- `BOI_CANH_P1_0312.md`: tệp này (bản trong git ở `lanes/P1/`).

Giải nén tại **gốc repo**; tar đã chứa sẵn đường dẫn `data_labels/v6/<bộ>/…`:

```bash
rclone copy gdrive:VoiceAudit_P1_du_lieu_0312/du_lieu ./_tai_ve   # hoặc tải bằng link chia sẻ
cd _tai_ve && sha256sum -c SHA256SUMS.txt && cd ..
for f in _tai_ve/*.tar; do tar -xf "$f"; done                      # tạo data_labels/v6/<bộ>/
```

**Không có trong gói:**

| phần | ở đâu | ghi chú |
|---|---|---|
| natvi / naten (dữ liệu của P0) | gói `du_lieu_P1.tar` của nhóm, server có bản đủ | e2e cần `data_labels/v6/natvi`, `naten` |
| `_quarantine/` (kể cả `p1_tunhien_v1/_quarantine`, 442 wav) | chỉ trên máy P1 | tệp đã gỡ có lý do, `LY_DO.jsonl` |
| nguồn thô: `F:\VoiceAudit_data` (p1_scrape 60,5 GB, p1_raw 51,1 GB), `F:\p1_nguon_v5` (FSD50K, BUT ReverbDB 20,4 GB) | chỉ trên máy P1 | chỉ cần khi dựng lại bộ |
| mô hình | tải lại, xem mục 4 | |
| nhật ký chi tiết `lanes/P1/NHAT_KY/NHAT_KY_P1.md` | chỉ trên máy P1 (loại khỏi git) | mục mới nhất 2.123 |
| tệp luật `P1_QUY_TRINH.md` | thư mục làm việc của Claude trên máy P1 | tóm ở mục 6 |

## 2. 20 bộ dữ liệu trong gói

Quy ước chung:
- Chia theo người nói / kênh: `fold = crc32(base) % 5`. Fold 0–2 là dev (để chọn), fold 3–4 là test (chỉ để báo, mở một lần).
- Ghi âm thật cào về chỉ mang nhãn «01 có khả năng»; nhãn các bộ dựng đến từ tham số dựng.
- Mỗi bộ có `README.md` (nguồn, giấy phép, cách dựng), `cases.json` (đáp án `mong_doi`), `manifest.json` và thường có `provenance.jsonl`.

| bộ | cỡ | wav | vai trò | trạng thái |
|---|---|---|---|---|
| `k1axes` | 4,9 GB | 4 012 | T1.x các trục K1. Gồm `p1_v1` (T1.x của P1, 24 gốc thật, 2,9 GB), `p1_b4chon_v1` (chọn hàng dải tần), cùng `v2`, `robust`, `events_real`, `lang_real` và tệp gốc thư mục (bản T1 của nhóm, dựng từ natvi / naten) | `p1_v1` **đã mở**, số trên đó là lạc quan |
| `p1_tunhien_v1` | 3,0 GB | 1 415 | ghi âm thật YouTube CC BY, kênh không chuyên; đo chặn oan K1 trên dev | dev fold 0–2 đã dùng nhiều |
| `p1_tunhien_v2` | 0,9 GB | 486 | ghi âm thật mới; nguồn gốc của nhiều bộ dựng sau | |
| `p1_dieukien_v1`, `v2` | 0,3 GB | 912 | FLEURS + MUSAN / DEMAND, bộ điều kiện đầu | cũ |
| `p1_dieukien_v3` (+ `v3thu` 20 tệp) | 1,6 GB | 1 404 | gốc thật + FLEURS + nền có tham số | |
| `p1_dieukien_v4`, `v4b` | 4,3 GB | 8 000 | **bộ huấn luyện** bộ ước SNR / nền / vang (X4, X2-RT60) | train |
| `p1_dieukien_v5` | 0,6 GB | 1 020 | **bộ test** hàng ồn / nền / vang | đã mở |
| `p1_vang_v7` | 0,1 GB | 160 | **bộ test** hàng 21 (RT60, BUT ReverbDB) | đã mở (2.100) |
| `p1_k1bosung_v1` | 93 MB | 168 | kiểm Ngôn ngữ / Nói chồng / Loại âm thanh (nhạc) | |
| `p1_loai_v1` | 134 MB | 225 | chọn hàng 16 (Loại âm thanh) | |
| `p1_kieunoi_en_v1` | 115 MB | 195 | hàng 17 phần tiếng Anh (VocalSet, AVID) | |
| `p1_nguoi_v1` | 92 MB | 156 | chọn hàng 19 (1–6 người nói) | |
| `p1_noichong_v2` | 91 MB | 150 | chọn hàng 20 (nói chồng) | |
| `p1_noichong_v3` | 67 MB | 104 | **bộ test hàng 20, cặp cùng giới** | **chưa mở trước khi gửi.** Ai chạy bộ này thì ghi vào nhật ký; từ đó nó không còn là bộ chưa mở |
| `p1_chon_matTH_v1` | 110 MB | 192 | chọn hàng 12 (mất tín hiệu, có Opus 24k) | |
| `p1_tocdo_v1` | 99 MB | 264 | đo hệ quả hàng 24 (tốc độ phát ± 5 %) | |
| `p1_cachghi_v1` | 37 MB | 100 | đo hệ quả hàng 23 (cách ghi) | |

Ghi chú: «cỡ» là dung lượng thư mục trên máy P1 (của `p1_tunhien_v1` đã trừ `_quarantine`), «wav» không tính tệp mp3 / wma / … của `k1axes`. Kích thước từng tệp tar nằm trong `SHA256SUMS.txt` và trên Drive.

## 3. Trạng thái 24 hàng Constraint: **đạt 18/24** (cập nhật 06/12)

Bảng đầy đủ: `lanes/P1/BANG_24_CONSTRAINT_2811.md` (bảng gốc) và `lanes/P1/BAO_CAO_0112.md` §6.2 (cập nhật mới nhất).

**Thư P0 03/12** (bản trên máy Huấn: `P1_tra_loi_0212.md`) chốt các điểm sau:
- không đổi con số, không thêm tham số / loại cảnh báo, không đổi 04 ↔ cảnh báo, không gộp / tách / chuyển hàng;
- mọi hàng có con số phải đạt cổng HĐ trên bộ chưa mở, không có ngoại lệ;
- dòng giới hạn chỉ dùng cho phần người dùng tự biết của hàng 16, 17;
- thêm ràng buộc Req 15: RTF ≤ 0,6 trên CPU 4 nhân.

- **Đạt (18):** 1–11, 12, 15, 18, 21, 22, 23, 24.
  - 12 (Mất tín hiệu): bộ đo K1 không đổi; chấm theo đáp án P0 (chuỗi số 0 trên tệp nhận được).
    - Trên test chưa mở `p1_chon_matTH_v1` fold 3–4: 145/145, cảnh báo oan 0/207 (06/12).
    - Bộ đó nay đã mở.
  - 15 (Lượng tiếng nói): đạt trên dev sau khi cài `san65` (03/12). Số lạc quan vì T1.x đã mở. Ô tụt: 2 ca chặn oan mới trên natvi (tệp ngắn khoảng 3,6 s). Muốn có số chính thức phải dựng lại ca T1.x hàng 15 thành bộ chưa mở.
  - 21 (Vang RT60): X2-RT60 đã cài vào `vaudit/cond.py`, đạt trên bộ test `p1_vang_v7`.
  - 23, 24: đạt theo cách đếm «khai giới hạn có số đo hệ quả» (Huấn duyệt).
- **Chưa đạt (6):**

| hàng | lý do | chờ |
|---|---|---|
| 13 SNR < 10 dB | ồn ngắt quãng: X4 bắt 15/41; X4 theo cửa sổ còn kém hơn (6/41) | P0 03/12: không đổi hợp đồng, tính SNR cả tệp, phải đạt; cố định số luồng CPU; tìm bộ đo khác |
| 14 Nền ≤ 10 % | chưa có bộ đo ship được | P0 03/12: không gộp, phải đạt; thử HTDemucs; dựng bộ test nền mới |
| 16 Loại âm thanh | podcast / phát thanh / sách nói 0/60 | P0 03/12: podcast chỉ cần dòng giới hạn; cài L16m (nhạc / hát), chặn oan ≤ 2 % |
| 17 Kiểu nói | phần EN đạt; thiếu thì thầm, tiếng Việt, trẻ em | P0 03/12: bỏ trẻ em (dòng giới hạn), không qua cổng; bộ dò EfficientAT + hồi quy logistic; thì thầm / tiếng Việt Huấn tự ghi, chỉ báo số |
| 19 Số người nói | cảnh báo oan ở ca 1 người và ca 4–6 người (tệp ngắn) | P0 03/12: phải đạt; cài SPKgh2 nếu qua tốc độ và chặn oan; 6 tệp cần người nghe |
| 20 Nói chồng | sai ở cặp cùng giới: cảnh báo oan 11/54 khi chồng < 8 % | P0 03/12: không duyệt khai giới hạn, phải đạt cả cặp cùng giới; tìm bộ ước khác |

Phương án hợp đồng từng hàng: `lanes/P1/DE_XUAT_DOI_HOP_DONG_0112.md`.

## 4. Mã và môi trường

**Bản sửa P1 đã cài trong sản phẩm** (xem `git log lane/p1 -- vaudit/`):
- `vaudit/k1.py`:
  - hợp mặt nạ lời với AST khi sắp chặn «quá ít» (23/11);
  - C4 (25/11);
  - F0 = C12 + S1b + B2 + B3 (28/11);
  - B4 dải tần (29/11);
  - lời khai hàng 23 / 24 (01/12);
  - **`san65`** (`union_mask`, 03/12).
- `vaudit/cond.py`: X2-RT60 hàng 21. Đọc `vaudit/cond_rt60.joblib`; tệp này không có trong git (`.gitignore` loại `*.joblib`), lấy từ `mo_hinh/` trên Drive.

**Môi trường (máy P1, Windows):**

| môi trường | dùng cho |
|---|---|
| `.venv` (Python 3.13, numpy 2) | K1, sản phẩm, chấm, dựng bộ. **Không cài pyannote vào đây** |
| `D:\venv_brouhaha` (Python 3.11, torch 2.5.1 cpu, numpy < 2, pyannote.audio 3.3.0, `huggingface_hub < 0.26`) | Brouhaha (đo độc lập M1) trên CPU. Chạy `-I` |
| `D:\venv_gpu` (torch 2.7.1+cu128) | Brouhaha / XLS-R / whisper trên GPU. **Bắt buộc tắt TF32** |
| `D:\venv_k1gpu` (torch 2.11+cu128, gói như `.venv`) | K1 trên GPU khi chấm nhiều cấu hình |
| `D:\venv_pa4` (pyannote.audio 4.1.1) | thử `pyannote/speaker-diarization-community-1` |

**Biến môi trường:**
- `HF_HOME=F:/hf_cache`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PYTHONIOENCODING=utf-8`.
- ffmpeg phải có trong `PATH`.
- Khi chạy e2e thì thêm `HF_HUB_CACHE=F:/hf_cache/hub`, vì `v6.common.setup_env` trỏ về `.hf_cache` của repo (bản thiếu tệp).

**Mô hình:**
- Mô hình ghim của nhóm: `python -m v6.product.tai_mo_hinh`.
- K1 dùng:
  - `nguyenvulebinh/wav2vec2-base-vietnamese-250h` (ASR / CTC; giấy phép CC BY-NC);
  - `MIT/ast-finetuned-audioset-10-10-0.4593`;
  - `openai/whisper-small` (ngôn ngữ);
  - pyannote segmentation 3.0 bản onnx của sherpa-onnx (MIT, `.tmp_research/models/sherpa-onnx-pyannote-segmentation-3-0/`).
- Đo độc lập: `pyannote/brouhaha` (có cổng, tự đồng ý điều khoản; không phân phối lại) và whisper-small.

**Lệnh hay dùng** (chạy từ gốc repo):

```bash
# bài kiểm sản phẩm (dòng 61 lanes/P1/CLAUDE.md)
python -m v6.product.ghep_thu selftest; python -m v6.data.kiem_bo selftest
python -m v6.product.test_pipeline_modes; python -m v6.product.test_ticket     # mốc: 15/15, 39/39
# T1.x P1 với mã hiện tại, tag mới (không ghi đè tag cũ) -> .tmp_v6/results/k1_axes_q3011p1set_<tag>.json
python experts/P1/coverage/uv_3011.py quet p1set k1moi_<ngay>
python experts/P1/coverage/uv_3011.py quet that k1moi_<ngay>                  # p1_tunhien_v1 dev
# e2e natvi / naten (Req 9 / 12 / 14), khoảng 2 giờ CPU
python -m v6.product.e2e_test --n 60 --n-real 60 --tag _p1_<ngay>
# đo độc lập M1 (Brouhaha) / M2 (whisper) cho tệp bị chặn «quá ít»: experts/P1/coverage/do15_doclap_0112.py
```

Mốc mới nhất:
- T1.x: `k1_axes_q3011p1set_k1moi15.json`.
- Tệp thật: `q3011_that_k1moi15.jsonl`.
- e2e: Req 9 14/750, Req 12 492/492, Req 14 911/911 (`e2e_v9F_p1_0212_k1san65`).
- Các tệp kết quả này chỉ có trên máy P1, thư mục `.tmp_v6/results/`.

Thời gian CPU trên máy P1:
- K1 khoảng 6 s mỗi tệp T1.x, đủ 2 856 tệp mất khoảng 3 giờ;
- tệp thật khoảng 3,3 giờ;
- e2e khoảng 1,9 giờ.

## 5. Bước tiếp đang mở

1. Hàng 15: dựng lại ca T1.x hàng 15 thành bộ chưa mở để có số chính thức (sinh dữ liệu, cần Huấn cho).
2. Theo thứ tự thư P0 03/12:
   - 16: hoàn tất L16m (nhạc / hát), chặn oan tệp thật ≤ 2 %;
   - 19: cài SPKgh2 nếu qua tốc độ và chặn oan; người nghe xác nhận 6 tệp nghi sai nhãn;
   - 17: bộ dò kiểu nói EfficientAT + hồi quy logistic, dùng chung gói với L16m;
   - dòng giới hạn hàng 16 / 17: gửi P0 duyệt câu chữ trước khi cài;
   - 13 / 14 / 20: tìm bộ đo khác; với hàng 14 thì đo RTF của HTDemucs và dựng bộ test nền mới.
   - Lưu ý Req 15: e2e 03/12 đo RTF trung vị 0,62 trên máy 16 luồng, đã vượt 0,6.
3. Hàng 17: Huấn tự ghi thì thầm / tiếng Việt theo `KICH_BAN_TU_GHI_KIEU_NOI.md` / `KE_HOACH_0112.md`, chỉ cần báo số.
4. Tải mô hình / dữ liệu lên Hugging Face: Huấn bảo «từ từ làm»; Huấn tự đăng nhập bằng token có quyền ghi.

## 6. Luật bắt buộc (tóm từ `P1_QUY_TRINH.md`; tệp gốc của nhóm vẫn thắng)

- **Nguồn luật:**
  - `lanes/CHUNG.md` §0, `lanes/BAT_DAU.md` mục 6 và 11;
  - `lanes/PHU_DU_LIEU_5_LANE.md` (luật dữ liệu, thắng tài liệu cũ);
  - `lanes/P1/CLAUDE.md` (dòng 61: đổi K1 / K8 / K9 thì kèm bảng T1.x trước / sau, Req 9 natvi / naten không tăng, `test_ticket` + `selftest` + `test_pipeline_modes` đạt).
- **Hàng cứng:** không đổi ngưỡng, chỉ sửa cách đo / cách đếm.
  - Ghi âm thật vi phạm hàng cứng mà một phép đo độc lập (khác phương pháp) xác nhận được thì tính là chặn đúng; không xác nhận được thì tính là chặn oan.
  - Luôn báo cả cách đếm của P1 và cách của nhóm.
- **Bài toán phải giữ:** chặn oan ≤ 2 %; Req 9 ≤ 8 %; Req 12 = Req 14 = 100 %; Req 13 ≥ 70 %. Cổng HĐ: mỗi ô dương ≥ 90 %, Wilson gộp ≥ 80 %, cảnh báo oan ≤ 5 %.
- **Đo không thiên lệch:**
  - chốt luật trước khi mở kết quả;
  - dev fold 0–2, test fold 3–4 chỉ mở một lần, sau khi Huấn duyệt;
  - mọi tỉ lệ báo `k/n` kèm Wilson 95 %;
  - nhãn suy từ tham số dựng phải có ít nhất một phép đo độc lập;
  - cài vào mã thật thì chạy lại và so khớp với mô phỏng.
- **Phải hỏi Huấn trước:**
  - sinh / tải / xoá / chuyển / sửa dữ liệu;
  - đụng tập khoá;
  - việc tốn trên 6 giờ máy;
  - commit / push.
  - **Không bao giờ xoá dữ liệu:** chuyển vào `_quarantine/` và ghi `LY_DO.jsonl`.
- **Dữ liệu cào:**
  - chỉ CC BY / BY-SA / CC0, YouTube kênh không chuyên, tối đa 3 video mỗi kênh;
  - không podcast / phát thanh / sách nói / nhạc / game / lồng tiếng;
  - không tôn giáo, trẻ em, trường phổ thông, kênh trong Phụ lục A;
  - không tạo giọng máy trên giọng cào.
- **Gemini** chỉ «nghe sơ bộ»: phiên mới, nghe mù, có ca đối chứng. Không dùng nhãn mức ồn của Gemini để đếm chặn oan.
- **Kỹ thuật:**
  - sản phẩm chạy CPU offline; GPU chỉ dùng khi đo / huấn luyện, tắt TF32;
  - không vá mã bằng heredoc có `\b`; không chạy `python -`;
  - không sửa script khi nó đang chạy;
  - lệnh kiểm chỉ gồm lệnh đọc;
  - giờ ghi nhật ký lấy từ `date`.
- **Không:**
  - sửa tệp lane khác hay `VoiceAudit_6Muc.html`;
  - lộ token (HF, rclone, Kaggle) hay email;
  - đẩy log ra ngoài máy.
