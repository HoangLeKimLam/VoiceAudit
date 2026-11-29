# P4: brief chung cho 3 agent cào dữ liệu (13/11/2026)

Long (chủ lane P4) đã duyệt việc cào ngày 13/11. Mỗi agent làm **một** ô. Ô lấy từ `lanes/P4/PHU_DU_LIEU_P4_1211.md` §6:

| agent | ô | mục trong §6 |
|---|---|---|
| `cao_en_dai` | tệp dài tiếng Anh: 1–10 phút **và** ≥ 5 phút liền mạch, ≥ 10 kênh / người | A2 en, A3, A4 en |
| `cao_vi_dai` | tệp dài tiếng Việt ≥ 5 phút liền mạch, ≥ 5 kênh / người (cố ≥ 8) | A2 vi, A4 vi |
| `cao_vi_hoithoai` | hội thoại tiếng Việt 2–4 người (podcast, phỏng vấn, tọa đàm không chuyên) | B7 vi |

Đọc trước khi làm:
- `PHU_DU_LIEU_5_LANE.md` (gốc kho): §1.1, §1.3, §1.7, §1.8, §2.2–2.5, §7 (P4), **phụ lục A**;
- `supplement/kenh_tap_cham_long.md`;
- `lanes/P4/PHU_DU_LIEU_P4_1211.md` §6–7;
- `experts/P4/sinh_tep_dai.py`: bộ sinh chỗ sửa trong tệp dài sẵn có. Nó đọc `data/scrape/<nguon>/hosts.jsonl` có mốc từng từ.

## 1. Luật cứng (vi phạm là hỏng việc)

1. **Giấy phép (NỚI 13/11 — xem `lanes/P4/cao_1113/NGOAI_LE_GIAY_PHEP_1311.md`: được lấy cả nguồn KHÔNG CC, dùng nội bộ, đánh dấu `meta.giay_phep_ngoai_le = "P0_1311"`; luật cũ dưới đây chỉ còn áp cho phần ghi là CC):** chỉ CC BY / CC BY-SA / CC0. Kiểm **từng video / tập**, không chỉ kiểm kênh. Ghi link, giấy phép và ngày cào vào `meta`.
2. **YouTube:** chỉ kênh không chuyên. **Không** lấy nội dung tôn giáo, trẻ em, trường phổ thông.
3. **Kênh cấm:** không dùng kênh nào ở phụ lục A (tập chấm `longvi` / `longen`, tập khoá) hay trong `supplement/kenh_tap_cham_long.md`. FOSDEM **2024** và CCC **37c3** bị cấm cả năm hoặc cả sự kiện.
4. **Tập khoá:** mọi manifest phải chạy `python -m v6.data.lockbox check <manifest>` sạch. Không có bản ghi mang `meta.lockbox`.
5. **Kiểm bộ:** `python -m v6.data.kiem_bo <manifest> --moi` phải ra «ĐẠT».
6. **Không nhái giọng**, không TTS, không đổi giọng trên giọng cào.
7. **Không xoá dữ liệu nào**, kể cả tệp mình vừa tải. Tệp bị loại thì ghi vào `loai.tsv` kèm lý do và để nguyên.
8. **Cấm mở, đọc hay phân tích** các đường dẫn sau:
   - `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`;
   - `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`;
   - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
9. **Không sửa** mã của P0 (`v6/`), mã của lane khác, mã P4 có sẵn, hay bất kỳ `.sh` đang chạy. Muốn đổi thì chép sang thư mục của mình rồi sửa bản chép.
10. **Không** `git commit` (Long tự commit), **không** sửa `CONTEXT.md` (agent chính ghi), **không** spawn agent con.
11. **Claude không nghe âm thanh.** Kiểm bản gốc sạch bằng số đo: khoảng lặng số 0, nhảy nền, nhảy mức, click, cắt đỉnh. Chuẩn bị danh sách nghe ≥ 20 tệp để Long nghe tay.

## 2. Tài nguyên (máy dùng chung với hàng đợi P4 đang chạy F1)

- **CPU:**
  - mỗi agent tối đa **1 tiến trình nặng** cùng lúc (yt-dlp / ffmpeg / python), ≤ 150 % CPU;
  - dùng `taskset -c 33-39`, `nice -n 10`, `OMP_NUM_THREADS=1`;
  - ffmpeg `-threads 1`.
- **GPU** (ASR có mốc từ, nhúng giọng):
  - **chỉ** qua hàng đợi chung: tạo tệp `experts/P4/dem/hang/cho/15_cao_<agent>_<viec>.job`;
  - đầu tệp ghi `# ETA: <phút>`, `# GPU: <MiB>` (≤ 4000), có thể thêm `# DEP: <lệnh>`;
  - mẫu: xem `experts/P4/dem/hang/xong/40_cuoi_verify.job`. Job chạy từ gốc kho với `CUDA_VISIBLE_DEVICES` đã đặt sẵn;
  - log ở `experts/P4/dem/hang/log/`;
  - **không** chạy GPU tay ngoài hàng đợi, **không** dùng GPU 1;
  - mỗi agent tối đa **1 job GPU** trong `cho` / `chay` cùng lúc;
  - không sửa và không xoá job của người khác.
- **Đĩa:** mỗi agent ≤ 120 GB (nâng 13/11 theo Long: «cào càng nhiều và càng chất lượng càng tốt» — số đích là mức TỐI THIỂU; ưu tiên thêm kênh / người khác nhau; chất lượng không đổi lấy số lượng; làm theo đợt, đợt đầu phải kiểm xong trọn vẹn rồi mới mở rộng). Chỉ tải audio (`yt-dlp -x`), đổi sang wav 16 kHz mono.
- **Python:** `.venv/bin/python -X utf8 -B`. Thiếu gói thì cài vào thư mục riêng của agent (`pip install --target`), không cài vào `.venv`.
  - `yt-dlp` có ở `~/.local/bin/yt-dlp` (bản 2024.10.22). Nếu bị chặn thì nâng bản vào thư mục riêng.
  - Mốc từ: có thể dùng whisper qua `transformers` (kho đã có whisper-small cho A1). Bộ cào cũ ghi `words` dạng `[từ, start, end]`; xem `data/scrape/hosts_long_vi_p4/hosts.jsonl` và `README.md` cạnh nó.

## 3. Đầu ra mỗi agent

Thư mục riêng (`<agent>` = tên ở bảng trên):
- **Mã:** `experts/P4/cao_1113/<agent>/` (script tải, lọc, ASR, dựng).
- **Âm thanh và host:** `data/scrape/<agent>/` (`raw/`, `wav/`, `hosts.jsonl` cùng định dạng các `hosts_long_*`, `loai.tsv`, `README.md` = thẻ bộ).
- **Manifest bộ sửa:** `data_labels/v6/p4_<agent>/` (`manifest.json` + `README.md` thẻ bộ theo §2.5). Sinh bằng **bản chép** của `sinh_tep_dai.py` nếu cần nới độ dài (bản gốc cắt 31–120 s).
  - Tệp ≥ 5 phút phải có chỗ sửa **cách đầu > 5 phút**.
  - Phải có tệp thật (không sửa) để đo vu oan.
  - `meta.person` = kênh, để một người nằm trọn trong một fold.
  - Có các trường §1.7: `thiet_bi` / `ung_dung` nếu biết, `so_nguoi_noi`, `hai_kenh = false`, `cho_noi`, `edits.tool`.
- **Báo cáo:** `lanes/P4/cao_1113/BAO_<agent>.md`, gồm:
  - nguồn (bảng kênh / link / giấy phép / số tệp / tổng giờ);
  - các bước lọc, số bị loại và lý do;
  - đếm theo ô (tệp / người, ĐẠT khi ≥ 10 tệp và ≥ 5 người);
  - kết quả `kiem_bo` và `lockbox check`;
  - danh sách nghe ≥ 20 tệp cho Long;
  - việc còn dở.

**Không** học mô hình, **không** chấm. Agent chính sẽ chạy `trich_khung` / `cham_bo_moi` sau.

Nếu không tìm đủ nguồn hợp lệ, báo thật con số đạt được, kèm các nguồn đã thử và lý do loại. **Không** hạ chuẩn giấy phép để đủ số.
