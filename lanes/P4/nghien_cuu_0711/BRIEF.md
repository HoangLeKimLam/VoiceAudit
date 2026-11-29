# Brief chung cho 20 hướng nghiên cứu P4 — 07/11/2026

Đọc hết tệp này trước khi làm. Tệp gốc chi tiết: `CONTEXT.md` (§5.4, §14–§21), `lanes/P4/NGHIEN_CUU_2510.md` (đợt nghiên cứu 25/10 — **đừng lặp lại**, chỉ được đào sâu hơn hoặc khác cơ chế), `lanes/P4/BAO_CAO_0711.md`, `lanes/P4/CLAUDE.md`, `lanes/CHUNG.md` §3–§4. Đường dẫn tương đối tính từ gốc kho `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`.

## 1. Bài toán
VoiceAudit sàng lọc tệp ghi âm (vi / en, 3 s – 10 phút). Lane **P4** phát hiện **ghép / chèn lời người thật** (thay, chèn đoạn ≤ 5 s lấy từ cùng hoặc khác bản ghi của chính người nói) và **xoá lời** (cắt 1 tiếng → 1 câu rồi nối lại), và chỉ ra **mối nối ở đâu**. Nhãn dựa trên **dấu vết kỹ thuật**, không dựa trên nội dung lời (Scope bản đề xuất — cố định: không dùng nghĩa câu để kết luận).
Nộp: điểm mỗi 20 ms cột `ghep`, `xoa` (OOF 5 fold theo người nói trên natvi / naten), `signs.py`. Chỉ tiêu ở **ngân sách vu oan 0,5 % mỗi kênh** (ngưỡng = phân vị 99,5 % điểm max tệp thật cùng ngôn ngữ, fold khác): 7a F1 ghép ≥ 0,80, 7b F1 xoá ≥ 0,65 (đúng khi mối nối cách vùng khoanh ≤ 500 ms), Req 10 mốc ≤ 500 ms ≥ 78 %, Req 11 IoU ≥ 0,80, không điều kiện nào (vang, ồn, nén, kênh ứng dụng) < 60 % mức gốc, sửa tay ≥ 60 %. Gói nộp phải chạy **CPU 4 nhân, RTF phần thêm của P4 ≤ 0,06**; mô hình nền lớn phải là mô hình đã huấn luyện sẵn (được tinh chỉnh / học đầu nhỏ).

## 2. Hệ thống hiện tại
XLS-R đóng băng (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`) → khung 20 ms → TCN + FT-2 (tinh chỉnh của P0) = **fuse1** (điểm khung 6 cột). P4 nộp **`verify_v1`**: fuse1 đề cử ≤ 8 đỉnh / kênh / tệp → HGB chấm lại bằng 44 đặc trưng hai phía tính từ wav (sàn nhiễu theo dải, MFCC, F0, gián đoạn mẫu, flux, VAD, khung XLS-R trái / phải). Không có đề cử thì không cứu được.

## 3. Số hiện tại (verify_v1, ngansach3)
| bộ | vi | en |
|---|---|---|
| natvi / naten (bộ sinh nhóm): 7a / 7b | 0,648 / 0,272 | 0,828 / 0,390 |
| xoá kỹ (bộ sinh nhóm) | 6 % | 17 % |
| nối khớp dạng sóng `p4_xoakhop_mophong` (xoá / thay / chèn) | 7 / 14 / 21 % | 4 / 30 / 29 % |
| **sửa theo quy trình người (Claude, cắt ở chỗ lặng giữa hai từ) `p4_suatay_claude`** (xoá / thay / chèn) | **8 / 15 / 29 %** | **30 / 38 / 59 %** |
| vang RT60 ≥ 0,3 s, chồng điều kiện | ×0,0–0,14 so mức gốc | |
| kênh Zalo / ghi cuộc gọi / VoLTE | ×0,26–0,80 (xoá hụt nhất) | |
| tệp dài vi (dev, 52 đoạn): ghép / xoá | 13 % / 0 % (xoá AUC ≈ 0,5) | |
Vu oan tiếng Việt còn cao vì nguồn VSS (một kênh talk show): điểm xoá của FT-2 ≥ 0,999 trên 6,8 % tệp thật VSS — chưa biết là vết cắt thật hay mô hình sai (đang chờ nghe mù).
**Kết luận các đợt trước:** mô hình đang bắt **bất liên tục băng rộng tại seam** (nhiều ở > 3,4 kHz); nối khớp dạng sóng, cắt đúng vào khoảng lặng, vang và codec băng hẹp xoá đúng tín hiệu đó.

## 4. Đã thử và ĐÓNG (không đề xuất lại y nguyên; nếu đề xuất gần giống phải nói rõ khác ở cơ chế nào)
Tự chuẩn hoá điểm theo nền tệp (vu oan nổ) · HGB trên XLS-R PCA 64 khung · «độ bất ngờ» Ridge trên khung · stack khung · thêm 35 đặc trưng tay · tăng cường vang / ồn trong tập học (H1, H2) · LoRA XLS-R (H2, mọi biến thể) · học thêm dữ liệu kênh ứng dụng (kcombo) · 6 biến thể cột xoá · giải mã cặp (bác) · EVT / lencal (chỉ là lý thuyết ngưỡng) · đề cử tương đối + chọn tầng SSL khác (TRACE) · đặc trưng ngôn điệu / nhịp nói (2 lần) · detector chỉ biên trên L12 đóng băng có / không tăng cường (v2g, v2a) · học thêm dữ liệu nối khớp dạng sóng (kpcombo, v2k: làm ghép sạch tụt) · học thêm tệp dài vi (tvcombo) · khử vang trước detector (tài liệu: luôn hại) · ENF (điện thoại không có) · lưới MDCT cho AMR / Opus.

## 5. Dữ liệu và công cụ có sẵn (đọc được)
- Manifest H1: `data_labels/v6/<bo>/manifest.json`; `wav` tương đối `data_labels/realistic_v4`. Mốc thật: `edits[].joint` (xoá), `start` / `end` (ghép); hàm `experts.P4.common.joints2(meta)`; nạp nhanh `experts.P4.common.items_nat()`.
- Khung XLS-R L12 PCA 64: `data_labels/realistic_v4/xlsr_frames/<id>.npy`; điểm fuse1 OOF: `.tmp_v6/cache/boundary_oof_fuse1.pkl`; điểm các arm: `experts/P4/oof/*.pkl`; bảng số: `experts/P4/dem/*.md`.
- Bộ phát triển được dùng cho thăm dò: natvi / naten (9 010 tệp, gồm `nguyen_ban` thật, xoá / thay / chèn các mức), `p4_xoakhop_mophong` (445, nối khớp), `p4_khacnguoi_mophong` (298), `p4_suatay_mophong` (428), `p4_khacthietbi_mophong` (610), `p4_dieukien` (7 616 bản qua vang / ồn / nén), `p4_dieukien_kenh` (4 760 qua kênh ứng dụng), `p4_tepdai_dev_vi` / `_en`, `amilong`.
- Bộ sinh kiểu «cắt ở chỗ lặng như người»: `experts/P4/claude_sua_tay.py` (`bien()` = ranh giới ở chỗ năng lượng thấp nhất trước từ; `ap_mot()` = thao tác Audacity), ASR có mốc từ: VietASR Zipformer qua sherpa-onnx (`/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf/zipformer-vi-2025-04-20`, xem `asr()` trong `claude_sua_tay.py`), whisper-small (en). Muốn thử trên kiểu sửa này thì **tự sinh bộ nhỏ của mình** từ tệp `nguyen_ban` natvi / naten trong thư mục tạm.
- Python: `.venv/bin/python` (torch CPU dùng được, librosa, scipy, sklearn, soundfile, parselmouth, pyworld, sherpa-onnx, transformers). Bộ đệm HF: `HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf`.

## 6. Luật cho agent (bắt buộc)
1. **Không** mở / đọc / phân tích: `experts/P4/nghe_vss*`, `experts/P4/_quarantine/`, `experts/P4/bo_nghe_vss.py`, `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/` (bài nghe mù đang chờ). Không dùng bản ghi có `meta.lockbox`.
2. **Không dùng `p4_suatay_claude` để thăm dò hay chọn phương pháp** — đó là bộ chỉ để báo cáo (luật «không học / không chọn trên tập sửa tay»). Chỉ trích số của nó từ tài liệu.
3. Thăm dò thực nghiệm (tuỳ chọn nhưng được khuyến khích): **chỉ CPU**, `OMP_NUM_THREADS=2`, tối đa ~10 phút tổng, không huấn luyện mô hình lớn, không GPU. Đọc dữ liệu thoải mái; **chỉ ghi** vào `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0711/<khoa>/` và tệp kết quả của mình. Không sửa tệp nào khác trong kho. Số thăm dò ghi rõ là thăm dò (bộ nào, n, AUC / % bắt ở ngưỡng nào), không phải số chính thức.
4. Tra cứu: tìm bài báo, mã mở, bộ dữ liệu mới (2023–2026) — ghi link, năm, kết quả chính, giấy phép. Phân biệt rõ cái đã có bằng chứng với cái là suy đoán của bạn.
5. Viết bằng tiếng Việt, ngắn, nhiều số. Tệp kết quả: `lanes/P4/nghien_cuu_0711/<khoa>.md` với các mục: **Ý tưởng · Cơ chế (vì sao bắt được cái verify_v1 bỏ sót) · Bằng chứng (tài liệu + mã) · Thăm dò (nếu có) · Khớp lỗ nào của P4 · Khác gì các hướng đã đóng · Cách thử trong khung P4 (dữ liệu, OOF theo fold, ngân sách 0,5 %, RTF) · Chi phí · Rủi ro · Kết luận (rất hứa hẹn / đáng thử / thấp / đóng)**.
