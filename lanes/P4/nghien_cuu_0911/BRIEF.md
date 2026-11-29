# Brief chung cho 10 hướng nghiên cứu P4 — 09/11/2026 (nâng điểm các chỉ tiêu chưa đạt)

Đọc hết tệp này trước khi làm. Gốc kho: `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm` (đường dẫn dưới đây tính từ đây). Tài liệu nền: `CONTEXT.md` §19–§26 (đọc §25–§26 kỹ), `lanes/P4/NGHIEN_CUU_0711.md` (đợt 20 hướng trước — **đừng lặp lại**, chỉ được đào sâu hơn hoặc khác cơ chế), `lanes/P4/nghien_cuu_0711/BRIEF.md`, `lanes/P4/MOC_TRUNG_GIAN.md`, `lanes/P4/CLAUDE.md`, `lanes/CHUNG.md` §3–§4.

**Mục tiêu đợt này: NÂNG ĐIỂM.** Không đề xuất hạ chỉ tiêu hay đổi thước — việc đó người dùng tự quyết sau. Đề xuất phải là cách làm cho số cao lên trên thước hiện hành.

## 1. Bài toán (tóm tắt)
VoiceAudit sàng lọc tệp ghi âm (vi / en, 3 s – 10 phút). Lane **P4**: phát hiện **ghép / chèn lời người thật** (thay, chèn đoạn ≤ 5 s từ cùng hoặc khác bản ghi của chính người nói) và **xoá lời** (cắt 1 tiếng → 1 câu rồi nối lại), và chỉ ra mối nối ở đâu. Nhãn dựa trên **dấu vết kỹ thuật**, không dựa trên nghĩa lời.
Nộp: điểm mỗi 20 ms cột `ghep`, `xoa` (OOF 5 fold theo người nói trên natvi / naten). Chỉ tiêu đo ở **ngân sách vu oan kênh 03** (ngưỡng = phân vị điểm max tệp thật cùng ngôn ngữ, fold khác; điểm vận hành hiện tại 0,4 %/kênh). Gói nộp chạy **CPU 4 nhân, RTF phần thêm của P4 ≤ 0,06**; mô hình nền lớn phải là mô hình đã huấn luyện sẵn (được tinh chỉnh / học đầu nhỏ). GPU máy này (2 × 11 GB) dùng được cho HỌC; suy luận nộp phải trên CPU.

## 2. Hệ thống hiện tại (09/11)
- XLS-R (`Gustking/wav2vec2-large-xlsr-deepfake-audio-classification`) → khung 20 ms → **fuse1** = 0,5 logit(FT-2: P0 tinh chỉnh LoRA r16 tầng 7–12) + 0,5 logit(TCN-reg) (điểm khung 6 cột: 0 ghép, 1 xoá, 4 «trong đoạn ghép», 5 giọng máy …).
- **verify_v1** (P4): fuse1 đề cử ≤ 8 đỉnh / kênh / tệp (tệp dài: 8 / 16 s) → HGB chấm lại bằng 44 đặc trưng hai phía tính từ wav (sàn nhiễu theo dải, MFCC, F0, gián đoạn mẫu, flux, VAD, khung XLS-R trái / phải, «bất ngờ» Ridge) (`experts/P4/arm_verify.py`, `experts/P4/cham_bo_moi.py`). Kênh ghép = tb logit 3 seed HGB; kênh xoá = 0,5 logit(HGB cân lớp) + 0,5 logit(fuse1 cột 1).
- **Thành viên FT-3r** (P4 tự học 08–09/11, `experts/P4/ft3.py` bọc `VoiceAudit_dl/he_thong_p1/v6/boundary/ft.py`): học cả tầng 7–12 CE lr 3e-5 8 lượt; B (dữ liệu chung), D′ (+ tập học sát thực tế `p4_hoc_ft3`: cắt giữa lặng S1–S4, vang TRƯỚC khi sửa, NS 2 + AGC, twin thật), seed 1 / 2 mỗi loại, D3 (+ vang SAU khi sửa). OOF khung: `.tmp_v6/cache/boundary_oof_<tag>_f<k>.pkl`; trên bộ P4: `experts/P4/oof/ft_<tag>_f<k>_<bo>.pkl`.
- **Bản tốt nhất t5**: kênh ghép từ `vfdt5` = verify_v1 + 17 cột điểm 5 thành viên FT làm ĐẶC TRƯNG (`cham_bo_moi.py --ft-dt`; ensemble-as-features thắng trộn tay logit); kênh xoá = trung bình xác suất 7 bản verify (`experts/P4/ft3_tron.py`). OOF: `experts/P4/oof/t5.pkl`, `vfdt5.pkl`.
- Giải mã đỉnh → dòng: `v6/boundary/detect.py::decode_file` (P0) + giải mã v3 của P4 (`experts/P4/giai_ma_v3.py`, vùng cột 4, cặp dự phòng, bám mép, `rong` = độ rộng dòng không cặp).

## 3. Số hiện tại và khoảng cách (thước đã duyệt: vi dòng (b) = ngưỡng trên tệp thật không VSS; en vu oan tính trên tệp thật thô AMI)
| chỉ tiêu | chính thức | hiện tại (t5 @ 0,4 %, trừ khi ghi) | ghi chú |
|---|---|---|---|
| 7a F1 ghép vi / en | ≥ 0,80 | **0,662** / 0,825 ✅ | vi thua en 0,16 — chưa rõ vì sao |
| 7b F1 xoá vi / en | ≥ 0,65 | **0,401 / 0,408** | khoảng cách lớn nhất |
| Req 10 mốc ≤ 500 ms ghép vi / en | ≥ 0,78 | 0,50 / 0,67 (t5 @ 0,5 %) | |
| Req 10 mốc xoá vi / en | ≥ 0,78 | ≈ 0,17 / 0,25 (verify_v1) | bị chặn bởi tỉ lệ bắt xoá |
| Req 11 IoU ghép vi / en | ≥ 0,80 | 0,796 / 0,803 (v3 rong 0,1) | 12–15 % dòng IoU < 0,5 (đoạn dán < 0,3 s, cặp nhầm, chỉ bắt 1 mép) — CONTEXT #60 |
| vu oan kênh 03 vi (b) / en thô | ≤ 1 % | 0,9 % / 0 % ✅ | |
| T4.5 vang RT60 0,3 / 0,6 / 1,0 s (× mức gốc) | ≥ 0,60 | ×0,00–0,14 | `experts/P4/dem/DIEU_KIEN_verify_v1.md`; ồn 10 dB xoá ×0,42–0,53 |
| T4.5 kênh ứng dụng (×, nhất là xoá) | ≥ 0,60 | Zalo ×0,26–0,48, gọi / VoLTE ×0,42–0,59 | `DIEU_KIEN_verify_v1_kenh.md`, `_tachkenh.md`: bước hại nhất NS 2 + AGC (×0,55) |
| T4.6 tệp dài dev vi ghép / xoá | ≥ 0,60 | 0,13 / 0,00 (verify_v1); amilong en 0,54 / 0,17 | `TEP_DAI_*.md` |
| T4.7 sửa tay (bộ Claude, chỉ BÁO) vi / en | ≥ 0,60 | 0,16 / 0,43 (verify_v1) | không được dùng để chọn |
| bậc khó: cắt giữa lặng (catlang B) xoá; nối khớp dạng sóng xoá | theo 7b | 0,12–0,17; 4–7 % | |

## 4. ĐÃ THỬ và ĐÓNG (không đề xuất lại y nguyên; gần giống thì phải nói rõ khác cơ chế nào)
Từ các đợt trước (xem `nghien_cuu_0711/BRIEF.md` §4 và `NGHIEN_CUU_0711.md`): tự chuẩn hoá theo nền tệp · HGB trên PCA khung · Ridge bất ngờ · stack khung · thêm 35 đặc trưng tay · tăng cường vang / ồn trong tập HỌC verify · LoRA XLS-R (H2) · học thêm dữ liệu kênh (kcombo) · 6 biến thể cột xoá · giải mã cặp · EVT · đề cử tương đối / chọn tầng SSL (TRACE) · ngôn điệu / nhịp (2 lần) · detector chỉ biên trên L12 đóng băng (v2g, v2a, v2k) · học thêm nối khớp (kpcombo) · học thêm tệp dài (tvcombo) · khử vang trước detector (tài liệu: hại) · ENF · lưới MDCT / AAC (E1) · loss đuôi trên L12 đóng băng (E3 bước 2, 3 seed âm) · âm lời đọc sạch (E6).
Đợt 08–09/11 (CONTEXT §25–§26): **thay FT-2 trong fuse1 bằng FT-3r / ensemble logit** (đổi 7a lấy 7b) · trộn muộn tầng verify cả hai kênh · `--mix-xoa 1.0` với đặc trưng FT (hỏng xoá) · đề cử + đặc trưng từ fuse1″ (không hơn) · **E6b âm đúng miền EDACC / VoxPopuli** (vu oan en không đổi) · **D3 học vang SAU khi sửa** (rir_bank khác bộ chấm; T4.5 vang không nhích) · siết ngưỡng (chỉ đổi điểm vận hành) · `capho` trong giải mã v3.
Bằng chứng nền nên dùng: E3 bước 1 — probe XLS-R ĐÓNG BĂNG có thông tin mối nối kể cả cắt giữa lặng (AUC 0,89–0,94 ở L9 / L12, khớp nguồn) nhưng mục tiêu học hiện tại không biến được thành điểm; đuôi cấp tệp (TPR ở 0,5 % thấp dù AUC cục bộ cao); bộ sinh của nhóm đặt mối xoá trong dòng lời (người thật cắt ở lặng 84–97 %).

## 5. Dữ liệu và công cụ (đọc được)
- Manifest H1: `data_labels/v6/<bo>/manifest.json`; wav tương đối `data_labels/realistic_v4`. Mốc thật: `experts.P4.common.joints2(meta)`; `experts.P4.common.items_nat()`; fold = `person_fold`.
- Khung XLS-R L12 PCA 64: `data_labels/realistic_v4/xlsr_frames/<id>.npy`; fuse1 OOF `.tmp_v6/cache/boundary_oof_fuse1.pkl` (hoặc `experts.P4.common.fuse1()`); OOF arm: `experts/P4/oof/*.pkl` ({id: (T, 2)} hoặc (T, 6)); bảng số: `experts/P4/dem/*.md` (FT3_SO_5F.md, FTDT.md, TRON_VERIFY.md, NGANSACH_CHAT.md, E6B.md, GIAI_MA_V3_QUET3.md, DIEU_KIEN_*.md, TEP_DAI_*.md …).
- Đo chính thức: `bash .tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name p4_<x> --col ghep=<pkl>:0 --col xoa=<pkl>:1 --f03 0.004 --freg 0.005 --fh 0.0025` rồi `experts/P4/bao_3_dong.py --bound gt_p4_<x> --f03 0.004` (vi 3 dòng), `experts/P4/bao_3_dong_en.py` (en). **Agent KHÔNG chạy ghep_thu** (khoá dùng chung, chậm) — chỉ đề xuất cách đo.
- Bộ dev: natvi / naten (9 010 tệp có wav), `p4_xoakhop_mophong`, `p4_khacnguoi_mophong`, `p4_suatay_mophong`, `p4_catlang_A` (dev) / `_B` (báo), `p4_vangtruoc`, `p4_tachkenh`, `p4_dieukien` (vang / ồn / nén sau khi sửa), `p4_dieukien_kenh`, `p4_tepdai_dev_vi` / `_en`, `amilong`, tệp thật ngoài `p4_that_ngoai_*`, tập học `p4_hoc_ft3`, `p4_hoc_vangsau`, `p4_hoc_am_mien`.
- ASR có mốc từ: VietASR Zipformer (sherpa-onnx, `VoiceAudit_dl/.cache/hf/zipformer-vi-2025-04-20`, xem `experts/P4/claude_sua_tay.py`), whisper-small (en). Python: `.venv/bin/python` (torch, librosa, scipy, sklearn, soundfile, parselmouth, pyworld, sherpa-onnx, transformers). `HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf` (bắt buộc đặt, nếu không sẽ tải lại vào ~/.cache).

## 6. Luật cho agent (bắt buộc)
1. **Không** mở / đọc / phân tích: `experts/P4/nghe_vss*`, `experts/P4/_quarantine/`, `data_labels/v6/_quarantine/`, `experts/P4/bo_nghe_vss.py`, `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`. Không dùng bản ghi có `meta.lockbox`.
2. **Không dùng `p4_suatay_claude` để thăm dò hay chọn phương pháp** (chỉ trích số từ tài liệu).
3. Thăm dò thực nghiệm (khuyến khích, để có bằng chứng): **chỉ CPU**, `nice -n 19`, `OMP_NUM_THREADS=2`, tối đa ~15 phút tổng, **không GPU** (GPU đang chạy job học), không huấn luyện mô hình lớn. Đọc dữ liệu thoải mái; **chỉ ghi** vào `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/<khoa>/` và tệp kết quả của mình. Không sửa / xoá tệp nào khác trong kho, không chạy `ghep_thu`, không dùng `run_serial.sh`. Số thăm dò ghi rõ là thăm dò (bộ nào, n, OOF hay không, ngưỡng nào).
4. Tra cứu web: bài báo, mã mở, dữ liệu mới (2023–2026) — ghi link, năm, kết quả chính, giấy phép (nhóm chỉ dùng CC BY / BY-SA / CC0; NC thì chỉ đo và phải hỏi trước). Phân biệt bằng chứng với suy đoán.
5. Viết tiếng Việt, ngắn, nhiều số. Tệp kết quả: `lanes/P4/nghien_cuu_0911/<khoa>.md`, các mục: **Chẩn đoán từ số có sẵn (lỗ nằm ở đâu, bao nhiêu điểm) · Ý tưởng (2–4, xếp hạng) · Cơ chế · Bằng chứng (tài liệu + thăm dò) · Khác gì các hướng đã đóng · Cách làm trong khung P4 (dữ liệu, OOF theo fold, ngân sách, RTF CPU) · Ước lượng tăng điểm (có căn cứ) · Chi phí (công, GPU-giờ) · Rủi ro · Cổng đo để biết thành / bại · Kết luận (rất hứa hẹn / đáng thử / thấp)**.
6. Tin nhắn cuối gửi lại (≤ 250 từ): hướng tốt nhất, ước lượng tăng, chi phí, đường dẫn tệp kết quả.
