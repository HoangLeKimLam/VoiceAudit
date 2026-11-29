# Quota dự án VoiceAudit — quét 20/11/2026 (CHƯA XOÁ GÌ, chờ Long duyệt)

Long, 20/11: «quét lại quota dự án này ở tất cả các mục … check xem cái nào không cần thiết, báo cáo và chờ tôi duyệt để xoá».

## 0. Tình hình

| Kho | Đường dẫn | Dùng | Ghi chú |
|---|---|---|---|
| **local** (đĩa md0, quota cứng theo user) | `/data/work/longvnm/local` | **593 / 755 GB** | VoiceAudit_longvnm 388 · VoiceAudit_dl 179 · MVA2027 27 |
| guest (NAS GuestShare) | `/GuestShare_NAS/WorkingSpace/Personal/longvnm` = `/data/work/longvnm/guest` | đang đo (`du` NAS > 35 phút) | VoiceAudit_longvnm và VoiceAudit_dl là **bản gốc đã chép sang local** ⇒ ≈ 390 + 180 GB trùng; VoiceAudit_minh_p5 23 GB |
| nas (AIClub) | `/data/work/longvnm/nas` | không có VoiceAudit | — |

Trần team kitchen (GPUHub): 2.000 GiB, tính nas + guest + local theo chủ tệp; **bản sao hai nơi tính hai lần**. Riêng local còn chặn cứng 755 GB / user — đây là chỗ đang «phình»: còn 162 GB.

Số trong bảng dưới đo trên bản local (`du -sh`). Bản NAS chứa đúng các mục này (cùng kích thước ±) vì local được rsync từ NAS; trừ các thư mục cấm (không chép, không đo, không đụng).

## 1. Nhóm A — bản NAS trùng với local (lớn nhất, cần Long quyết cách làm)

Từ 19/11 mọi job chạy ở local; bản NAS không còn được đọc / ghi. Lượt kiểm chép `sau_chep2` (rsync `-u`, 5 911 mục) xong 05:29 20/11, 0 mục lỗi.

| Mục trên NAS | ≈ GB | Đề xuất |
|---|---|---|
| `VoiceAudit_longvnm/` trừ thư mục cấm, `lanes/`, `CLAUDE.md`, `CONTEXT.md`, `.git/` | ≈ 385 | **A1:** xoá sau khi Long kiểm local chạy ổn 1–2 ngày |
| `VoiceAudit_dl/` trừ thư mục cấm | ≈ 178 | **A1** như trên |
| Thư mục cấm (`_quarantine`, `nghe_vss*`, `gui_nghe_vss`, `p0_mo_sau_khi_nghe`, `bo_nghe_vss.py`) | không đo | **GIỮ NGUYÊN**, không đụng (luật cứng) |

Phương án khác: **A2** giữ NAS làm bản lưu, chỉ xoá các mục nhóm B ở cả hai nơi. A1 giải phóng ≈ 560 GB guest; không đổi local.

## 2. Nhóm B — không còn cần (xoá ở CẢ local lẫn NAS)

| # | Mục | GB | Vì sao không cần | Lấy lại được? |
|---|---|---|---|---|
| B1 | `VoiceAudit_dl/models_ngoai/diar/.uvcache` | 38 | cache gói uv của 4 venv tách người | tự tải lại khi cài |
| B2 | `VoiceAudit_dl/models_ngoai/diar/{vnemo, vpy, vdz, v3d}` | 34,6 | venv + mô hình tách người (NeMo, pyannote, DiariZen, 3D-Speaker); DiariZen chạy xong 136/136 bản ghi 15/11 (#277–#278), kết quả ở `data/scrape/cao_vi_hoithoai_dz` | cài lại (`ghim.sh`, script trong `diar/`; giữ script + `out*` + `clip`) |
| B3 | `VoiceAudit_dl/models_ngoai/nghe_may` (Qwen2.5-Omni-3B 12 + venv 5,8 + musan 0,5) | 18 | «kiểm máy» audio-LLM cho bộ hội thoại đã dựng xong; audio-LLM là hướng đóng (h19) | tải lại từ HF (`tai_mohinh.sh`) |
| B4 | `VoiceAudit_dl/p5_gen` | 30 | môi trường + mô hình TTS của **lane P5**; mã P4 không tham chiếu (0 tệp); treo chờ quyết từ 09/11 (#53) | P5 cài lại |
| B5 | `VoiceAudit_dl/.cache/uv` | 8,1 | cache gói uv cũ (venv local dùng cache riêng) | tự tải lại |
| B6 | `experts/P4/cache/n1118_h3` | 12 | cache học H3 (SAL) — **BẠI** #362 | `h3_sal.py` |
| B7 | `experts/P4/cache/n1116_ssl_ghep/f_w2vbert.npy` | 13 | đặc trưng w2v-BERT cho ssl_ghep — **BẠI** #304 (giữ `tam.pkl`, `oof.npy`, `giai_phau_*` nhỏ) | `ssl_ghep` trích lại (GPU) |
| B8 | `experts/P4/cache/n1113_f1_z30` | 3,9 | nhánh F1 — đóng 15/11; 0 tệp mã tham chiếu | — |
| B9 | `.tmp_v6/cache/boundary_oof_gt_*`, `heads2_gt_*` của 28 bản đã đóng (85 tệp) | 6,7 | tệp tạm `ghep_thu` (mã ghi «xoá được»); số đã chấm nằm trong `cache/n1113_thuoc_cuoi/*.json` và các bảng `dem/`. GIỮ: ứng viên, W6, W8, W12, VÀ, VÀ-W12, A3 | chạy lại `ghep_thu` |
| B10 | `experts/P4/cache/n1111_m01_nen_vi/{smoke, mel_w40.npy, mel_w20.npy}` | 5,7 | smoke + mel của biến thể a2z cửa sổ 40 / 20 (không phải bản trong ứng viên) | `a1.py` dựng lại |
| | **Cộng B** | **≈ 170** | local còn ≈ 420 / 755 GB | |

## 3. Nhóm C — Long cân nhắc (dữ liệu, không phải cache)

| # | Mục | GB | Tình trạng |
|---|---|---|---|
| C1 | `data/scrape/cao_dd_vi`, `cao_dd_en`, `cao_dd_en_earn` | 26,5 | âm thanh thô cào cho DD (**BẠI** #325); bộ đã dựng `data_labels/v6/p4_dd_*` (36 GB) vẫn dùng làm âm khó / cổng (X1HN #345). Thô chỉ cần nếu dựng lại DD |
| C2 | `VoiceAudit_minh_p5` (chỉ trên NAS) | 23 | bản P5 của minhnht nằm trong thư mục longvnm (tính vào quota longvnm); hỏi minhnht |
| C3 | `experts/P4/oof` | 18 (3 949 tệp) | OOF mọi nhánh từ 21/10; tỉa được vài GB nhưng rủi ro xoá nhầm thành viên ứng viên — đề nghị **không** đụng |
| C4 | `VoiceAudit_dl/e4_ngoai/raw` | 13 | nguồn dựng các bộ tệp thật ngoài (CV, ICSI, YODAS2, DataHive) — #53 quyết giữ |
| C5 | `data/scrape/cao_vi_hoithoai` (bản tách người cũ) | ≤ 29 | bộ mới `_dz` symlink một phần vào bản cũ — phải kiểm symlink trước khi xoá bất cứ gì; đề nghị giữ |

## 4. GIỮ (không đề xuất xoá)

Mọi mô hình / OOF / bảng của ứng viên FBGME3_FTBE3 và W6 (`n1116_ssl_ft`, `n1116_ft_ben`, `n1115_tr_zip`, `n1111_q03_xoa_tvien`, `n1118_vong`, `n1113_thuoc_cuoi`, `h6i8_v1`), `data_labels/` (bộ dữ liệu), `data/scrape/cao_en_dai`, `cao_vi_dai`, `hosts*` (âm cứng học `bg`), `.hf_cache` (HF_HOME của `v6`), `VoiceAudit_dl/.cache/hf` (mô hình nền), `.venv` local, `he_thong_p2` (1,7 GB, `cao_da_dang` đọc), `ffmpeg_static`, `goi_sua_tay`.

## 5. Lệnh sẽ chạy khi Long duyệt (chưa chạy)

Ghi danh sách tệp đã xoá vào `experts/P4/dem/DA_XOA_2011.txt`; mỗi nhóm một lệnh `rm -rf` trên đúng đường dẫn liệt kê ở trên, ở local rồi ở NAS (NAS chậm: chạy nền). Không dùng glob ngoài các mục đã liệt kê; không đụng thư mục cấm.
