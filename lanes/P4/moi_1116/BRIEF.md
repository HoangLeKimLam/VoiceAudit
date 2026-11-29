# P4 — vòng 16/11: mô hình / kỹ thuật MỚI cho các requirement chưa đạt

Long, 16/11: «khoan đóng gói, tiếp tục làm, thử các model mới hoặc technique mới với các requirement chưa đạt».

KHO = `/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_longvnm`

## Bối cảnh

**Ứng viên hiện tại: TR3_DAYDU** (CONTEXT #295). Số trên thước cuối (`experts/P4/n1112/thuoc_cuoi/tc.py --thuoc cuoi`):

| ngôn ngữ | 7a | 7b | 10g | 10x | vu oan ghép |
|---|---|---|---|---|---|
| vi | 0,803 | **0,425** | 0,683 | **0,299** | 10 / 3 seed |
| en | 0,859 | **0,509** | 0,806 | **0,387** | — |

Đích: 7b ≥ 0,65, Req 10 (10g / 10x) ≥ 0,78, ở ngân sách vu oan 0,5 % / kênh.

**Giải phẫu cột xoá** (OOF `oof/h6i8f_vft4v.pkl` cột 1, ±0,5 s quanh mối, ngưỡng = phân vị 0,995 «higher» của max điểm trên tệp thật):
- **vi** (904 mối, τ 0,983):
  - 28,8 % bắt được;
  - **32,6 % có điểm < 0,02, tức không có ứng viên;**
  - 31,6 % có điểm từ 0,3 đến τ;
  - xoá kỹ (`xoa_loi_ky`) chỉ bắt được 9,5 %.
- **en** (594 mối, τ 0,956):
  - 34 % bắt được;
  - 18 % không có ứng viên.
- 91 % mối vi nằm GIỮA lời nói, không ở khoảng lặng; fade 20 ms che dấu nối.
- Ước lượng q04: muốn 7b vi đạt 0,65 cần một tín hiệu độc lập mới có AUC 0,94–0,95.

**Đã đóng — không làm lại** (chi tiết ở CONTEXT): FT-2/3/4 LoRA trên XLS-R 300M, các đầu verify HGB, X0/X1/H6 (đã nhận), X1 + dữ liệu cào / HN / TR, WavLM-base-plus làm thành viên, đặc trưng LM / nội dung (xlm-roberta TPR ≈ 0, ngoài phạm vi), các luật giải mã, ngưỡng theo điều kiện (việc của P0).

**Chưa ai thử:** backbone SSL lớn (w2v-BERT 2.0, XLS-R 1B / 2B, WavLM-Large, HuBERT-Large, BEATs), và đề cử dày đặc cho cột xoá. Cả hai trước đây bị chặn chỉ vì RTF; trần RTF đã bỏ từ 13/11 (#246).

## Luật cứng

- **GPU: CHỈ cuda0**, và chỉ chạy qua hàng đợi.
  - Tệp job: `experts/P4/dem/hang/cho/<NN>_<ten>.job`.
  - Header bắt buộc: `# ETA: <phút>`, `# GPU: <MiB>`, tuỳ chọn `# DEP: <lệnh bash trả 0 khi đủ>`.
  - `# GPU:` phải là VRAM đỉnh **đo thật cộng ≥ 300 MiB lề**. Card 2080 Ti 11 GB; hàng đợi chừa 1 200 MiB.
  - Mỗi agent tối đa **1 job GPU cùng lúc**: xích job bằng `# DEP`.
  - Job chạy từ KHO với `.venv/bin/python -X utf8 -B -W ignore`, env `HF_HOME=/GuestShare_NAS/WorkingSpace/Personal/longvnm/VoiceAudit_dl/.cache/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. Xem mẫu ở `experts/P4/dem/hang/xong/57_tr_hoc_f0.job`.
  - Hàng đợi tự phát theo tên tệp. Log ở `experts/P4/dem/hang/log/`, job xong vào `xong/`, lỗi vào `loi/`.
  - Smoke test nhỏ trên CPU thì chạy trực tiếp được. Cái gì cần GPU thì đi qua hàng đợi, kể cả smoke.
- **Tải mô hình:** chạy ngoài job, `HF_HOME` như trên, không token. Kiểm giấy phép trước. Chỉ nhận Apache / MIT / BSD / CC-BY; **không NC**. Ghi giấy phép vào báo cáo.
- **Không gửi âm thanh hay dữ liệu lên API ngoài.**
- **Mã mới để ở `experts/P4/n1116/<agent>/`.** Không sửa mã cũ, không sửa mã của P0 hay lane khác (cần thì chép sang). Không sửa `CONTEXT.md`. Không commit. Không xoá dữ liệu. Không spawn agent con.
- Cache lớn để ở `experts/P4/cache/n1116_<agent>/`. Ổ NAS còn khoảng 900 GB; mỗi agent giữ ≤ 60 GB.
- **Fold:** dùng đúng fold theo người nói (`it["fold"]` trong `C.items_nat()`). Mọi số báo cáo phải là OOF. Không chọn siêu tham số trên fold đang chấm.
- **Không học trên tập sửa tay** (`p4_suatay_*`, cờ `meta.giu_kin`).
- **Không mở / đọc:**
  - `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`;
  - `*/_quarantine/`;
  - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.
- `pgrep -f` / `pkill -f` khớp nhầm cả shell của mình. Dùng `ps -eo pid,args | grep "[t]ên"`.
- **Không ghi đè tệp `.sh` hay `.job` đang chạy.**
- **Sàng lọc 1 seed trước.** Bước đầu tiên là phép đo rẻ có cổng đặt TRƯỚC khi xem số; qua cổng mới làm bản đầy đủ.
- **Báo cáo:** `lanes/P4/moi_1116/BAO_<agent>.md`, tiếng Việt, số thật. Ghi rõ chỗ yếu, cái gì chưa đo, và kích thước / RTF / VRAM của mô hình.

## Mã và dữ liệu chính

- `experts/P4/common.py`:
  - `C.items_nat()`: natvi + naten, gồm `set`, `kind`, `cfg`, `meta`, `fold`, `real`, `wav`;
  - `C.joints2(meta)`: trả (mốc ghép, mốc xoá) tính bằng giây;
  - `C.DT = 0.02`; `C.peaks`; `C.save_oof`; `C.OOF_DIR`.
- **Bảng ứng viên xoá trên đỉnh int8:**
  - `experts/P4/cache/n1113_h6i8/ung.pkl`: id, t (khung 20 ms), fold, vi, real, vss, wav;
  - cửa sổ fbank của X1: `n1113_h6i8/x1/fb_x.npy`.
- **Thành viên cũ để so:**
  - `experts/P4/n1111/q03_xoa_tvien/{x0.py, x1.py}`;
  - `experts/P4/n1113/h6_i8/{h6i8.py, day_du.py}`;
  - Zipformer-vi `experts/P4/n1111/m01_nen_vi/a2z.py`.
- **Đường ghép cuối cho cột xoá:**
  - `h6i8.py` (biến môi trường `Q03_CD`, `Q03X1_CD`) → `oof/<ra>_<seed>.pkl`;
  - rồi `.tmp_v6/wf/run_serial.sh .venv/bin/python -m v6.product.ghep_thu --name p4_<x>_<s>_ns005 --col ghep=experts/P4/oof/h32tr3_<s>.pkl:0 --col xoa=<oof mới>:1 --f03 0.005 --freg 0.005 --fh 0.0025` với s ∈ {vft4v, vft4vs1, vft4vs2};
  - rồi `tc.py --arms TR3=gt_p4_tr3_{s}_ns005 MOI=gt_p4_<x>_{s}_ns005 --thuoc cuoi --md <md>`.
  - Mẫu: `experts/P4/dem/hang/xong/69_x1tr_bao.job`.
- **Cổng nhận một bản cho cột xoá** (đặt trước, thước cuối, so TR3):
  - 7b vi TB ≥ +0,02 và không seed nào giảm quá 0,01;
  - vu oan ≤ +1;
  - 7a vi không giảm quá 0,005;
  - en báo riêng.
