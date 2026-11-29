# P4 — Mốc trung gian nội bộ (08/11/2026)

> **Chỉ tiêu chính thức KHÔNG đổi** (`VoiceAudit_6Muc.html`, `lanes/P4/CLAUDE.md` §2). Đây là các nấc nội bộ để đo tiến độ nghiên cứu, hạ dần từ chỉ tiêu cuối — mỗi nấc ≈ 1/3 khoảng cách còn lại. Báo cáo cuối vẫn so với chỉ tiêu chính thức.
> Thước: OOF natvi / naten, 5 fold theo người nói, ngân sách 0,5 %/kênh (ngansach3), verify_v1 = mức hiện tại. Bộ kiểu người: `p4_catlang_B` (cắt giữa lặng, chỉ báo), `p4_suatay_claude` (153 ca Claude sửa, chỉ báo).

| chỉ tiêu | chính thức | hiện tại (verify_v1) | M1 | M2 | M3 | ghi chú |
|---|---|---|---|---|---|---|
| 7a ghép — vi | ≥ 0,80 | 0,648 | 0,68 | 0,72 | 0,76 | |
| 7a ghép — en | ≥ 0,80 | **0,828** ✅ | — | — | — | đạt |
| 7b xoá — vi | ≥ 0,65 | 0,272 (dòng b 0,373) | 0,32 | 0,42 | 0,53 | dòng (b) đã qua M1 nếu P0 xếp VSS là nguồn đã biên tập |
| 7b xoá — en | ≥ 0,65 | 0,390 | 0,44 | 0,51 | 0,58 | |
| Req 10 mốc ghép vi / en | ≥ 0,78 | 0,47 / 0,68 | 0,55 / 0,71 | 0,63 / 0,74 | 0,70 / 0,76 | giải mã G2 / v3 |
| Req 10 mốc xoá vi / en | ≥ 0,78 | 0,17 / 0,25 | 0,25 / 0,33 | 0,40 / 0,48 | 0,60 / 0,63 | bị chặn bởi tỉ lệ bắt xoá |
| Req 11 IoU ghép vi / en | ≥ 0,80 | 0,794 / 0,798 (giải mã v3) | 0,80 | — | — | **gần đạt**; giới hạn ở độ chính xác mép ±20 ms của bộ phát hiện, không ở giải mã |
| vu oan kênh 03 (2 kênh) vi / en | ≤ 1 % | 3,6 % / 1,7 % (dòng b vi 1,1 %) | ≤ 1,1 % | ≤ 1 % | — | **gần đạt** khi P0 quyết VSS (`lanes/DE_XUAT/0811_P4_vss-nguon-bien-tap.md`) |
| T4.5 vang (× mức gốc) | ≥ 0,60 | 0,00–0,14 | 0,25 | 0,40 | 0,50 | cần học lại tầng SSL có tăng cường |
| T4.5 kênh Zalo / gọi / VoLTE (×, xoá) | ≥ 0,60 | 0,26–0,59 | 0,40 | 0,50 | 0,55 | bước hại nhất: NS 2 + AGC (×0,55) |
| T4.6 tệp dài dev vi ghép / xoá | ≥ 0,60 | 0,13 / 0,00 | 0,25 / 0,10 | 0,40 / 0,25 | 0,50 / 0,40 | |
| T4.7 sửa tay (Claude) vi / en | ≥ 0,60 | 0,16 / 0,43 | 0,25 / 0,50 | 0,40 / 0,55 | 0,50 / 0,58 | tạm dùng `p4_suatay_claude` tới khi có 150 ca người thật |
| bậc cắt giữa lặng, xoá (catlang B) vi / en | (theo 7b) | 0,09 / 0,02 | 0,15 / 0,10 | 0,30 / 0,25 | 0,45 / 0,40 | bậc khó mới (`0711_P4_bac-noi-khop.md`) |

**Hướng nghiên cứu nhắm M1** (chi tiết + kết quả ở `CONTEXT.md` §25):
1. FT-3r pilot fold 0 do P4 chạy (GPU máy này, P0 đã cho dùng GPU): A = FT-2 hiện có, B = học cả tầng 7–12 (CE, lr 3e-5), D′ = B + tập HỌC sát thực tế (cắt giữa lặng, vang trước khi sửa, NS 2 + AGC) từ người nói khác hẳn bộ chấm. Cổng sang 5 fold như h08 §7.3.
2. Quyết định VSS của P0 (không cần học lại) — đưa vu oan và 7b vi dòng (b) qua M1.

## Cập nhật 09/11 — thước chính đổi sang dòng (b), bản tốt nhất t5

Long (được P0 uỷ quyền) duyệt `lanes/DE_XUAT/0811_P4_vss-nguon-bien-tap.md` → **vi đo trên dòng (b)** (ngưỡng trên tệp thật không VSS; VSS báo riêng dòng (c)). Chỉ tiêu chính thức không đổi.

| chỉ tiêu | chính thức | verify_v1 (dòng b / en) | **t5** (09/11) | M1 | trạng thái |
|---|---|---|---|---|---|
| 7a ghép vi | ≥ 0,80 | 0,644 | **0,666** | 0,68 | còn 0,014 tới M1 |
| 7a ghép en | ≥ 0,80 | 0,828 | 0,827 | — | ✅ đạt |
| 7b xoá vi | ≥ 0,65 | 0,373 | **0,405** | 0,32 → M2 0,42 | qua M1, còn 0,015 tới M2 |
| 7b xoá en | ≥ 0,65 | 0,390 | **0,430** | 0,44 | còn 0,010 tới M1 |
| vu oan kênh 03 vi (b) / en | ≤ 1 % | 1,1 % / 1,7 % | 1,2 % / 2,0 % | ≤ 1,1 % | vi chạm ≤ 1 % khi f03 0,4 % (đổi 7a −0,02); en có sàn ~1,2 % (EDACC / VoxPopuli) → E6b |

t5 = kênh ghép từ `vfdt5` (verify_v1 + 17 cột điểm 5 thành viên FT, `cham_bo_moi.py --ft-dt`), kênh xoá = trung bình 7 bản verify (`ft3_tron.py`). Chi tiết: `CONTEXT.md` §26.

### 09/11 chiều — điểm vận hành mới: t5, kênh 03 0,4 %/kênh

Long duyệt `lanes/DE_XUAT/0911_P4_en-nguon-da-xu-ly.md`: vu oan kênh 03 tiếng Anh tính trên tệp thật thô (AMI), EDACC / VoxPopuli báo riêng; ngưỡng không đổi.

| chỉ tiêu | chính thức | verify_v1 (f03 0,5 %) | **t5 (f03 0,4 %)** | trạng thái |
|---|---|---|---|---|
| 7a ghép vi (b) / en | ≥ 0,80 | 0,644 / 0,828 | 0,662 / 0,825 | en ✅, vi ❌ |
| 7b xoá vi (b) / en | ≥ 0,65 | 0,373 / 0,390 | 0,401 / 0,408 | ❌ |
| vu oan kênh 03 vi (b) / en thô | ≤ 1 % | 1,1 % / 0 % | **0,9 % / 0 %** | ✅ (en n = 53; đã xử lý 2,0 %, ICSI ngoài 8 %) |
| Req 11 IoU vi / en | ≥ 0,80 | 0,799 / 0,800 (v3 rong 0,1) | 0,796 / 0,803 (f03 0,5 %) | 🟡 đúng ngưỡng ±0,01 |

### 10/11 — bản nộp được mới: vft4v (FT-4v), kênh 03 0,4 %/kênh

FT-4v = FT chưng cất (thầy D′ nghe bản khô, trò LoRA r16 cả 12 tầng nghe bản vang từ ngân hàng RIR đủ đuôi), thay FT-2 trong fuse1, rồi verify_v1. Một chồng XLS-R, RTF +0. Chi tiết: `CONTEXT.md` #104.

| chỉ tiêu | chính thức | verify_v1 | t5 (không nộp được, khoảng 4 chồng) | **vft4v** (nộp được) | trạng thái |
|---|---|---|---|---|---|
| 7a ghép vi (b) / en | ≥ 0,80 | 0,622 / 0,821 | 0,662 / 0,825 | **0,698 / 0,853** | en ✅, vi ❌ (còn 0,10) |
| 7b xoá vi (b) / en | ≥ 0,65 | 0,364 / 0,356 | 0,401 / 0,408 | 0,347 / 0,368 | ❌ |
| vu oan kênh 03 vi (b) / en thô | ≤ 1 % | 0,9 % / 0 % | 0,9 % / 0 % | 1,1 % / 0 % | vi chạm ngưỡng |
| Req 11 IoU (A1 giải mã học) | ≥ 0,80 | 0,817 / 0,842 (khong_ft) | 0,863 / 0,869 | đang đo | ✅ trên các bản trước |
| vang03 ghép vi / en (× gốc) | ≥ ×0,6 | ×0,05–0,09 / ×0,13 | — | ×0,19–0,21 / ×0,34–0,43 | ❌ (tăng khoảng 3×) |
| ồn 10 dB ghép vi (× gốc) | ≥ ×0,6 | ×0,62 / 0,59 | — | ×0,66 / 0,67 | ✅ |

Chưa xác nhận seed: chênh 7a vi so với verify_v1 chỉ khoảng 1–2,5 SD seed. FT-4v seed 1 đang chạy (`CONTEXT.md` #106). Phần FT riêng thì chắc chắn: ghép vi bắt được 46 → 62 % trên 747 tệp.


## 11/11 23:30 — ĐÍNH CHÍNH RTF vft4v
«RTF +0» ở mục 10/11 là SAI. FT-4v học LoRA trên 12 tầng (0–11), FT-2 chỉ 6 tầng. Đo int8 4 nhân (q06, CONTEXT #182): +0,0225 nếu FT-4v THAY FT-2 cho mọi lane, +0,046 nếu giữ FT-2. Mã sản phẩm P0 hiện chỉ dựng đầu FT tầng 6–11 ⇒ chạy FT-4v sai, cần P0 sửa trước khi nộp. 7a / 7b ở int8 chưa đo.
