# P4 — trạng thái 22/11/2026 và bàn giao (đọc trước khi làm tiếp)

Long, 22/11: «trước tiên cập nhật, sau đó tôi chuyển sang Fable để còn những req nào chưa đạt thì work tiếp để nâng điểm».
Ứng viên mới: **FBGME3_W6B2M3** — chi tiết, hiện vật, cách dựng: `experts/P4/dem/UNG_VIEN_2211.md`. Nhật ký: `CONTEXT.md` (#335 → #393).

## 1. Requirement — đạt / chưa (thước cuối, TB 3 nền; bộ thực tế nền vft4v)

Chỉ tiêu của **P0** (`lanes/P4/CLAUDE.md` §2, `lanes/CHUNG.md`):

| Req | Chỉ tiêu | vi | en | Thiếu |
|---|---|---|---|---|
| 7a F1 ghép | ≥ 0,80 | 0,817 ✅ | 0,860 ✅ | — |
| 7b F1 xoá | ≥ 0,65 | **0,469 ❌** | 0,678 ✅ | vi −0,18 |
| 10 mốc ghép ≤ 500 ms | ≥ 0,78 | **0,713 ❌** | 0,831 ✅ | vi −0,07 |
| 10 mốc xoá | ≥ 0,78 | 0,342 ❌ | 0,618 ❌ | |
| 11 IoU ghép | ≥ 0,80 | 0,810 ✅ (sát) | 0,852 ✅ | |
| 4 vu oan tệp thật (natvi, hệ thống) | ≤ 3 % | **5,6 % ❌** | **3,03 % ❌** (20 / 660; ngân sách 19,8 — thừa 1 tệp, sửa 22/11) | vi, en |
| Nhóm điều kiện ≥ 0,6 × gốc | | xoá qua app gọi / VoLTE / Zalo ×0,42–0,50 ❌; chèn catlang ×0,47 | xoá app gọi / Zalo ×0,60, vang ×0,46 | |
| Tập sửa tay ≥ 60 % | | suatay_claude: thay 58 / chèn 48 / xoá 46 ❌ | 58 / 70 / 48 | |

Độ ổn định (bootstrap 22/11, `experts/P4/dem/N1122_BS_GHEP.md`): P(đạt) 7a vi 0,96 · 11g vi 0,88 · 7b en 0,95 · Req 4 en 0,50 · 7a / 10g / 11g en 1,00 — chỉ trong miền natvi.

Chỉ tiêu **tự đặt** (không phải P0, không báo lẫn): vu oan kênh P4 trên tệp thật ngoài (ICSI en 5 %, yodas2 vi 5 %, tệp dài dev vi 12 %).

## 2. Những gì vừa học được (20–22/11)

1. **Thước có sàn nhiễu lớn ở cột xoá**: ngưỡng 0,5 % = tệp thật hạng 3; bootstrap ±0,03–0,07 (vi), ±0,05–0,09 (en). Mọi lãi < 0,05 phải kèm so cặp bootstrap gộp 3 nền (`experts/P4/n1118/on_dinh_2011/w6_gop.py`, tiêu chí P(Δ>0) ≥ 0,90) — `lanes/P4/NGHIEN_CUU_2011.md`, memory `voiceaudit-p4-ruler-noise-floor`.
2. **Nhiễu học lại LoRA lớn** (tương quan logit giữa seed chỉ ~0,92; một seed có thể lệch pAUC 0,07). Gộp TB logit 3 seed làm một thành viên đưa P ổn định 0,84 → 0,94 và xoá 2 ô tụt (#392). ⇒ Mọi thành viên LoRA mới nên làm sẵn 3 seed (Long cho phép cho B3).
3. **Âm khó đúng cơ chế lỗi chuyển được sang bộ thực tế**: vu oan en catlang_B là bản «rút lặng» lành tính ⇒ sinh lại đúng công thức đó từ tệp được học (loại host tập chỉ chấm) + đỉnh trên `p4_hoc_am_mien` ⇒ vu oan về mức cũ mà vẫn giữ lãi (#385).
4. **AUC / pAUC OOF không dự báo 7b ở ngân sách** (B2: pAUC tăng 2/3 fold mà 7b không tăng). Chỉ tin thước cuối + bộ thực tế.
5. Khử bão hoà fp16 (A3): không đổi gì (#371) — đóng.

## 3. Hướng đã đóng (không làm lại y nguyên)

H1 cặp sinh đôi (#359), H2 liền mạch tự giám sát (#361), H3 SAL cột ghép (#362), W8 / W12 / VÀ / VÀ-W12 (#356–#367), de_cu_ft (#343), DCD (#302), X1HN / X1TR / HN / TRHN / ZIPCAO / F1 (≤ #296), gộp điểm 3 nền thành một hệ (#370), A3 fp16 (#371), cắm mô hình công khai (h17), audio-LLM (h19). Danh sách đầy đủ: `NGHIEN_CUU_0711.md` §6, `NGHIEN_CUU_1811.md`, `NGHIEN_CUU_2011.md` §3–4.

## 4. Hướng còn mở (ưu tiên theo chỉ tiêu P0 còn thiếu)

| # | Hướng | Nhắm | Ghi chú |
|---|---|---|---|
| A1 | Long nghe 10 tệp thật đặt ngưỡng (`experts/P4/dem/N1120_TEP_THAT_DAU.md`) | 7b vi / en, Req 4 | đòn bẩy rẻ nhất: bỏ 3 tệp đầu = +0,08 vi / +0,11 en (proxy); nếu là vết cắt sẵn ⇒ đề xuất P0 loại như VSS |
| C1 | Công thức B2 + 3 seed cho **cột ghép vi** (âm khó theo cơ chế vu oan vi + gộp 3 seed) | 10g vi, Req 4 vi | 10g vi 0,713: ~2/3 tổn thất là PHÁT HIỆN (#304) |
| C2 | Âm khó theo kênh gọi điện (app_goi / VoLTE / Zalo) cho cột xoá vi | nhóm điều kiện ≥ 0,6 | xoá ×0,42–0,50 |
| C3 | Req 4 vi: phân rã vu oan 5,6 % theo kênh / nguồn (ghép vs xoá vs kênh khác) | Req 4 | cần biết phần nào là của P4 |
| C4 | 7b vi | 0,469 → 0,65 | mọi hướng mô hình ≤ +0,01; đề nghị báo P0 «không đạt ở 0,5 %» nếu C1–C2 không đẩy được |

Cổng: đặt TRƯỚC khi có số, ghi `lanes/P4/moi_1116/BAO_<x>.md`; so ứng viên `gt_p4_w6b2m3_{s}_ns005`; mẫu cổng 7 mục = `BAO_B3.md` + `experts/P4/n1118/b2/b2_cong.py` (`--moi/--tt/--cd/--ten`).

## 5. Hạ tầng và luật (bắt buộc)

- Kho chạy **local**: `/data/work/longvnm/local/VoiceAudit_longvnm` (+ `VoiceAudit_dl`). KHÔNG chạy job đọc / ghi NAS (`/GuestShare_NAS`, `/data/work/longvnm/{guest,nas}` là NFS). Bản NAS còn lại một phần làm dự phòng — không xoá.
- Hàng đợi: `experts/P4/dem/hang/{cho,cho1,chay,chay1,xong,loi}`; đầu job `# ETA / # GPU / # DEP`. Runner hiện tại `experts/P4/dem/hang_doi_2211a.sh` (job GPU mới chỉ lên cuda0; dừng bằng `hang/DUNG_2211`). Các biến thể: `2011a` (2 cuda, cuda1 ≤ 2 job + chừa ≥ 1,3 GB thật), `2011b` (không dùng cuda0), `1811x/y/z` (cuda1 ≤ 1 / ≤ 2 / 0). Đổi runner: tạo tệp dừng của runner đang chạy → chờ dòng «DUNG» trong `hang/hang_doi_u.log` → chạy bản mới. `hang/` có sẵn `DUNG_A..Z` cũ — tệp dừng mới phải đặt tên chưa có.
- Long hay đổi quyền dùng cuda0 / cuda1 (cuda1 dùng chung): làm đúng lệnh mới nhất; huỷ job thì đưa lại `cho/` (LoRA `ssl_ft8` có checkpoint mỗi 200 bước, `FT8_CK_BUOC`).
- Giới hạn: ≤ 6 job, CPU ≤ 500 %, ghim nhân 20–26; job GPU phải chiếm VRAM ngay khi vào (`FT8_GIU_MB`).
- Luật lane: không đọc thư mục cấm (`_quarantine`, `nghe_vss*`, `gui_nghe_vss`, `p0_mo_sau_khi_nghe`); không học trên tập sửa tay / chỉ chấm; không sửa mã P0 / lane khác (chép sang thư mục riêng); không commit (Long commit); không gửi gì ra ngoài; 1 seed / 5 fold cho sàng lọc trừ khi Long cho phép khác (B3: 3 seed).
- Quota: team kitchen trần 2.000 GiB (`/var/lib/team-quota/status.json`); local md0 longvnm hard limit ~755–886 GB (đang ~440 GiB).

## 6. Phân việc (Long chốt 22/11)

**Phiên Claude/Fable tự làm, không cần hỏi Long** (thứ tự đề xuất):

| # | Việc | Nhắm | GPU | Ghi chú |
|---|---|---|---|---|
| 1 | **C3** — phân rã vu oan 5,6 % vi theo nguồn (ghép / xoá / kênh khác) | Req 4 vi | không | làm đầu tiên; cho biết phần nào thuộc P4 |
| 2 | **C1** — công thức B2 cho cột ghép vi (âm khó theo cơ chế vu oan vi) | 10g vi, Req 4 vi | cuda0 | 1 seed × 5 fold (luật); cổng đặt trước `BAO_C1.md` |
| 3 | **C2** — âm khó kênh gọi điện (app_goi / VoLTE / Zalo) cho cột xoá vi | nhóm điều kiện, 7b vi | cuda0 | cổng đặt trước `BAO_C2.md` |
| 4 | 10x vi / en (mốc xoá) | 10x | tuỳ | chưa có hướng riêng — xét lại sau C2 |
| 5 | Đóng gói sản phẩm (score.py / card / RTF 3 LoRA) | trước bàn giao | ít | Long chỉ duyệt kết quả |
| 6 | Giữ biên sát: 11g vi 0,810, Req 4 en 3,0 % | 11g, Req 4 | — | mọi cổng mới thêm mục chặn tụt hai số này |
| 7 | Soạn NHÁP báo P0 «7b vi không đạt ở 0,5 %» (C4) | 7b vi | không | chỉ soạn, KHÔNG gửi |

**Chỉ Long làm** (phiên sau không tự làm, chỉ nhắc):
1. **A1** — nghe 10 tệp thật đặt ngưỡng (`experts/P4/dem/N1120_TEP_THAT_DAU.md`).
2. **Commit + push** `experts/` + `CONTEXT.md` (RAID0, chưa có trong git).
3. **Gửi bất cứ gì cho P0** (báo C4, đề nghị loại tệp ngưỡng).
4. **Cho phép 3 seed** cho C1 / C2 (mặc định 1 seed).
5. **Đổi quyền GPU** (hiện: job mới chỉ cuda0).

**Không ai làm trực tiếp được:** tập sửa tay ≥ 60 % (tập chỉ chấm, cấm học) — chỉ lên gián tiếp qua C1 / C2.

## 7. Cập nhật tối 22/11 (sau vòng research; chi tiết CONTEXT #394–#402)

| Hướng | Kết quả | Tệp |
|---|---|---|
| C3 Req 4 vi | đóng: P4 góp 1,1–1,2 %; 16 / 32 tệp là `nen_cuc_bo_ky` do kênh 02 báo | `dem/N1122_C3_REQ4.md` |
| DAY_TB (DM3 / DM6 / DM3V) | trượt: 7b vi +0,055 nhưng en −0,017; chỉ-vi trượt bộ thực tế (vu oan ngoài miền) | `BAO_DAY_TB.md` |
| LOAI (lọc mép ghép) | bước 1 qua (AUC 0,935 / 0,950), bước 2 trượt (7b vi −0,040): dưới hoà vốn F1 | `BAO_LOAI.md` |
| RT đổi loại dòng | chết khi định giá (base rate 44 vs 595) | `BAO_LOAI.md` cuối |
| G6 (LoRA 6 s cột ghép) | bước 1 qua; G6T 10g vi +0,025, 7a +0,0125 nhưng vu oan +10 ⇒ trượt | `BAO_G6.md` |
| Bootstrap ô đã đạt | P(đạt): 7a vi 0,96 · 11g vi 0,88 · 7b en 0,95 · Req 4 en 0,50 | `dem/N1122_BS_GHEP.md` |
| A1 bằng chứng phổ + giả định | 6 / 13 tệp ngưỡng có vết rõ; trần A1: 7b vi 0,519, 10g vi 0,763 | `dem/N1122_A1_PHO.md`, `dem/N1122_A1_GIA_DINH.md` |
| **C2 tăng cường kênh (ĐANG CHẠY)** | cổng khai trước; `9g_10` tăng cường → `9g_20..24` học 5 fold | `BAO_C2.md` |
| C4 nháp báo P0 | soạn xong, CHƯA gửi | `NHAP_C4_P0.md` |

Việc tiếp sau khi C2 học xong: gộp OOF 4 LoRA → cột `h6w6b2m3k` → ghép thử 3 nền → thước cuối + cổng natvi → chấm dày bộ thực tế (`ft8_tt.py day`, `FT_TAG=_w6b2k`) → harness + cổng mục 4–7 của `BAO_C2.md`.
