# P4 — vòng 16/11 tối: dữ liệu đa dạng + bền ngoài thực tế

Long, 16/11: «phải học trên dữ liệu đa dạng thì cào thêm; cái nào sắp đạt thì tiếp tục; cần thêm data cho ổn định thì cào».

Đọc kèm `BRIEF.md` (cùng thư mục): mọi luật cứng ở đó vẫn áp dụng.

## Vì sao

Các requirement «đạt» (7a vi 0,803, 7a en 0,859, 10g en 0,806, Req 11) chỉ đo trên tệp ngắn tự tạo natvi / naten. Bộ thử thực tế (nền cũ `vft4v`, 12/11, `experts/P4/dem/MOPHONG_vft4v_*.md`, `TEP_DAI_*`) ở ngân sách 0,5 %:

| bộ | vi thay / chèn / xoá | en thay / chèn / xoá |
|---|---|---|
| tệp dài 1–10 phút | 8 / 6 / 0 % | 63 / 84 / 0 % (vu oan 16 %) |
| kênh ứng dụng giả lập | 29 / 36 / 6 % | 60 / 66 / 13 % |
| vang trước khi sửa | 15 / 8 / 0 % | 56 / 54 / 10 % |
| ghép khác bản ghi (catlang B) | 21 / 16 / 3 % | 10 / 15 / 2 % |

Vu oan tệp thật ngoài: ICSI en 8 %.

Bản tinh chỉnh LoRA w2v-BERT (`ssl_ft`) học trên tệp sạch: bắt mối xoá qua vang 0,3 / 0,6 / 1,0 s chỉ còn vi ×0,19 / 0,10 / 0,00 mức gốc.

Lần học thêm dữ liệu cào trước (CONTEXT #274) bị chấm trên natvi, nên «không lãi» là chấm sai thước.

Agent `thuc_te` đang chạy lại bộ thử thực tế cho TR3 / W2BE. Báo cáo: `BAO_thuc_te.md`; mã: `experts/P4/n1116/thuc_te/`. Dùng harness của nó làm thước thực tế.

## Cổng nhận MỚI (áp dụng từ vòng này)

Một bản chỉ được nhận nếu thoả ĐỦ cả hai điều kiện:

1. **Thước cuối natvi / naten** (`tc.py --thuoc cuoi`, 3 seed): không tụt so với ứng viên hiện tại.
   - 7a vi giảm không quá 0,005;
   - 7b không giảm quá 0,01;
   - vu oan ≤ +1.
2. **Bộ thử thực tế** (harness `thuc_te`, cùng ngưỡng «tệp thật gốc fold khác», 0,5 %/kênh):
   - không bộ nào tụt quá 2 điểm %;
   - vu oan tệp thật ngoài không tăng;
   - và có cải thiện rõ ở ít nhất một nhóm mục tiêu: tệp dài, kênh ứng dụng hoặc vang. Chỉ tiêu P0 là ≥ 0,60 × mức gốc.

Đặt cổng chi tiết TRƯỚC khi xem số, ghi vào báo cáo.

## Luật cào (P0; CONTEXT §15, `lanes/DU_LIEU.md` §6.1 §7, `lanes/CHUNG.md` §2.8)

- **Chuỗi cào:** đi đúng chuỗi `v6/scrape` của hệ thống, chạy từ bản xuất chỉ đọc `VoiceAudit_dl/he_thong_p2/`. Trạng thái nằm ở `he_thong_p2/data/scrape/`. Không tự viết bộ cào khác định dạng.
- **Giấy phép:** chỉ CC BY / BY-SA / CC0, kiểm **từng video**.
- **YouTube:**
  - chỉ kênh không chuyên;
  - không tôn giáo, trẻ em, trường phổ thông;
  - không truyền hình hoặc kênh «Official»;
  - không bản lồng tiếng / Vietsub;
  - không cookie.
- **Ghi nguồn:** ghi url / kênh / giấy phép từng tệp. Kênh mới tự thêm vào whitelist riêng, ghi lý do chọn vào thẻ bộ.
- **Không dùng:**
  - 11 kênh `longvi` (`supplement/kenh_tap_cham_long.md`, 47 kênh tập chấm);
  - kênh có `crc32("yt:<id>") % 5 == 0`: đó là tập khoá.
- **Tập chấm (CHỈ chấm, không học, không trùng kênh / người):**
  - `p4_that_ngoai_*` (vlsp, fosd, yodas2, icsi, cven, cvvi, datahive);
  - `p4_tepdai_dev_*`, `p4_suatay_*`, `p4_dieukien*`, `p4_vangtruoc`, `p4_catlang_*`, `p4_xoakhop_mophong`, `amilong` (30 tệp tập khoá).
- **Kho mở ngoài YouTube:** chỉ nhận Apache / MIT / BSD / CC BY / CC0, **không NC**. Ví dụ VOiCES (CC BY 4.0), RIR OpenSLR 26 / 28 (Apache 2.0), BUT ReverbDB (CC BY 4.0). VIVOS, GigaSpeech2 và mọi bộ NC đều **không** dùng.
- **Dữ liệu:**
  - nội bộ, không phát tán;
  - không gửi âm thanh lên API ngoài;
  - không học trên tập sửa tay;
  - dữ liệu P0_1311 không phân phối lại.
- **Bộ mới:** id có tiền tố riêng; `python -m v6.data.kiem_bo <manifest> --moi` phải ĐẠT, và chạy `python -m v6.data.lockbox check <manifest>`.
- **Đĩa:** NAS còn khoảng 760 GB. Agent cào giữ ≤ 120 GB, agent học ≤ 60 GB.

## Tài nguyên có sẵn (đọc mã trước khi viết mới)

- **Bộ sinh:**
  - `experts/P4/sinh_tep_dai.py` (tệp dài, `--loai`, `--moi-tep`);
  - `experts/P4/sinh_dieu_kien_kenh.py`;
  - `experts/P4/sinh_hoc_bien.py`;
  - `experts/P4/rir_day.py`;
  - `v6/phone/channels.py` (kênh ứng dụng giả lập);
  - `VoiceAudit_dl/ffmpeg_static` (codec).
- **Bộ cào cũ của lane:**
  - mã `experts/P4/cao_1113/{cao_vi_dai, cao_en_dai, cao_vi_hoithoai}`;
  - bộ `data_labels/v6/p4_cao_*`, `p4_hn_vi`, `p4_hoc_*` (kênh, tepdai_vi, khacnguoi…).
- **Mô hình:** w2v-BERT 2.0 tinh chỉnh LoRA, mã `experts/P4/n1116/ssl_ft/{ssl_ft.py, h6ft.py}`. Mức hiện có: AUC (a) vi 0,936; hợp bắt 0,343.
- **Cấm mở:**
  - `experts/P4/nghe_vss*`, `experts/P4/bo_nghe_vss.py`;
  - `*/_quarantine/`;
  - `VoiceAudit_dl/gui_nghe_vss/`, `VoiceAudit_dl/p0_mo_sau_khi_nghe/`.

## Bổ sung 17/11 19:00 (bắt buộc với mọi agent mới)

- **Quota NAS đã đầy 2 lần** (02:17 và 18:21 17/11), làm chết job và để lại tệp ghi dở. Vì vậy:
  - Cache mỗi agent **≤ 30 GB**.
  - Không giữ bản trung gian lớn khi không cần.
  - Ghi checkpoint theo kiểu ghi tạm rồi đổi tên, để không có tệp ghi dở.
  - Thấy `Errno 122` thì dừng, không thử lại liên tục.
- **Phiên điều phối có thể chết bất kỳ lúc nào, và agent chết theo.**
  - Mọi bước dài (học, chấm, `ghep_thu`, `tc`, bảng) phải là job xích `# DEP` trong hàng đợi, tự chạy tới tệp bảng kết quả. Luật dừng của cổng cũng nằm trong job.
  - Ghi chuỗi job và lệnh chạy tay vào BAO sau mỗi bước.
- **Hai hàng đợi:**
  - cuda0: `experts/P4/dem/hang/cho/`, tối đa 4 job GPU.
  - cuda1: `experts/P4/dem/hang/cho1/`, tối đa 3 job, chỉ nhận job GPU.
  - Chung trần CPU 700 %, ghim nhân 20–26.
- **Ứng viên hiện tại: MEPD_FTBE.**
  - MEPD: cột 0 có đỉnh phụ mép kia (`experts/P4/n1116/mep_ghep/`).
  - FTBE: cột xoá gồm H6 và LoRA w2v-BERT (`experts/P4/n1116/ssl_ft/`), đã xác nhận 3 seed thật (`experts/P4/dem/N1116_FTBE3.md`):
    - 7b vi 0,462, 7b en 0,617;
    - 11g vi 0,810 (MEPD);
    - 7a vi 0,803.
- **Bộ thực tế** (`experts/P4/dem/N1116_THUC_TE.md`; harness `experts/P4/n1116/thuc_te/`) cho TR3 / FTBE:
  - tệp dài vi: xoá 0 %, ghép 38 / 28 %;
  - catlang B en: thay 0 %, chèn 27 %;
  - zalo tin nhắn ×0,5;
  - xoá khớp mô phỏng ×0,2–0,4;
  - sửa tay Claude: vi 38 / 38 / 19 %, en 54 / 63 / 44 % (chỉ tiêu 60 %);
  - sửa tay mô phỏng: ×0,2–0,45.
- **Dữ liệu cào đã qua kiem_bo** (`lanes/P4/moi_1116/BAO_cao_da_dang.md`):
  - `p4_dd_tepdai_vi`: 352 tệp, 53 kênh;
  - `p4_dd_tepdai_en`: 660 tệp, 79 kênh;
  - `p4_dd_tepdai_en_earn`;
  - `p4_dd_dk_vi`, `p4_dd_dk_en_earn` (sửa rồi qua vang thật / kênh / nén);
  - `p4_dd_voices`;
  - `p4_dd_dk_en`: đang sinh lại.
  - RIR thật ở `experts/P4/cache/n1116_cao_da_dang/rir_that.npz`.
