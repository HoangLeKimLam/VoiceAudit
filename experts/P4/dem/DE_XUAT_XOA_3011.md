# Đề xuất xoá quota VoiceAudit — 30/11/2026 (CHƯA duyệt, CHƯA xoá gì)

Danh sách từng tệp + byte: `experts/P4/dem/DE_XUAT_XOA_3011.tsv` (cột: nhóm, byte, đường dẫn tuyệt đối; nhóm D2 ghi theo thư mục).
Quota lúc quét (`/var/lib/team-quota/status.json`, 30/11 09:15): longvnm **849 GB** = local 472 + guest (NAS GuestShare) 376 + nas (AIClub) 1,2; trần mỗi người 537 GB (500 GiB); team kitchen 2.128 / 2.147 GB.
VoiceAudit chiếm ≈ 669 GB: local `VoiceAudit_longvnm` 354 + `VoiceAudit_dl` 40; NAS `VoiceAudit_longvnm` 227 + `VoiceAudit_dl` 49.

**Thứ tự:** anh push bundle + tải các zip trong `VoiceAudit_dl/nop/` về trước → duyệt nhóm nào → tôi ghi `DA_XOA_<ngày>.txt` + dòng CONTEXT **rồi mới xoá** → kiểm lại gói (`build.py kiem`, sha256 MANIFEST) sau khi xoá.

## 1. Đề xuất

| Nhóm | Ở đâu | Dung lượng | Là gì | Mất gì nếu xoá |
|---|---|---|---|---|
| **A1** | local `experts/P4/cache/` 9 thư mục: `n1111_q07_dieukien` 5,3, `n1111_q10_m2` 3,4, `n1126_b1` 2,1, `n1112_r1_ghep_vi` 1,4, `n1118_nen_cuc_bo` 1,3, `n1011_k04_kenh` 1,0, `n1111_q01_7a_vi` 0,9, `n1111_m08_kenh` 0,7, `n1111_q11_distill` 0,3 | 16,4 GB (13 425 tệp) | cache của các hướng ĐÃ ĐÓNG (q07 zipaug — TR3 thay từ 15/11; Q10 M2; B1 trượt 27/11 #427; R1; chẩn đoán nền cục bộ #327; K04; Q01; M08 trượt #191; Q11) | không gì của ứng viên: không mã nào trong chuỗi ứng viên / h6i8_v1 / verify_v1 / gói đọc các thư mục này (đã grep); số liệu còn trong BAO_* / N11xx_*.md |
| **A2** | local `.tmp_v6/cache/boundary_oof_gt_p4_<bản>_*_ns005.pkl` của 11 bản đóng: w6b4vbe, w6b1be, ls1, kcl, kc, dm3l, dm3, dl, db4vv, db4vlv, w6b2m3_baglg | 2,6 GB (31 tệp) | bound `ghep_thu` của B4V, B1, LS, KC, DM3L, DL, S2 (đều đóng) | dựng lại được bằng `ghep_thu` từ OOF; GIỮ w6b2m3, w6b2m3_nomep, ge_fbgme3f3, w6b2m3_g6nt, p4_ghep_xoa_v1 |
| **A3** | local `VoiceAudit_dl/nop/*2911*` | 0,05 GB | tệp nộp 29/11 (bản không MEPD) | đã thay bằng bản 30/11 (bundle 30/11 chứa cả hai commit cũ) |
| **B** | local 12 tệp đặc trưng: `n1116_ft_ben/{f12_,}{au_xoa,cl_ghep,au_ghep,cl_moi,au_moi}.npy`, `n1116_ssl_ft/f12.npy`, `n1116_ssl_ghep/f_w2vbert.npy` | **85,2 GB** | đặc trưng w2v-BERT trích sẵn + đoạn tăng cường, CHỈ để HỌC LẠI LoRA `bg` và MEPD; vừa sinh lại 29–30/11 cho bản cuối, bản cuối đã học xong | học lại bg / MEPD phải sinh lại: ≈ 3,5 h GPU + 3 h CPU theo `p4_ghep_xoa_v1/hoc_cuoi/9c1_20…34`. KHÔNG ảnh hưởng chấm / `score.py` (tính đặc trưng từ wav) / W6B2 (học online). Giữ mô hình + OOF trong 3 thư mục này (1,1 GB) |
| **C** | local `VoiceAudit_dl/.cache/hf/hub/` 7 mô hình: xls-r-1b 3,6, whisper-large-v3-turbo 1,6, xlm-roberta-base 1,1, PhoWhisper-small 0,9, AST 0,7, wavlm-base-plus(-sv) 0,8 (04/12: rút w2v-base-vi-250h và w2v-base-960h — dùng cho căn chỉnh CTC, việc 4 của P0) | 9,1 GB | mô hình nền HF chỉ công cụ cào / sinh dữ liệu (`cao_1113`, `cao_da_dang`) và hướng đóng (ssl_lon xlsr1b, r2, m03, r1) dùng | tải lại từ HF khi cần chạy lại các công cụ đó. GIỮ w2v-bert-2.0, Gustking, whisper-small, `tts/`, `zipformer-vi` |
| **D1** | NAS: tệp CHỈ NAS có (rsync so 30/11), trừ `.git` (giữ để bản git dự phòng NAS không hỏng) | 23,4 GB | 97 bound của 37 bản đóng (8,1), 24 tệp cache local đã xoá có duyệt 24/11 (6,6), bộ đệm uv đã xoá local 24/11 (8,6), job / log cũ, pycache `.venv` cũ | không gì: đã đối chiếu từng tệp (§2) |
| **D2a** | NAS `VoiceAudit_longvnm/{.venv, .hf_cache, .tmp_v6, experts/P4/cache}`, `VoiceAudit_dl/.cache` (chứa gần hết D1, trừ vài tệp KB) | 104 GB | bản dự phòng phần sinh lại / tải lại được (venv, bộ đệm HF, cache thí nghiệm) | mất bản dự phòng của cache (mô hình theo fold của ứng viên vẫn ở local) |
| **D2b** | NAS `VoiceAudit_longvnm/{data_labels, experts/P4/oof, experts/P4/h6i8_v1}`, `VoiceAudit_dl/{e4_ngoai, models_ngoai, he_thong_p2}` | 169 GB | bản dự phòng phần KHÓ thay (bộ dữ liệu P4 sinh từ dữ liệu cào — raw cào đã xoá 26/11 —, OOF thành phần) | **mất bản dự phòng duy nhất**: ổ local md0 là RAID0; nếu md0 hỏng thì chỉ còn git + các zip anh đã tải |

**Phương án** (sau khi anh tải các zip về; số là ước):

| Phương án | Xoá | Còn lại | So trần 537 GB |
|---|---|---|---|
| 1 — giữ dự phòng NAS phần khó thay | A + B + C + D1 + D2a ≈ 219 GB | ≈ 633 GB | vẫn vượt ≈ 96 GB |
| 2 — bỏ hẳn dự phòng NAS VoiceAudit | phương án 1 + D2b ≈ 388 GB | ≈ 463 GB | dưới trần |
| 1 + minhnht chuyển `ws/minhnht` đi (§4) | ≈ 305 GB | ≈ 547 GB | sát trần |

Khuyến nghị của tôi: **phương án 1 ngay** (không mất gì không thay được). D2b anh quyết: hoặc nhận rủi ro RAID0, hoặc chép phần khó thay ra chỗ khác ngoài quota trước.

**Lưu ý khi xoá NAS `data_labels`:** trong đó có `data_labels/v6/_quarantine/` (thư mục cấm, KHÔNG nằm trong quét / đề xuất) — lệnh xoá phải loại trừ nó; các thư mục cấm khác (`nghe_vss*`, `bo_nghe_vss.py`, `gui_nghe_vss/`, `p0_mo_sau_khi_nghe/`) cũng không nằm trong danh sách.

## 2. Đã kiểm

- **NAS không có gì local thiếu:** `rsync -a -n -u` NAS → local cho cả `VoiceAudit_longvnm` và `VoiceAudit_dl` (loại thư mục cấm): 0 tệp NAS mới hơn local (trừ 4 tệp nộp 29/11 chỉ khác mtime, `cmp` trùng byte); tệp chỉ NAS có = D1 + 3 tài liệu: `HUONG_FABLE_2611.md` (trùng byte bản trong git), `P4_tra_loi_2511.md` (1,3 KB — **đã chép về local**, trùng byte), ref git `main` / `origin/lane/p3` + 33 object (đều có trong kho local: ref đã gói vào packed-refs, object trong pack).
- **Không lấn vào gói:** không tệp nào trong danh sách là nguồn của `p4_ghep_xoa_v1/weights/MANIFEST.json`; không tệp nào có link cứng (xoá là giải phóng đúng byte).
- **Không lấn vào chuỗi ứng viên:** grep mọi mã của chuỗi (kh, ge, doi, tt, bao, ft_ben, ssl_ft8, zc, a1 / a2z, x1, giai_ma_hoc, wx, kenh_cap_dai, on_dinh, h6i8_v1, verify_v1, common) — không tham chiếu thư mục nào ở A1.
- Mỗi bản ở A2 đã đóng theo CONTEXT / `dem/N1124_*_TC.md`.

## 3. KHÔNG đề xuất (giữ)

`experts/P4/oof/` (19 GB, đầu vào chuỗi ứng viên + hồ sơ thí nghiệm), mô hình theo fold của ứng viên (`n1111_m01_nen_vi`, `n1111_q03_xoa_tvien`, `n1115_tr_zip`, `n1118_vong/ft8`, `n1115_dong_goi`, `.tmp_v6/cache/ft_*`) — cần để kiểm `score.py` khớp OOF; `n1113_x1_cao`, `n1120_b2`, `n1116_thuc_te`, `n1126_kiem`, `n1117_ket_hop`; `data_labels/` local (bộ dữ liệu, bộ thực tế), `data/` local (VOiCES, MUSAN, RIR, tệp cào được trỏ tới); `.venv`, `.hf_cache` (HF_HOME của P0); `thay_nguoi_nghe_may`, `lora` (chưa rõ — giữ); mọi thư mục cấm.

## 4. Ngoài dự án (chỉ nêu, không đề xuất)

- NAS `ws/minhnht/work` **86 GB của minhnht** nằm trong guest của anh (tính vào quota anh) — nhờ minhnht chuyển / xoá.
- local `MVA2027` 78 GB, NAS `hf_cache_big` 10 GB, `olpai26_finalround?` 2,5 GB.
- Zip vừa tạo trong `VoiceAudit_dl/nop/` (2,3 GB): xoá được sau khi anh tải về.
