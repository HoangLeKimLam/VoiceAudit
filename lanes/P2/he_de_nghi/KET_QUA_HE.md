# Hệ đề nghị của P2: cổng riêng kênh 03 + đầu cả tệp học cặp — THĂM DÒ (GPU fp32)

Sinh bởi `lanes/P2/he_de_nghi/he.py`. Mọi điểm chọn theo luật đặt trước, chỉ trên tập dev (OOF tự nhiên + bộ cào cũ không giữ riêng): Req 4 tự nhiên ≤ 3 % và vu oan bộ cào cũ ≤ 8 %, lấy trung bình Req 2 của hai tập cao nhất.
**Không mù:** ý «cổng chỉ lọc kênh 03» rút ra từ chính 47 nhóm này hôm 15/12; ý «cổng kênh đoạn» thêm ngày 18/12, sau khi xem kết quả lượt 17/12 và `KET_QUA_CONG_CU_LA.md`. Các mô hình và ngưỡng chưa từng thấy 47 **nhóm kênh** này.

AUC của cổng (47 nhóm en mới · natvi · naten): đầu cũ 0,884 · 0,848 · 0,936; đầu mới 0,895 · 0,855 · 0,939.
**Đọc số cho đúng:**
- Cổng và đầu mới học trên bản sửa làm bằng **cùng bộ công cụ** P2 đã dùng để làm bản sửa của 47 nhóm; đầu cũ thì không. Phần tăng «bắt bản sửa» vì vậy có thể lạc quan với công cụ lạ.
- Bộ cào cũ có mặt trong dữ liệu học của cổng và đầu mới (luôn ngoài fold) và trong quần thể ngưỡng «max», nên cột «cào cũ» ở bảng 1 và 3 không công bằng tuyệt đối giữa các họ. Mốc so chính là 47 nhóm ở bảng 2.
- Lưới «không cổng» có 576 điểm, lưới «có cổng» 864 điểm.
- Tự nhiên giải mã bằng `fuse9` (không lencal, không luật hồ sơ); ghi âm ngoài đời giải mã như sản phẩm (có cả hai). Hai loại số không so trực tiếp với nhau.

## 1. Điểm chọn và số trên tập dev

| Ngôn ngữ | Họ | Số điểm đạt ràng buộc | Điểm chọn | Req 4 tự nhiên | Req 2 tự nhiên | Vu oan cào cũ | Bắt cào cũ |
|---|---|---|---|---|---|---|---|
| vi | mốc: đầu cũ, không cổng | 21 | f03 0,125 % · freg 1 % · fh 1 % · ngưỡng «max» | 2,9 % | 41,1 % | 3,9 % | 39,4 % |
| vi | đầu cũ, cổng mọi kênh | 37 | f03 1 % · freg 1 % · fh 4 % · ngưỡng «max» + cổng 97 % | 2,9 % | 33,1 % | 0,8 % | 19,4 % |
| vi | đầu cũ, cổng riêng 03 | 6 | f03 1 % · freg 0,5 % · fh 0,25 % · ngưỡng «max» + cổng 03 97 % | 2,9 % | 37,1 % | 2,1 % | 30,1 % |
| vi | đầu mới, không cổng | 14 | f03 0,125 % · freg 0,125 % · fh 2 % · ngưỡng «max» | 2,9 % | 36,1 % | 7,6 % | 40,3 % |
| vi | đầu mới, cổng mọi kênh | 68 | f03 1 % · freg 3 % · fh 2 % · ngưỡng tự nhiên + cổng 97 % | 2,9 % | 34,9 % | 1,8 % | 25,8 % |
| vi | đầu mới, cổng riêng 03 | 3 | f03 1 % · freg 0,5 % · fh 0,125 % · ngưỡng «max» + cổng 03 97 % | 2,9 % | 38,4 % | 1,4 % | 32,4 % |
| vi | đầu cũ, cổng kênh đoạn | 8 | f03 1 % · freg 1 % · fh 0,25 % · ngưỡng «max» + cổng kênh đoạn 97 % | 2,9 % | 36,0 % | 2,1 % | 27,5 % |
| vi | đầu mới, cổng kênh đoạn | 8 | f03 1 % · freg 1 % · fh 0,125 % · ngưỡng «max» + cổng kênh đoạn 97 % | 2,9 % | 37,4 % | 1,4 % | 30,6 % |
| en | mốc: đầu cũ, không cổng | 84 | f03 1 % · freg 1 % · fh 0,5 % · ngưỡng «max» | 2,6 % | 58,5 % | 7,6 % | 64,7 % |
| en | đầu cũ, cổng mọi kênh | 350 | f03 8 % · freg 3 % · fh 2 % · ngưỡng tự nhiên + cổng 97 % | 2,9 % | 66,6 % | 7,0 % | 64,3 % |
| en | đầu cũ, cổng riêng 03 | 64 | f03 4 % · freg 1 % · fh 0,25 % · ngưỡng «max» + cổng 03 97 % | 2,9 % | 65,2 % | 7,6 % | 65,5 % |
| en | đầu mới, không cổng | 0 | không có | — | — | — | — |
| en | đầu mới, cổng mọi kênh | 268 | f03 4 % · freg 1 % · fh 4 % · ngưỡng tự nhiên + cổng 97 % | 2,9 % | 68,3 % | 7,6 % | 71,8 % |
| en | đầu mới, cổng riêng 03 | 0 | không có | — | — | — | — |
| en | đầu cũ, cổng kênh đoạn | 75 | f03 4 % · freg 1 % · fh 0,25 % · ngưỡng «max» + cổng kênh đoạn 97 % | 2,9 % | 64,8 % | 7,0 % | 65,5 % |
| en | đầu mới, cổng kênh đoạn | 0 | không có | — | — | — | — |

## 2. Tiếng Anh: nhóm kênh chưa thấy (47 nhóm, 373 tệp thật, 1298 bản sửa; bỏ 9 tệp hệ thống nhận là tiếng Việt)

| Họ | Vu oan | Bắt bản sửa | Đúng cả nhãn | Req 1 | Req 3 |
|---|---|---|---|---|---|
| mốc: đầu cũ, không cổng | 7,0 % | 54,6 % | 53,6 % | 0,636 | 96,5 % |
| đầu cũ, cổng mọi kênh | 6,2 % | 61,2 % | 57,5 % | 0,662 | 97,2 % |
| đầu cũ, cổng riêng 03 | 8,0 % | 60,2 % | 57,3 % | 0,658 | 96,3 % |
| đầu mới, cổng mọi kênh | 6,4 % | 65,9 % | 62,4 % | 0,698 | 97,3 % |
| đầu cũ, cổng kênh đoạn | 8,0 % | 59,9 % | 57,1 % | 0,657 | 96,3 % |

Hiệu ghép cặp so với mốc (khoảng 95 % theo nhóm kênh):

| Họ | Bắt bản sửa | Vu oan |
|---|---|---|
| đầu cũ, cổng mọi kênh | +6,6 điểm (+3,4 đến +9,6) | -0,8 điểm (-4,0 đến +2,5) |
| đầu cũ, cổng riêng 03 | +5,5 điểm (+3,4 đến +7,8) | +1,1 điểm (-0,8 đến +3,1) |
| đầu mới, cổng mọi kênh | +11,2 điểm (+8,0 đến +14,5) | -0,5 điểm (-4,3 đến +2,8) |
| đầu cũ, cổng kênh đoạn | +5,2 điểm (+3,0 đến +7,6) | +1,1 điểm (-0,8 đến +3,1) |

Bắt bản sửa cao nhất ở **cùng trần vu oan** trên 47 nhóm (chọn thẳng trên tập đo nên lạc quan như nhau cho mọi họ; chỉ dùng để so các họ):

| Trần vu oan | mốc: đầu cũ, không cổng | đầu cũ, cổng mọi kênh | đầu cũ, cổng riêng 03 | đầu mới, không cổng | đầu mới, cổng mọi kênh | đầu mới, cổng riêng 03 | đầu cũ, cổng kênh đoạn | đầu mới, cổng kênh đoạn |
|---|---|---|---|---|---|---|---|---|
| ≤ 4,5 % | 53,5 % | 58,4 % | 53,6 % | 60,2 % | 62,5 % | 60,6 % | 52,6 % | 60,4 % |
| ≤ 6,5 % | 59,9 % | 63,2 % | 61,6 % | 66,9 % | 66,6 % | 66,6 % | 61,4 % | 66,4 % |
| ≤ 8,0 % | 63,1 % | 66,5 % | 62,6 % | 68,0 % | 70,5 % | 68,3 % | 62,3 % | 67,9 % |
| ≤ 10,0 % | 65,1 % | 70,4 % | 67,7 % | 68,0 % | 73,1 % | 73,0 % | 67,5 % | 72,8 % |

| Loại sửa | mốc: đầu cũ, không cổng | đầu cũ, cổng mọi kênh | đầu cũ, cổng riêng 03 | đầu mới, cổng mọi kênh | đầu cũ, cổng kênh đoạn |
|---|---|---|---|---|---|
| giong_toan_cuc (185) | 45,9 % | 38,9 % | 43,8 % | 50,8 % | 43,8 % |
| giong_cuc_bo (186) | 60,8 % | 78,5 % | 62,9 % | 80,1 % | 61,8 % |
| nen_toan_cuc (181) | 30,4 % | 15,5 % | 29,3 % | 27,1 % | 28,7 % |
| nen_cuc_bo (187) | 65,2 % | 75,4 % | 69,0 % | 78,1 % | 69,0 % |
| xoa_loi (187) | 39,6 % | 51,3 % | 48,1 % | 54,0 % | 48,1 % |
| ghep_thay (184) | 72,8 % | 85,3 % | 85,3 % | 85,9 % | 85,3 % |
| ghep_chen (188) | 67,0 % | 82,4 % | 81,9 % | 84,0 % | 81,4 % |

## 3. Chọn lồng theo fold (chọn trên các fold khác, đo trên fold còn lại)

Bớt lạc quan do chọn điểm (ngưỡng của mỗi fold vẫn tính trên các fold khác, gồm cả fold đo; fold không có điểm đạt tính là không báo tệp nào); riêng tiếng Việt đây là số đáng tin nhất vì không có tập sạch.

| Ngôn ngữ | Họ | Req 4 tự nhiên | Req 2 tự nhiên | Vu oan cào cũ | Bắt cào cũ | Fold không có điểm đạt |
|---|---|---|---|---|---|---|
| vi | mốc: đầu cũ, không cổng | 6,8 % | 46,7 % | 5,9 % | 37,5 % | — |
| vi | đầu cũ, cổng mọi kênh | 13,1 % | 45,9 % | 0,6 % | 8,1 % | 2, 4 |
| vi | đầu cũ, cổng riêng 03 | 7,9 % | 43,0 % | 0,6 % | 11,7 % | 2, 4 |
| vi | đầu mới, không cổng | 7,0 % | 41,8 % | 1,2 % | 22,5 % | 2 |
| vi | đầu mới, cổng mọi kênh | 7,4 % | 45,5 % | 1,8 % | 24,6 % | — |
| vi | đầu mới, cổng riêng 03 | 7,4 % | 45,1 % | 1,0 % | 21,2 % | 2 |
| vi | đầu cũ, cổng kênh đoạn | 11,3 % | 42,6 % | 0,6 % | 10,6 % | 2, 4 |
| vi | đầu mới, cổng kênh đoạn | 7,6 % | 44,0 % | 1,0 % | 20,3 % | 2 |
| en | mốc: đầu cũ, không cổng | 4,0 % | 60,3 % | 11,5 % | 65,5 % | — |
| en | đầu cũ, cổng mọi kênh | 3,7 % | 65,5 % | 10,8 % | 64,3 % | — |
| en | đầu cũ, cổng riêng 03 | 3,4 % | 62,9 % | 10,8 % | 65,9 % | — |
| en | đầu mới, không cổng | 1,1 % | 15,7 % | 10,8 % | 35,3 % | 0, 1, 2, 4 |
| en | đầu mới, cổng mọi kênh | 3,4 % | 66,8 % | 8,3 % | 72,2 % | — |
| en | đầu mới, cổng riêng 03 | 1,1 % | 16,2 % | 10,8 % | 34,9 % | 0, 1, 2, 4 |
| en | đầu cũ, cổng kênh đoạn | 3,7 % | 65,3 % | 12,1 % | 67,5 % | — |
| en | đầu mới, cổng kênh đoạn | 0,8 % | 16,9 % | 8,3 % | 35,3 % | 0, 1, 2, 4 |

## 4. Tập tự nhiên, giải mã `fuse9` ở điểm chọn

| Ngôn ngữ | Họ | Req 1 | Req 2 | Req 3 | Req 4 | Req 11 IoU |
|---|---|---|---|---|---|---|
| vi | mốc: đầu cũ, không cổng | 0,501 | 41,1 % | 98,6 % | 2,9 % | 0,636 |
| vi | đầu cũ, cổng mọi kênh | 0,429 | 33,1 % | 98,3 % | 2,9 % | 0,661 |
| vi | đầu cũ, cổng riêng 03 | 0,467 | 37,1 % | 98,5 % | 2,9 % | 0,642 |
| vi | đầu mới, không cổng | 0,463 | 36,1 % | 98,5 % | 2,9 % | 0,570 |
| vi | đầu mới, cổng mọi kênh | 0,437 | 34,9 % | 98,4 % | 2,9 % | 0,701 |
| vi | đầu mới, cổng riêng 03 | 0,479 | 38,4 % | 98,5 % | 2,9 % | 0,642 |
| vi | đầu cũ, cổng kênh đoạn | 0,456 | 36,0 % | 98,4 % | 2,9 % | 0,661 |
| vi | đầu mới, cổng kênh đoạn | 0,470 | 37,4 % | 98,5 % | 2,9 % | 0,662 |
| en | mốc: đầu cũ, không cổng | 0,644 | 58,5 % | 99,1 % | 2,6 % | 0,675 |
| en | đầu cũ, cổng mọi kênh | 0,680 | 66,6 % | 99,1 % | 2,9 % | 0,799 |
| en | đầu cũ, cổng riêng 03 | 0,682 | 65,2 % | 99,1 % | 2,9 % | 0,726 |
| en | đầu mới, cổng mọi kênh | 0,702 | 68,3 % | 99,1 % | 2,9 % | 0,785 |
| en | đầu cũ, cổng kênh đoạn | 0,679 | 64,8 % | 99,1 % | 2,9 % | 0,728 |

## 5. Vu oan theo cơ chế lành tính (đích ≤ 8 % mỗi cơ chế)

Bộ lành tính ghép cặp (26/11), bỏ nhóm giữ riêng. Các bản gốc được lấy từ bộ cào cũ và **ít nhóm**, nên mỗi ô dao động lớn. Gộp vi + en, mỗi tệp chấm theo điểm chọn của ngôn ngữ nó.

| Điều kiện (số tệp) | mốc: đầu cũ, không cổng | đầu cũ, cổng mọi kênh | đầu cũ, cổng riêng 03 | đầu mới, cổng mọi kênh | đầu cũ, cổng kênh đoạn |
|---|---|---|---|---|---|
| goc (36) | 11,1 % | 5,6 % | 11,1 % | 8,3 % | 8,3 % |
| aac_32 (36) | 11,1 % | 11,1 % | 11,1 % | 11,1 % | 11,1 % |
| aac_64 (36) | 11,1 % | 5,6 % | 11,1 % | 8,3 % | 8,3 % |
| agc (35) | 8,6 % | 5,7 % | 8,6 % | 5,7 % | 8,6 % |
| amrnb_12 (6) | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| amrwb_23 (36) | 8,3 % | 11,1 % | 5,6 % | 13,9 % | 8,3 % |
| cat_dau_cuoi (36) | 11,1 % | 8,3 % | 8,3 % | 8,3 % | 8,3 % |
| cong_on (36) | 5,6 % | 5,6 % | 5,6 % | 5,6 % | 5,6 % |
| eq (36) | 11,1 % | 5,6 % | 8,3 % | 5,6 % | 5,6 % |
| g711_8k (5) | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| hpf_100 (36) | 8,3 % | 5,6 % | 8,3 % | 5,6 % | 5,6 % |
| hpf_300 (36) | 8,3 % | 5,6 % | 5,6 % | 8,3 % | 5,6 % |
| lap_aac64_opus24 (36) | 8,3 % | 5,6 % | 8,3 % | 5,6 % | 8,3 % |
| lap_mp3_64_x3 (36) | 11,1 % | 5,6 % | 11,1 % | 5,6 % | 8,3 % |
| lap_opus24_x2 (36) | 8,3 % | 5,6 % | 8,3 % | 5,6 % | 8,3 % |
| loudnorm (36) | 11,1 % | 5,6 % | 11,1 % | 8,3 % | 8,3 % |
| mp3_32 (36) | 11,1 % | 11,1 % | 11,1 % | 11,1 % | 8,3 % |
| mp3_64 (36) | 11,1 % | 5,6 % | 11,1 % | 5,6 % | 8,3 % |
| opus24_dtx (36) | 8,3 % | 5,6 % | 5,6 % | 5,6 % | 5,6 % |
| opus_12 (36) | 11,1 % | 8,3 % | 5,6 % | 8,3 % | 5,6 % |
| opus_24 (36) | 8,3 % | 5,6 % | 8,3 % | 5,6 % | 8,3 % |
| opus_48 (36) | 8,3 % | 8,3 % | 11,1 % | 8,3 % | 11,1 % |
| rot_goi_2 (36) | 5,6 % | 5,6 % | 2,8 % | 2,8 % | 5,6 % |
| rot_goi_5 (36) | 13,9 % | 13,9 % | 16,7 % | 13,9 % | 16,7 % |
| rs_44k (36) | 11,1 % | 5,6 % | 11,1 % | 5,6 % | 8,3 % |
| rs_8k (5) | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0,0 % |
| tam_dung (36) | 19,4 % | 11,1 % | 13,9 % | 11,1 % | 13,9 % |
| toc_m5 (36) | 11,1 % | 11,1 % | 13,9 % | 13,9 % | 11,1 % |
| toc_p5 (36) | 8,3 % | 8,3 % | 11,1 % | 11,1 % | 8,3 % |
| vol_m6 (36) | 11,1 % | 5,6 % | 11,1 % | 8,3 % | 8,3 % |
| vol_p6 (36) | 11,1 % | 5,6 % | 11,1 % | 8,3 % | 8,3 % |
| **Số điều kiện đạt ≤ 8 %** | 5/31 | 21/31 | 9/31 | 15/31 | 10/31 |

Kiểm: cờ mức tệp dùng để quét khớp giải mã đầy đủ (tệp × điểm chọn): 47 nhóm en 100,00 %; cào cũ 100,00 %; lành tính 100,00 %. Tự nhiên: Req 4 / Req 2 lệch tối đa 0,00 điểm.
