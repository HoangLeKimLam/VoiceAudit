# BAO A3K — lưới codec cho nguồn AAC (cổng đặt trước, 06/12 19:20)

Mã: `experts/P4/n1206/a3k/`. Báo cáo: `experts/P4/dem/N1206_A3K.md`. Hậu tố: `mulcqk` (vi), `mulcqke` (en).

## Số đã thấy trước khi đặt cổng
- `DINH_GIA_LUOI.md` (vi, bản sin theo nhãn nguồn): vox 76 tệp thật, zg trung vị 7,3, có lưới 0,47, z đổi pha giả p99 3,62; ngưỡng 0,5 % (521 tệp thật) = 7,14; lưới bắt 10 / 98 mối vox không kỹ đang sót.
- `DINH_GIA_LUOI_EN.md` (en, voxp AAC 48k/1024 sin): 392 tệp thật, có lưới 0,90, p99 6,88, max 9,30, ngưỡng 0,5 % = 7,75; bắt 4 / 73 mối đang sót.
- Meta: người nói vox có mã `vox:id000xx` (dải mã VoxCeleb2, bản phát hành là AAC .m4a 16 kHz) ⇒ giả thuyết thêm: AAC 16 kHz, KHÔNG lấy mẫu lại. voxp (VoxPopuli) thường phát hành .ogg 16 kHz ⇒ giả thuyết thêm: Vorbis 16 kHz (cửa sổ Vorbis, khối dài 2048). Chưa đo gì trên mối sửa thật.

## Bước 1 — chọn cách phân tích (KHÔNG nhìn mối sửa thật)
Ứng viên: (tần số gốc ∈ {16 k, 22,05 k, 24 k, 32 k, 44,1 k, 48 k}) × (N ∈ {1024, 960}) × (cửa sổ ∈ {sin, KBD α 4, Vorbis}); thống kê `luoi.z_cat` giữ nguyên (dải 3–7,5 kHz, ngưỡng 1e-4, cạnh 2 khung); m = 25 khung, hoặc m ≈ 0,58 s quy theo bước (biến thể); biến thể «thiếu dữ liệu» (khung không có hệ số ~0 ở mọi độ lệch không tính vào nT / nP) nếu khối ngắn gây nhảy giả.

Dữ liệu: chỉ tệp THẬT của nguồn AAC (vi: vox 76 tệp natvi gốc không VSS; en: voxp 392 tệp naten gốc) + vết cắt TỰ TẠO trên chính các tệp đó (cắt cứng một đoạn dài đều 0,2–1,0 s, điểm bắt đầu đều trong [0,2; 0,6] độ dài, nối thẳng, seed 0, 1 vết / tệp).

Tiêu chí (theo thứ tự):
1. **Chính:** tỉ lệ vết cắt tự tạo có z ≥ ngưỡng 0,5 % trong ±0,5 s quanh mối. Ngưỡng = phân vị «higher» 0,5 % của z max tệp thật, tính như `DINH_GIA_LUOI.md` (vi: 521 tệp thật, celeb / vsasv giữ z MP3 cũ, vox thay bằng bản mới; en: 392 tệp voxp).
2. Phụ (hoà): tỉ lệ tệp thật nguồn AAC có lưới (zg ≥ 8); rồi z đổi pha giả p99 thấp hơn.
Chốt MỘT bản cho vi, MỘT bản cho en; ghi bản chốt vào mục dưới TRƯỚC khi chạy định giá trên mối thật.

### Số đã thấy ở bước 1 trước khi chốt (chỉ tệp thật, 19:20–19:30; `cache/n1206_a3k/quet_{vi,en}.log`, job `9f_a3k_01_quet`)
21 giả thuyết × 20 tệp thật đầu (thứ tự tên) mỗi nguồn:
- vi vox: chỉ họ 44,1 kHz / 1024 có lưới. sin: zg trung vị 9,1, có lưới 0,50; **KBD: 14,3, 0,65**; z giả max 3,86 / 4,18. Mọi giả thuyết 16 k / 22 k / 24 k / 32 k / 48 k, N 128–2048, dải 0,3–3,7 kHz: có lưới ≤ 0,05 ⇒ phần vox không lưới (≈ 35 %) không có codec nào trong bộ thử khớp.
- en voxp: **16 kHz, N 512 (khối dài Vorbis 1024 mẫu), có lưới 1,00** (zg 41,7 với KBD); 48k/1024 sin cũ 0,60. Thử 4 tệp: cửa sổ Vorbis zg 37, nhưng z đổi pha giả trên tệp thật trung vị 9,0, max 28 — đúng cơ chế Vorbis: sau một dãy k khối ngắn (256), lưới khối dài dịch 128·k mẫu (cộng dồn 320 + 128 (k−1) + 320 = 512 + 128 k). **Gấp độ lệch modulo 128** (max qua 4 lớp): zg 76, z giả max 1,37. Vết cắt dịch pha tuỳ ý ⇒ chỉ mất các vết dịch ≈ bội 128.
- Ứng viên đưa vào `cat_tt` (tệp thật đủ + vết cắt tự tạo, seed = thứ tự tệp): vi {44,1k/1024 sin (cũ), KBD, sk = max(sin, KBD) từng ô, KBD dải 2–6 kHz}; en {48k/1024 sin (cũ), 16k/512 Vorbis, Vorbis @128, KBD @128}; × 4 biến thể thống kê {zc25, th25, zcs, ths}. Chọn theo tiêu chí trên.
- Bộ giả thuyết sản phẩm (đặt trước): vi = 4 cũ (`n1205_luoimu`) + bản chốt vox; en = CHỈ bản chốt voxp, tính cho mọi tệp naten gốc (voxp / edacc / ami — sản phẩm không biết nguồn), vì trên tệp thật voxp giả thuyết 48k/1024 cũ là codec sai và sinh z giả p99 6,88.

## Bước 2 — cổng (cố định, từ phần giao việc)
- **P1 (vi vox):** tỉ lệ tệp thật vox có lưới ≥ 0,70 VÀ ở ngưỡng 0,5 % (tính như `DINH_GIA_LUOI.md`, giả thuyết theo nguồn) lưới bắt thêm ≥ 15 mối vox không kỹ mà hệ thống đang sót (bản sin 10 / 98). Trượt ⇒ đóng phần vi.
- **P2 (en voxp):** z đổi pha giả p99 trên tệp thật < 5,0 VÀ lưới bắt ≥ 15 / 73 mối en đang sót. Trượt ⇒ đóng phần en.
- Định giá đúng MỘT lần cho bản đã chốt. Số phụ (bản không nhãn nguồn = max qua bộ giả thuyết) ghi để tham khảo, không phải cổng.

## Bước 3–4 — cổng nhận (cố định, từ phần giao việc)
- vi (A2X + A1R, TB 3 nền): G1 tệp thật vi bị báo (tổng 3 nền) ≤ nền DU + 1; G2 mối xoá vi bắt ≥ MULCQG_DU + 15 (TB / nền) VÀ 7b vi ≥ MULCQG_DU + 0,010; G3 7a vi, 10g vi ≥ nền DU − 0,005.
- en: G1 tệp thật en bị báo ≤ nền + 1; G2 10x en ≥ nền DU + 0,02 và 7b en ≥ nền DU − 0,005; G3 7a en, 10g en ≥ nền DU − 0,005. Báo thêm Req 10 phần P4 en so 0,7559.

## Bản chốt (ghi trước định giá mối thật)

### vi — chốt 19:33 (`cat_tt`, 76 tệp thật vox + 76 vết cắt tự tạo; `aac.py bang_cat --lg vi --tag a`)

| giả thuyết | biến thể | có lưới | zg trung vị | z giả p99 | ngưỡng 0,5 % | bắt vết cắt tự tạo |
|---|---|---|---|---|---|---|
| 44,1k/1024 sin (cũ) | zc25 | 0,47 | 7,3 | 3,62 | 7,14 | 0,224 |
| 44,1k/1024 KBD | zc25 / th25 | 0,71 / 0,72 | 13,4 / 13,8 | 3,87 / 3,80 | 7,14 | 0,250 / 0,250 |
| **44,1k/1024 sk = max(sin, KBD)** | **zc25** / th25 | **0,68** / 0,68 | 15,1 / 15,4 | 4,02 / 4,02 | 7,14 | **0,303** / 0,303 |
| 44,1k/1024 KBD 2–6 kHz | zc25 / th25 | 0,63 / 0,66 | 12,6 / 13,0 | 4,05 | 7,14 | 0,184 / 0,197 |

(zcs ≡ zc25 vì 0,58 s ở 44,1k/1024 = 25 khung.) Theo tiêu chí chính đặt trước ⇒ **chốt vi = 44,1k/1024, cửa sổ sk (max(q_sin, q_KBD) từng ô), thống kê `luoi.z_cat` m 25 (zc25)**; zc25 / th25 hoà cả 3 tiêu chí ⇒ lấy zc25 (không đổi thống kê).
Ghi chú trung thực: bản chốt có lưới 0,68 trên đúng 76 tệp thật mà P1 dùng ⇒ vế 1 của P1 (≥ 0,70) gần như chắc TRƯỢT; KBD đơn (0,71) qua vế 1 nhưng thua tiêu chí chính (0,250 < 0,303 — chênh 4 / 76 vết cắt). Không đổi bản chốt. Định giá mối thật chạy đúng một lần cho bản chốt; nếu chạy KBD thì chỉ là độ nhạy «không đặt trước, không được chọn».

### en — chốt 19:38 (`cat_tt`, 392 tệp thật voxp + 392 vết cắt tự tạo; `aac.py bang_cat --lg en --tag a`)

| giả thuyết | biến thể | có lưới | zg trung vị | z giả p99 | z giả max | ngưỡng 0,5 % | bắt vết cắt tự tạo | bắt ở z ≥ 5 |
|---|---|---|---|---|---|---|---|---|
| 48k/1024 sin (cũ) | zc25 / th25 | 0,90 / 0,91 | 13,0 | 6,88 | 9,31 | 7,75 / 7,81 | 0,166 / 0,173 | 0,61 |
| 16k/512 Vorbis | zc25 / th25 | 1,00 | 177 | 143 / 145 | 222 / 232 | 201 | 0,008 | 0,997 |
| 16k/512 Vorbis @128 | zc25 / th25 | 1,00 | 403 | 0,12 / 0,13 | 251 | 181 | 0,403 / 0,411 | 0,995 |
| **16k/512 KBD @128** | zc25 / **th25** / ths | 1,00 | 178 | 0,09 / **0,09** / 0,10 | 79 | 65,8 | 0,584 / **0,589** / 0,589 | 0,992 |

⇒ **chốt en = 16 kHz, N 512, cửa sổ KBD α 4, gấp độ lệch modulo 128 (max qua 4 lớp), thống kê «thiếu dữ liệu» m 25 khung (th25)** (th25 = ths ở tiêu chí chính và có lưới; p99 0,09 < 0,10).
Thấy trước định giá: gấp mod 128 xoá gần hết đổi pha giả (p99 6,88 → 0,09) và bắt 99 % vết cắt tự tạo ở z ≥ 5; nhưng ngưỡng 0,5 % (= tệp thật hạng 2 / 392) bị ghim ở 65,8 bởi vài tệp thật có bước nhảy rất lớn (z 79) — đúng chặn «tệp thật mang vết cắt nguồn» (HUONG §B). Không soi các tệp đó.

## Kết quả bước 2 (định giá mối thật, đúng một lần cho bản chốt)
- **P1 vi — TRƯỢT** (19:42, `dem/N1206_A3K_DINH_GIA_VI.md`): có lưới 0,68 < 0,70 (TRƯỢT vế 1); bắt thêm **25 / 98** mối vox không kỹ đang sót (bản sin 10 / 98; ĐẠT vế 2). Ngưỡng 7,14 không đổi. ⇒ đóng phần vi, không chạy bước 3.
- **P2 en — QUA** (19:43, `dem/N1206_A3K_DINH_GIA_EN.md`): z đổi pha giả p99 **0,09** (< 5,0); bắt **23 / 73** mối en đang sót (cũ 4). Ngưỡng 0,5 % = 65,8. ⇒ chạy bước 4 (chuỗi `9f_a3k_20…22`).
- Độ nhạy (KHÔNG đặt trước, KHÔNG được chọn): P1 với KBD đơn — job `9f_a3k_07_do_nhay_vi_kbd`, chỉ báo cáo.
- Độ nhạy KBD đơn (19:46, KHÔNG đặt trước, KHÔNG được chọn, `cache/n1206_a3k/do_nhay_vi_kbd.md`): có lưới 0,71, bắt 23 / 98 — tức KBD đơn sẽ qua cả hai vế P1. Không dùng để mở lại phần vi trong luồng này (bản chốt theo tiêu chí đặt trước là sk). Muốn mở lại: Long / phiên chính đặt cổng mới.

## Bước 3 vi — chạy theo lệnh, KHÔNG phải vì qua cổng (ghi 20:10)
P1 trượt vế «có lưới» (0,68 < 0,70); vế giá trị đạt (25 / 98). Cổng P1 KHÔNG đổi và vẫn ghi TRƯỢT. Phiên chính chuyển lệnh Long 06/12 20:05 («có kết quả nào khả quan thì chạy đi»): chạy thước cuối cho bản sk đã chốt (KHÔNG đổi sang KBD đơn). **Quyết định nhận thuộc Long.** Cổng nhận G1–G3 giữ nguyên như trên. Bản: cache `n1206_luoimuk` = 4 giả thuyết cũ (`n1205_luoimu`) + 44,1k/1024 sk zc25; luật MULCQG giữ nguyên; OOF `h6w6b2m3mulcqk_<s>`, bound `gt_p4_w6b2m3mulcqk_<s>_ns005`.

## Kết quả bước 3–4 (thước cuối A2X + A1R, TB 3 nền)
- **MULCQKE en: TRƯỢT G2** (10x en 0,6124 → 0,5551; 7b en 0,6773 → 0,6389); G1 41 ≤ 43 đạt, G3 đạt. Req 10 phần P4 en 0,7559 → 0,7357. Cơ chế: tệp thật voxp 0268 (fold 2, z 65,8; Z0 fold 2 = 3,0) lên 1,0 ⇒ ngưỡng xoá en fold 0 / 1 / 4 = 1,0 (fp16).
- **MULCQK vi (chạy theo lệnh Long 20:05, P1 vẫn TRƯỢT): TRƯỢT G2** (mối xoá +7,7 / nền so MULCQG < +15; 7b vi 0,5384 vs MULCQG 0,5340, +0,0044 < +0,010); G1 32 ≤ 32 đạt; G3 đạt.
