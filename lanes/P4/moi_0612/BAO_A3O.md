# BAO A3O — tìm codec thật của các tệp chưa thấy lưới (cổng đặt trước, 06/12 20:20)

Mã: `experts/P4/n1206/a3o/codec.py`. Báo cáo: `experts/P4/dem/N1206_A3O.md`. Cache: `experts/P4/cache/n1206_a3o/`. Hậu tố bước 4: `mulcqo`, cache `n1206_luoimuo`.

## Số đã thấy trước khi đặt cổng
- `DINH_GIA_LUOI.md` (giả thuyết theo nguồn): có lưới celeb 0,76 / vsasv 0,65 / vox 0,47; ngưỡng 0,5 % (521 tệp thật) 7,14; lưới bắt 92 / 241 mối không kỹ đang sót.
- A3K (`N1206_A3K.md`, `quet_vi.log`): vox chỉ khớp họ 44,1 kHz / 1024; 16 / 22,05 / 24 / 32 / 48 kHz × N 128–2048 × sin / KBD / Vorbis có lưới ≤ 0,05 trên 20 tệp vox; bản sk vox có lưới 0,68; P1 bắt 25 / 98 mối vox không kỹ đang sót.
- Đếm tệp thật chưa có lưới theo giả thuyết NGUỒN (zg < 8; vox lấy max sin / KBD / sk): celeb 60 / 245, vsasv 71 / 200, vox 20 / 76 (tổng 151). Chưa có số nào của giả thuyết mới, chưa nhìn mối sửa thật.
- Nguồn gốc (manifest / mã P0): bản gốc vox / celeb lấy từ parquet HF «VoxVietnam test» (38 tệp) và «Vietnam-Celeb test» (10 tệp) (`v6/data/expand_hosts.py`), cắt 4–20 s, ghi wav PCM 16 bit 16 kHz mono (`data/natural_v6/hosts/*`). vsasv: chỉ có tệp thật, không có thư mục host. Không tài liệu nào ghi codec gốc (định dạng âm trong parquet / codec YouTube).

## Bước 2a — quét (chỉ tệp thật; thăm dò, không phải cổng)
Job `9f_a3o_01_quet`: 37 giả thuyết (4 cũ + sk A3K; MP3 MPEG-1 32k, MPEG-2 16 / 22,05 / 24k, MPEG-2.5 11,025 / 12k bước 576; MP3 48k dải 1,5–4 / 5–7,8 kHz; AAC 960 ở 44,1 / 48k sin / KBD; AAC 1024 KBD 48k; HE-AAC lõi 22,05 / 24k và 16 / 32k sin / KBD; Vorbis 16 / 22,05 / 32 / 44,1 / 48k gấp mod 128; Opus CELT 48k N 960 / 480 / 240 / 120, cửa sổ chồng thấp 120 mẫu, tiền nhấn 0,85 (và 960 không tiền nhấn)) trên 151 tệp thật chưa có lưới theo nguồn + 45 tệp đối chứng có lưới. Thống kê `luoi.z_cat` giữ nguyên (dải 3–7,5 kHz trừ khi ghi khác, ngưỡng 1e-4, m 25, cạnh 2).

## Bước 2b — tiêu chí chọn bộ bổ sung (đặt trước, chỉ tệp thật + vết cắt tự tạo)
1. **Vào bể ứng viên:** giả thuyết mới (không thuộc 4 cũ + sk) cho zg ≥ 8 trên ≥ 5 tệp thật «không lưới dưới cả 5 giả thuyết đang có» trong lần quét 2a. Không có giả thuyết nào vào bể ⇒ đóng (O1 TRƯỢT), không chạy 2b.
2. **Chạy `cat`** trên đủ 521 tệp thật vi (natvi gốc không VSS) + 1 vết cắt tự tạo / tệp (như A3K: xoá đoạn dài đều 0,2–1,0 s, bắt đầu đều trong [0,2; 0,6] độ dài, nối thẳng, seed = thứ tự tệp), cho 4 cũ + sk + bể.
3. **Chọn tham lam:** S = ∅; mỗi bước thêm giả thuyết h của bể làm TĂNG NHIỀU NHẤT số vết cắt tự tạo bị bắt, với «bắt» = max z của hợp (4 cũ + sk + S + h) trong ±0,5 s quanh mối ≥ ngưỡng của hợp đó (phân vị «higher» 0,5 % của z max tệp thật gốc, 521 tệp). Chỉ nhận h nếu tăng ≥ 3 vết cắt; tối đa 4 giả thuyết. Hoà: nhiều tệp «không lưới» được lưới hơn, rồi p99 z giả thấp hơn.
4. Ghi bộ S chốt vào mục «Bản chốt» dưới đây TRƯỚC khi định giá. (Để tiết kiệm thời gian hàng đợi, z của CẢ bể cho mọi tệp `ds()` — thật + sửa — được trích song song với `cat`; việc trích không đọc nhãn mối sửa. Chỉ `dinh_gia` đọc nhãn, và chỉ chạy cho bộ S đã ghi ở đây.)

## Bước 3 — cổng định giá (cố định, chạy đúng một lần cho bộ S chốt)
- **O1:** trong số tệp thật vi KHÔNG có lưới dưới cả 5 giả thuyết đang có (zg < 8 với 4 cũ và sk; tính trên 521 tệp của lần `cat`), bộ S cho ≥ 40 % có lưới (max zg qua S ≥ 8), VÀ z đổi pha giả p99 trên tệp thật < 5 (p99 qua 521 tệp thật gốc của max z qua S).
- **O2:** cách tính của `DINH_GIA_LUOI.md` (bound `gt_p4_ghep_xoa_v1_0412nm`, ±0,5 s, ngưỡng phân vị «higher» 0,5 % của z max 521 tệp thật) nhưng KHÔNG dùng nhãn nguồn: z của một bộ giả thuyết = max qua bộ (như sản phẩm). U0 = 4 cũ + sk, U1 = U0 + S, mỗi bộ ngưỡng riêng. O2 = (số mối xoá vi không kỹ hệ thống đang sót mà U1 bắt) − (số mà U0 bắt) ≥ 20. Báo kèm số gộp (bắt mới / mất).
- Qua cả O1 và O2 ⇒ bước 4. Trượt ⇒ đóng.

## Bước 4 — cổng nhận (cố định, từ phần giao việc)
A2X + A1R, TB 3 nền: G1 tệp thật vi bị báo (tổng 3 nền) ≤ nền DU + 1; G2 7b vi ≥ MULCQG_DU + 0,015; G3 7a vi, 10g vi ≥ nền DU − 0,005. Luật MULCQG giữ nguyên, chỉ đổi nguồn z → `n1206_luoimuo/all.pkl` (4 cũ + sk + S); OOF `h6w6b2m3mulcqo_<s>`, bound `gt_p4_w6b2m3mulcqo_<s>_ns005`.

## Kết quả 2a (20:57, `cache/n1206_a3o/quet_a.log`; chỉ tệp thật) — ghi trước khi chạy phần bể của `cat`
- Trong 151 tệp quét, chỉ **77** không có lưới dưới cả 5 giả thuyết đang có (celeb 25, vsasv 32, vox 20). Trên đủ 521 tệp (phần U0 của `cat`, 20:51): **81** (celeb 25 / 245, vsasv 32 / 200, vox 24 / 76); U0 có lưới celeb 0,90, vsasv 0,84, vox 0,68; U0 ngưỡng 0,5 % 7,14, bắt 340 / 521 vết cắt tự tạo.
- 32 giả thuyết mới: chỉ **Opus CELT 48 kHz, N 960, cửa sổ chồng 120, tiền nhấn 0,85** cho lưới ≥ 5 tệp (9 / 77: celeb 5, vsasv 4, vox 0). CELT 960 không tiền nhấn 1 / 77 (tiền nhấn là cần ⇒ đúng là Opus). Mọi MP3 MPEG-1 / 2 / 2.5, AAC 960, HE-AAC lõi, Vorbis gấp mod 128, CELT 480 / 240 / 120: ≤ 2 / 77. z giả max mọi giả thuyết trên tệp quét ≤ 6,2.
- ⇒ Bể = {48000/960/celt120/p85}. Theo luật 2b vẫn chạy `cat` + chọn + định giá đúng một lần. Thấy trước: vế «có lưới» của O1 gần như chắc TRƯỢT (≈ 9 / 81 ≈ 0,11 ≪ 0,40).

## Bản chốt (21:09, `cache/n1206_a3o/chon.log`; chỉ tệp thật + vết cắt tự tạo, chưa nhìn mối sửa thật)
**S = {48000/960/celt120/p85}** = Opus CELT 48 kHz, N 960 (khung 20 ms), cửa sổ chồng thấp 120 mẫu kiểu Vorbis (0 ngoài vùng chồng), tiền nhấn x[n] − 0,85 x[n−1] ở 48 kHz trước MDCT; thống kê `luoi.z_cat` giữ nguyên (dải 3–7,5 kHz, ngưỡng 1e-4, m 25, cạnh 2).
- Thêm vào U0: ngưỡng 0,5 % giữ 7,14; vết cắt tự tạo bắt 340 → 352 (+12 ≥ 3 ⇒ nhận). Bể chỉ có 1 giả thuyết ⇒ dừng.
- Số O1 đã thấy ở bước chọn (chỉ tệp thật): có lưới mới 9 / 81 = 0,111; z giả p99 4,13. ⇒ O1 TRƯỢT vế «có lưới» (cần ≥ 0,40). Vẫn chạy định giá đúng một lần (O2) cho S này, như luật.

## Kết quả bước 3 (21:17, `dem/N1206_A3O_DINH_GIA.md`, chạy đúng một lần)
- **O1 TRƯỢT:** có lưới mới 9 / 81 = 0,111 (celeb 5, vsasv 4, vox 0) < 0,40; z giả p99 4,13 < 5 (đạt vế này).
- **O2 TRƯỢT:** ngưỡng U0 = U1 = 7,14; U1 bắt 123 − U0 bắt 122 = **+1** mối xoá vi không kỹ đang sót (cần ≥ 20). ⇒ **đóng, không chạy bước 4.**

## Độ nhạy (KHÔNG đặt trước, KHÔNG được chọn; ghi 21:18, sau khi O1 / O2 đã có số)
- Thăm dò `9f_a3o_04_tham_do_opus` (`quet_b.log`, chỉ tệp thật): Opus 960 p85 với ngưỡng hệ số 10^-3,5 (thay 1e-4) cho lưới 33 / 77 tệp không lưới (celeb 10, vsasv 23, vox 0), z giả p99 3,91; dải 4–7,8 kHz 10 / 77, dải 1,5–4 kHz 2 / 77.
- Chạy O1 / O2 cho S' = {Opus 960 p85 t35} và S'' = S' + {AAC 44,1k/1024 KBD t35} (`9f_a3o_06…08`, ra `cache/n1206_a3o/do_nhay_*.md`) CHỈ để báo cáo. Không đổi bản chốt, không mở bước 4 trong luồng này; muốn mở lại cần cổng mới do Long / phiên chính đặt.
- Kết quả độ nhạy (21:35): S' có lưới mới 33 / 81 = 0,407, p99 4,22, O2 +2; S'' 36 / 81 = 0,444, p99 4,47, O2 +3 (ngưỡng U1 7,14 cả hai). ⇒ vế «có lưới» đạt khi hạ ngưỡng hệ số nhưng O2 vẫn ≈ 0 (lưới mới chủ yếu ở vsasv — không có tệp sửa; vox không lưới không khớp gì). Không đổi kết luận: đóng.
