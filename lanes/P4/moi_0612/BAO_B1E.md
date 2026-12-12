# BAO B1E — hồ sơ bằng chứng vật lý «tệp THẬT mang vết cắt từ nguồn» + định giá giả định (cổng đặt trước, 06/12 20:15)

Luồng B1E (HUONG_FABLE_0612 mục B). Mã: `experts/P4/n1206/b1e/`. Báo cáo: `experts/P4/dem/N1206_B1E.md`. Nháp phụ lục P0 (KHÔNG gửi): `lanes/P4/moi_0612/NHAP_PHU_LUC_P0_VET_CAT.md`.
Ghi TRƯỚC khi tính bất kỳ bằng chứng nào theo từng tệp và TRƯỚC khi xem tệp thật nào đang đứng đầu / đặt ngưỡng ở nền DU / MULCQG_DU.

## Số đã thấy trước khi đặt tiêu chí
- `luoi_codec/DINH_GIA_LUOI.md` (vi, giả thuyết theo nhãn nguồn, CPU): z đổi pha max mỗi tệp thật — celeb p99 5,21 / max 8,12; vsasv p99 5,72 / max 10,05; vox p99 3,62 / max 3,86.
- `dem/N1206_A3K.md` (en, 16k/512 KBD @128): voxp p99 0,09; 2 tệp thật voxp có z rất lớn: `v6naten_nguyen_ban_0056` z 79,2 @ 2,75 s, `v6naten_nguyen_ban_0268` z 65,8 @ 1,02 s; mọi tệp thật en khác z max ≤ 4,1. A3K vi bản chốt sk: vox p99 4,02.
- `moi_1116/BAO_LS.md`, `dem/N1124_DANH_SACH_NGHE.md`: các tệp thật đứng đầu cột CŨ (ứng viên / chấm dày, 22–24/11) và mô tả phổ (0412, 0064, 0247, 0114, 0126, vsasv_0045, en 0268, en 0125…); 0412 có |x| tới 2 113 trong khe, en 0125 |x| ≤ 32. Chưa thấy nhóm đặt ngưỡng của nền DU / MULCQG_DU / D1S / A3K.

## Tiêu chí «có vết cắt vật lý chắc chắn» (cố định, không đổi sau khi có số)

Tập xét: tệp THẬT đặt ngưỡng của thước cuối — natvi gốc không VSS (celeb / vsasv / vox) và naten gốc (voxp / edacc / ami). Không dùng điểm cột ghép / xoá, không dùng nhãn sửa.

**K1 — bước nhảy pha lưới codec.** Với mỗi nguồn S và mỗi giả thuyết codec H có trong cache (vi: 4 giả thuyết `n1205_luoimu` = MP3 48k/576, MP3 44,1k/576, AAC 44,1k/1024, AAC 48k/1024, cộng bản sk 44,1k/1024 của A3K nếu `n1206_luoimuk` đã ghi xong; en: 16k/512 KBD @128 `n1206_luoimuke`): p99(S, H) = phân vị 0,99 («higher») của z max mỗi tệp trên mọi tệp thật của S. Tệp f của S thoả K1 nếu tồn tại H với **p99(S, H) < 5 và z max của f dưới H ≥ 10**. Ghi z, thời điểm, H, p99(S, H).
(p99 tính gộp cả tệp đang xét ⇒ nguồn có nhiều vết cắt thật tự loại mình khỏi K1 — thận trọng.)

**K2 — gián đoạn dạng sóng đo trực tiếp trên mẫu** (x = mẫu int16, 16 kHz; khối 2 ms = 32 mẫu, e = 10·log10(TB x² + 1) dB; mức của tệp: S = p95, N = p10 năng lượng khung 10 ms; bỏ 50 ms đầu / cuối tệp):
- **K2a tắt tức thời:** ranh giới khối b với năng lượng TB 4 ms trước b ≥ S − 10, mọi khối 2 ms trong 10 ms sau b ≤ N + 3, và khối ngay trước − khối ngay sau ≥ 25 dB.
- **K2b bật tức thời:** đối xứng (10 ms trước ≤ N + 3, 4 ms sau ≥ S − 10, nhảy ≥ 25 dB).
- **K2c nhảy mẫu trong lời:** d2[n] = x[n+1] − 2x[n] + x[n−1]; σ(n) = RMS của d2 trong [n − 10 ms, n + 10 ms] bỏ [n − 0,5 ms, n + 0,5 ms]; r = |d2[n]| / σ(n) **≥ 20** và năng lượng 20 ms quanh n ≥ S − 15; bỏ mẫu có |x| ≥ 32 000 trong ±2 mẫu (bão hoà / clip không phải vết cắt). Các mẫu bắn cách nhau < 10 ms gộp thành một sự kiện (mọi tiêu chí con).
- **K2d khe dưới sàn nhiễu giữa lời:** chuỗi ≥ 3 khối 2 ms liên tiếp (6–200 ms) có e ≤ N − 10, năng lượng TB 10 ms ngay trước và ngay sau chuỗi đều ≥ S − 15.
- **Cổng đặc hiệu (đặt trước):** tiêu chí con nào bắn trên > 5 % tệp thật của một nguồn (= 10 lần ngân sách 0,5 %) thì coi là KHÔNG đặc hiệu ở nguồn đó và không tính vào K2 cho nguồn đó (vẫn báo số).
- Tệp thoả K2 nếu có ≥ 1 sự kiện của một tiêu chí con còn hiệu lực ở nguồn của tệp.
- Độ nhạy (chỉ báo, không dùng để chọn ngưỡng): mỗi tệp thật một vết cắt tự tạo nối thẳng (xoá đoạn 0,2–1,0 s, bắt đầu trong [0,2; 0,6] độ dài, seed cố định như A3K) — tỉ lệ có sự kiện K2 trong ±20 ms quanh mối; và trên các mối xoá thật của tệp sửa natvi / naten gốc (nhãn P0, chỉ để biết K2 nhìn thấy gì).

**Vị trí cắt:** «trong lời» nếu năng lượng TB 60 ms mỗi phía ≥ S − 20; «trong lặng» nếu cả hai phía ≤ N + 6; còn lại «mép lời / lặng».

## Đối chiếu (mục 2 giao việc)
Nhóm đặt ngưỡng của một bound / nền / ngôn ngữ / kênh (ghép b0, xoá b1) / fold k = 5 tệp thật có điểm max kênh đó cao nhất trong các tệp thật CÙNG ngôn ngữ ở các fold ≠ k (đúng tập `Ctx9.th` dùng; ngưỡng «higher» 0,5 % = tệp hạng 3). Báo: tệp K1 / K2 nằm trong nhóm; số tệp trong nhóm KHÔNG có bằng chứng; tỉ lệ tệp thật có bằng chứng theo nguồn so 0,5 %.

## Định giá GIẢ ĐỊNH (mục 3 giao việc) — KHÔNG phải kết quả, chờ P0 phán
Kịch bản: GOC (không loại), K1 (loại tệp thoả K1), K1 ∪ K2. Loại = bỏ khỏi tập tệp thật đặt ngưỡng VÀ khỏi tập chấm (đúng cơ chế `n1124/day_a1/gs_dm.py`, `n1126/kiem/on_dinh.ghi_rec(bo=…)`). Thước cuối A2X + A1R (A1R = `giai_ma_hoc_<bound>.pkl` đã học trên bound đầy đủ, KHÔNG học lại sau khi loại), TB 3 nền, vi natvi (b) không VSS, en naten. Bound: W6B2M3_DU `gt_p4_w6b2m3_<s>_ns005`, MULCQG_DU `gt_p4_w6b2m3mulcqg_<s>_ns005`, và nếu đủ bound + A1R lúc chạy: D1S `gt_p4_w6b2m3d1_<s>_ns005`, A3K vi `…mulcqk…`, A3K en `…mulcqke…`. Báo 7a, 7b, 10g, 10x (vi, en), vg / v03, số tệp loại theo fold, Req 10 phần P4 (`s5b.chi` 10P4).
Kiểm mã: kịch bản GOC của W6B2M3_DU phải khớp `cache/n1126_gmh/cuoi_A1R_<s>.json` (lệch < 1e-9), không thì không dùng số.
Không có cổng qua / trượt cho phần định giá: đây là bảng «nếu P0 xác nhận thì». Với bound có lưới (MULCQG, D1S, A3K), K1 dùng chính tín hiệu lưới ⇒ số giả định của các bound đó lạc quan.

## Ghi chú 20:40
Phiên chính 20:39: D1S trượt thước cuối (7b vi 0,4588 < nền 0,4739) ⇒ bỏ bảng giả định D1S; job `9f_b1e_12_gia_d1s` đã được phiên chính rút sang `hang/hoan_0612uu/`, không xếp lại. Ưu tiên nền DU và MULCQG_DU. Tiêu chí K1 / K2 không đổi.

## Độ nhạy K12X — KHÔNG đặt trước, KHÔNG được chọn (ghi 21:10, trước khi chạy)
K12X = K1 ∪ mọi tệp có ≥ 1 sự kiện K2a–d, BỎ cổng đặc hiệu 5 % (78 tệp: K2c celeb / vox / ami và K2b ami bị cổng gạt). Lý do chạy: cổng gạt K2c ở vox, mà tệp `v6nat_nguyen_ban_0126` (vox, K2c r 73,8 @ 6,055 s) đứng hạng ≤ 3 kênh xoá vi ở 12 / 15 ô của nền DU.
Số đã thấy trước khi chạy: bảng giả định GOC / K1 / K12 của DU và MULCQG_DU (vi K12 7b +0,0003; en K1 7b +0,0116); trong nhóm đặt ngưỡng DU, K12X chỉ thêm 0126 (vi ghép 1 ô, vi xoá 12 ô) và 0530 (vi xoá 1 ô), en thêm 0297 (đã là K2). Chỉ báo cạnh K12, không thay K12.

## Kết quả (21:10; chi tiết `experts/P4/dem/N1206_B1E.md`)
- Kiểm mã: kịch bản GOC khớp `cuoi_A1R_<s>.json` lệch 0,0 ở cả 3 nền cho DU, MULCQG_DU, A3K en ⇒ số dùng được.
- Cổng đặc hiệu K2: gạt K2c ở celeb (5,7 %), vox (7,9 %), ami (26 %) và K2b ở ami (10,8 %).
- K1 = 2 tệp (en voxp 0268 z 65,8 @ 1,02 s; 0056 z 79,2 @ 2,75 s; p99 voxp 1,02). vi: 0 tệp (cặp duy nhất có z ≥ 10 là vsasv × MP3 48k/576, p99 6,01 ≥ 5).
- K2 = 37 tệp (vi 20, en 17); K1 ∪ K2 = 39 (vi 3,8 %, en 3,0 %). Độ nhạy K2 thấp: vết cắt tự tạo vi 4 % / en 10 %, mối xoá P0 vi 0 % / en 5 % ⇒ K2 là bằng chứng yếu.
- Nhóm đặt ngưỡng DU (= MULCQG_DU): vi 25 tệp, 0 có bằng chứng; en ghép 14 tệp (K1 2, K2 1), en xoá 8 tệp (K1 1: 0268, hạng ≤ 3 ở 6 / 15 ô).
- Giả định (không phải kết quả): DU loại K1 ⇒ 7b en 0,6773 → 0,6889, 10x en 0,6124 → 0,6433, Req 10 phần P4 en 0,7559 → 0,7652, 7a en −0,0035, vg en 15 → 18; vi không đổi (K12: 7b vi +0,0003).

## Độ nhạy X0126 — KHÔNG đặt trước, KHÔNG được chọn (ghi 21:24, trước khi chạy)
Chỉ loại `v6nat_nguyen_ban_0126` (tệp chọn vì đứng hạng ≤ 3 kênh xoá vi — tức chọn THEO điểm mô hình, nên chỉ là phép tách phần đóng góp của K12X, không phải tiêu chí). Số đã thấy: K12X DU 7b vi 0,4884 (+0,0145), MULCQG 0,5452. Nền DU và MULCQG_DU.
- Độ nhạy (không đặt trước, không được chọn): K12X (78 tệp) DU 7b vi 0,4884 / MULCQG 0,5452; X0126 (chỉ `0126`) DU 0,4882 / MULCQG 0,5450, Req 4 vi 2,42 → 2,62 %, v03 vi 19 → 22 ⇒ phần lãi vi của K12X là do riêng `0126`.
- A3K vi (mulcqk, 21:55): kiểm mã lệch 0,0; nhóm đặt ngưỡng vi vẫn 0 tệp có bằng chứng; giả định K12: 7b vi 0,5384 → 0,5386, en như DU. A3K en (mulcqke): gốc 7b en 0,6389 / 10x en 0,5551 / Req 10 phần P4 en 0,7357 → loại K1: 0,6916 / 0,6691 / 0,7736 (lạc quan vì K1 dùng chính tín hiệu lưới).
- Không còn job B1E nào trong hàng. D1S bỏ theo lệnh phiên chính.
