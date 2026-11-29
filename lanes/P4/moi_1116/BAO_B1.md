# B1 — mẫu DƯƠNG «xoá trong lời, fade 20–50 ms» + sinh đôi cho cột xoá (26/11/2026)

Đề xuất B1 trong `HUONG_FABLE_2611.md`; Long 26/11: «chạy toàn bộ lần lượt, xếp lên cuda0».

## Vì sao

- Giải phẫu 18/11: fade là trục mạnh nhất của 7b. vi R 0,49 (fade 0) → 0,13 (fade 30–50 ms). Nhóm fade ≥ 20 ms = 40 % số mối, 49 % số trượt, 60–66 % nhóm «không ứng viên». Bắt hết nhóm này ⇒ 7b vi 0,743, en 0,790.
- Bảng học cột xoá chỉ có ≈ 340 mối vi thuộc nhóm này. Mọi lần học trước thêm mẫu ÂM (B2, B4V, H1, HN) hoặc tăng cường kênh (C2); chưa lần nào thêm mẫu DƯƠNG đúng nhóm khó.

## Dữ liệu (định trước; `experts/P4/n1126/b1/b1.py`)

- Nguồn: host `data/natural_v6/{hosts,hosts_en}` (có mốc thời gian từng từ); bỏ host VSS (900) và host của mọi tập chỉ chấm (717).
- Mỗi host ≤ 2 lần xoá: cắt tại ranh giới từ nằm TRONG LỜI (khe giữa hai từ < 0,1 s) ở cả hai đầu; xoá 1–6 từ (0,15–2,5 s); fade U(20, 50) ms; một nửa nối chồng-cộng tuyến tính (crossfade), một nửa «dip» (fade-out + fade-in rồi nối).
- Sinh đôi: chính host đó, tâm = điểm đầu đoạn bị xoá, nhãn 0 (khuôn H1: mô hình phải học «khác với chính chỗ đó khi chưa cắt», không phải «có chỗ ngắt»).
- Fold = fold của người nói trong natvi / naten (người không có trong natvi: băm người) ⇒ không rò OOF.
- Kết quả sinh: **7 560 mối** (vi 2 869, en 4 691), 3 819 crossfade; xoá TB 0,87 s. Bảng `cache/n1126_b1/tam_b1.pkl` = `tam_b2` + 15 120 hàng nhóm «e».
- Học y hệt W6B2 (tag `_w6b1`), chỉ đổi `FT8_BANG`.

## Cổng (viết 26/11 TRƯỚC khi có số; `experts/P4/n1126/b1/cong.py`, bản sao cổng B4V)

**Sàng lọc seed 0** (W6B1BE − W6B2BE, thước cuối 3 nền):
- S1. 7b vi TB ≥ +0,02 và 7b en ≥ −0,01.
- S2. 7a vi ≥ −0,005 và vu oan vi (vg + v03, tổng 3 nền) ≤ +1.

**Natvi** (W6B1M3 − W6B2M3): như B4V mục 1–4 (7b vi ≥ +0,02 dương ≥ 2/3 nền; 7b en ≥ 0,65 và ≥ −0,01; 7a / 10g / 11g ≥ −0,005; vu oan ≤ +1).

**Bộ thực tế**: như B4V mục 5–8.

**Rủi ro đã biết:** dữ liệu dương sinh cùng kiểu với bộ sinh của natvi ⇒ số natvi có thể lạc quan. Qua cổng thì bắt buộc báo thêm tập sửa tay (Claude + mô phỏng) và bộ xác nhận S3 trước khi đề nghị nhận.

## Chuỗi job (`9b1_*`, GPU chỉ cuda0)

`9b1_1{0..4}` học seed 0 → `9b1_20_sang` → `9b1_3{1,2}{0..4}` (chỉ khi qua) → `9b1_40_nat` → `9b1_5{0,1,2}` chấm dày 18 bộ → `9b1_60_tt` → `dem/N1126_B1_TC.md`, `N1126_B1_THUC_TE.md`.

## Kết quả

(chưa có)
