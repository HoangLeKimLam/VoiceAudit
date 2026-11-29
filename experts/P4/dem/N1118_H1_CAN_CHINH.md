# H1 — kiểm căn chỉnh sinh đôi (NCC dạng sóng tệp sửa ↔ tệp gốc host)

- hàng dương (y 1) trong tam_hn: 3229 → mốc xoá duy nhất 1498; mọi hàng dương nằm ở mốc op xoa_loi (khoảng cách tc−joint ≤ 0,11 s).
- đỉnh NCC trái ≥ 0,95: 0.9726 (1457/1498); trung vị 1.0000, p1 0.9164
- đỉnh NCC phải ≥ 0,95: 0.9646; trung vị 1.0000
- lệch trái (host − sửa) = 0 mẫu: 0.9586; |lệch trái| ≤ 1 ms: 0.9606; lệch trái khác 0 (tệp nhiều sửa, sửa trước mốc): 62
- độ dài bị xoá (lệch phải − lệch trái), tệp 1 sửa: trung vị 0.792 s; khớp (len host − len sửa) ±1 ms: 0.9929 (1269 mốc)
- host thô (data/natural_v6/hosts*) ≡ nguyen_ban cùng host_file (bit, kiểm 200 tệp): 182/200
- sinh đôi được dùng: 3150 / 3229 hàng dương; tệp gốc 1353

Quy ước suy ra (đo, không đoán): `edits.start/end` = cửa ±0,25 s quanh `joint` trên TỆP SỬA (end − start = 0,5 s ở mọi mốc), không phải đoạn bị xoá; tiền tố trước `joint` trùng bit tệp gốc (lệch 0) nên điểm bắt đầu đoạn bị xoá trên tệp gốc = `joint` + lệch trái.
