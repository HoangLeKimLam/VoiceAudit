# Số đo âm thanh mới cho cổng 01 — THĂM DÒ

Sinh bởi `lanes/P2/he_de_nghi/am_hoc.py`. Ba biến thể cùng mạng, cùng dữ liệu học (chỉ bộ cào cũ, fold khác; không có âm thanh natvi / naten), chỉ khác đầu vào: 28 đặc trưng điểm kênh, 83 số đo âm thanh, hoặc cả hai.
Bản sửa của tập học và của 47 nhóm làm bằng cùng bộ công cụ P2, nên số tuyệt đối lạc quan với công cụ lạ.
Cột «bắt ở 5 % báo nhầm» đặt ngưỡng trên chính tệp thật của tập đo, chỉ dùng để so ba biến thể. Biến thể «điểm kênh» ở đây yếu hơn cổng v1 thật vì không học tập tự nhiên.
Bản đầu của các số đo bị khoảng lặng số kéo lệch và đo sai vết codec; đây là lượt chạy sau khi sửa theo soát mã (không chỉnh theo kết quả).

| Tập đo | Tệp thật / sửa | AUC điểm kênh | AUC số đo âm thanh | AUC cả hai | Bắt ở 5 % báo nhầm: điểm kênh | Bắt ở 5 % báo nhầm: số đo âm thanh | Bắt ở 5 % báo nhầm: cả hai |
|---|---|---|---|---|---|---|---|
| 47 nhóm en mới | 373 / 1298 | 0,873 | 0,618 | 0,884 | 55,6 % | 18,3 % | 59,8 % |
| cào cũ vi (ngoài fold) | 512 / 1681 | 0,852 | 0,606 | 0,858 | 54,3 % | 14,9 % | 49,7 % |
| cào cũ en (ngoài fold) | 157 / 253 | 0,898 | 0,630 | 0,913 | 51,8 % | 22,1 % | 64,4 % |

Hiệu «cả hai» − «điểm kênh» (khoảng 95 % theo nhóm kênh):

| Tập đo | AUC | Bắt ở 5 % báo nhầm (điểm %) |
|---|---|---|
| 47 nhóm en mới | +0,011 (+0,000 … +0,021) | +4,2 (-1,9 … +11,9) |
| cào cũ vi (ngoài fold) | +0,005 (-0,013 … +0,023) | -4,6 (-17,5 … +6,9) |
| cào cũ en (ngoài fold) | +0,015 (-0,000 … +0,040) | +12,6 (+1,0 … +32,2) |

AUC theo loại sửa trên 47 nhóm mới (so với toàn bộ tệp thật của tập):

| Loại | điểm kênh | số đo âm thanh | cả hai |
|---|---|---|---|
| giong_toan_cuc (185) | 0,843 | 0,801 | 0,893 |
| giong_cuc_bo (186) | 0,926 | 0,558 | 0,915 |
| nen_toan_cuc (181) | 0,636 | 0,808 | 0,778 |
| nen_cuc_bo (187) | 0,914 | 0,680 | 0,896 |
| xoa_loi (187) | 0,849 | 0,504 | 0,821 |
| ghep_thay (184) | 0,973 | 0,492 | 0,951 |
| ghep_chen (188) | 0,963 | 0,488 | 0,934 |
