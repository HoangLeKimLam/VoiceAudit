# AUC cổng 01 theo mức che giấu — THỬ NGHIỆM (OOF tập tự nhiên, GPU fp32)

Sinh bởi `lanes/P2/cong01/che_giau.py`. Mỗi ô: AUC của tệp sửa ở mức đó so với mọi tệp thật cùng ngôn ngữ · (số tệp sửa).

| Biến thể | ngôn ngữ | vụng | hỗn hợp (thường) | kỹ | không ghi mức | tất cả |
|---|---|---|---|---|---|---|
| A_kenh_tn_lr | vi | 0.855 (387) | 0.877 (294) | 0.782 (721) | 0.756 (2821) | 0.778 (4223) |
| A_kenh_tn_lr | en | 0.960 (149) | 0.973 (114) | 0.903 (280) | 0.891 (2471) | 0.899 (3014) |
| B_kenhgop_tn_mlp | vi | 0.804 (387) | 0.860 (294) | 0.867 (721) | 0.821 (2821) | 0.830 (4223) |
| B_kenhgop_tn_mlp | en | 0.941 (149) | 0.974 (114) | 0.942 (280) | 0.926 (2471) | 0.930 (3014) |
| C_kenh_tnngoai_mlp | vi | 0.899 (387) | 0.908 (294) | 0.867 (721) | 0.829 (2821) | 0.848 (4223) |
| C_kenh_tnngoai_mlp | en | 0.977 (149) | 0.990 (114) | 0.926 (280) | 0.932 (2471) | 0.936 (3014) |
| D_kenhgop_tnngoai_mlp | vi | 0.836 (387) | 0.875 (294) | 0.880 (721) | 0.830 (2821) | 0.842 (4223) |
| D_kenhgop_tnngoai_mlp | en | 0.948 (149) | 0.978 (114) | 0.944 (280) | 0.933 (2471) | 0.937 (3014) |
