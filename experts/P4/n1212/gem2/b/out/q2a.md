## Câu 2a — ghép natvi (không VSS, records W45): copy-paste hay cut-move

- donor_where: {'cung_ban_ghi': 907}
- 907 thao tác ghép; cm_twin (hàm Gemini) TB 0.558 trung vị 0.833; null (đoạn ngẫu nhiên cùng độ dài trong tệp thật) TB 0.562, q99 0.954
- thao tác ghép có cm_twin = 0 (đoạn < 0,3 s hoặc ≥ nửa tệp): 321; null = 0: 311
- **tỉ lệ «có bản sao» (cm_twin > q99 null) = 0.011**; AUC thao tác vs null 0.505; tỉ lệ > q95 null 0.043
- Luật khoá (BAO_GEM2_B): > 0,5 ⇒ copy-paste đa số ⇒ M5 BẬT cm_twin. **Quyết: cm_twin TẮT**
