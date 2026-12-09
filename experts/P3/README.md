# Experts — Lane P3 (Nhãn 02: khử ồn chuyên nghiệp / mạnh · đổi giọng)

Cấu trúc thư mục mã & gói chuyên gia của Lane P3:

| Thư mục | Vai trò | Trạng thái |
|---|---|---|
| **`p3_v5/`** | **Gói nộp mới nhất (09/12/2026 — đúng luật P0 01/12):** 4 họ pretrained (XLS-R 6-layer LoRA v5, ResNet18d 2D-STFT v5, ResNet34d 2D-Sorted, `wavlm-base-plus`) + LightGBM `stk_v5` (65 đặc trưng có 10 đặc trưng 2 mép vs 1 mép `edge_guard`) + `st2_v5` + `s4_v5`, kèm `score.py` (CPU `int8` RTF `0,0309`), `signs.py`, `verify.py`, `thr_p3v5.json`, `card.json`, `reports/` | **Sẵn sàng nộp P0 — 0 ô `!`, FA đổi thiết bị 0,0 %, đạt mọi test** |
| `p3_v4/` | Gói trước luật 01/12 (26/11 — cung cấp trọng số đầu toàn cục `r34`, `wavlm`, `tpl5` dùng chung cho `p3_v5`) | Ổn định / đạt test |
| `p3_v3/` | Bản ổn định 22/11 (nhánh siêu nhẹ CPU RTF `0,0056`, cung cấp `headsB_v3`) | Ổn định / đạt test |
| `p3_v2/` | Bản nền tự chứa 06/11 (`535423b` — cung cấp `feats.py`, `ctxfeat.py`, `post.py`, `signs.py`, `evalp3.py`, trọng số dùng chung) | Ổn định / đạt test |
| `sinh/` | Bộ mã sinh 7 bộ dữ liệu P3 (`p3nen`, `p3giong`, `p3vc`, `p3haikenh`, `p3ai_nen`, `p3dai`, **`p3nen_tn`**) + thẻ bộ `THE_BO_*.md` | Đạt `kiem_bo --moi` & `lockbox check` |

Xem báo cáo tổng hợp đầy đủ tại `lanes/P3/BAO_CAO_P3.md` và hướng dẫn bàn giao tại `HANDOFF.md`.
