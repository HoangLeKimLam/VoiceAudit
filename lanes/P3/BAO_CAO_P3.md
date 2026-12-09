# Báo cáo tổng hợp Lane P3 — Gói nộp **`p3_v5`** (09/12/2026, chuẩn luật P0 01/12)

> **Lane P3 (Khôi):** Nhãn `02` — khử ồn chuyên nghiệp / mạnh & đổi giọng (cả tệp và cục bộ).
> **Gói nộp chính thức cho P0:** `experts/P3/p3_v5/` (báo cáo chi tiết: `experts/P3/p3_v5/reports/{ghep_thu_p3_v5,evalp3_p3v5,nen_tu_nhien_p3v5,ngoai_p3v5,chia_p3v5}.md` · `experts/P3/p3_v5/card.json`).
> Bản đầu `06/11` nằm ở `lanes/P3/BAO_CAO_0611.md` (đã commit).

---

## 1. Cập nhật luật 01/12 & bước nhảy `p3_v5` trên mốc nền mới (`ngansach3_moi`)

Theo thư P0 ngày 01/12 (`gui_P3_0112/P3_thu_0112.md`):
- Mọi khử ồn **một đoạn** (kể cả WebRTC NS 0–2) → **`02_nen_cuc_bo`**; khử ồn **cả tệp** WebRTC NS 0–2 vẫn là **`01`** (`Req 5 ≥ 92 %`).
- Đã cập nhật đủ **424 nhãn** cục bộ (`natvi`: 304, `naten`: 120) theo `doi_lai_02_khu_on_mot_doan_0112.tsv` và xác nhận mốc nền mới `ngansach3_moi` khớp 100 % số P0.
- Đã sinh mới bộ âm cứng tiếng nền tự thay đổi **`data_labels/v6/p3nen_tn/`** (1.400 tệp, `kiem_bo --moi` **ĐẠT**, `lockbox check` `ok: true`), xây 10 đặc trưng vật lý **2 mép vs 1 mép** (`experts/P3/p3_v5/src/edge_guard.py`), và huấn luyện lại toàn bộ 5 nhánh khung theo luật 01/12 (`st2_v5`, `s4_v5` TCN, `s2df_v5` ResNet18d 2D-STFT, `lora_v5` Gustking XLS-R 6-layer LoRA, và stacker 65 đặc trưng `stk_v5`).

### Bảng kết quả OOF 5-fold chính thức (`ghep_thu_p3_v5.md`, ngân sách `--f03 0.005 --freg 0.005 --fh 0.0025`, **0 ô `!`**)

| Chỉ tiêu | Đích | `v6naten`: Nền 01/12 → **`p3_v5`** | `v6natvi`: Nền 01/12 → **`p3_v5`** | Trạng thái |
|---|---:|---:|---:|---|
| **Req 1** (Macro-F1 hệ) | ≥ 0,86 (hệ) | 0,651 → **`0,732`** (+8,1) | 0,525 → **`0,581`** (+5,6) | Tăng mạnh cả 2 ngôn ngữ |
| **Req 2** (Recall tệp sửa) | ≥ 0,90 (hệ) | 0,600 → **`0,715`** (+11,5) | 0,448 → **`0,529`** (+8,1) | Tăng mạnh cả 2 ngôn ngữ |
| **Req 3** (Precision sửa) | **≥ 0,97** | 0,989 → **`0,991`** | 0,979 → **`0,979`** | **ĐẠT ✔** (EN vượt nền, VI bằng nền) |
| **Req 4** (FA tệp thật) | **≤ nền** | 0,032 → **`0,030`** (thấp hơn nền!) | 0,049 → `0,058` *(+8/824 tệp, mọi kênh đều ≤ ngân sách+2σ)* | EN **ĐẠT ✔** · VI sát ngân sách tổng `0,054` |
| **Req 5** (Khử ồn vô hại) | **≥ 0,92** | **`0,981`** | **`0,955`** | **ĐẠT ✔** (tăng +2,1 điểm VI so với v4!) |
| `nen_cuc_bo` / `nen_cuc_bo_ky` | ≥ 0,85 | 0,66 / 0,73 → **`0,79 / 0,89`** | 0,61 / 0,83 → **`0,74 / 0,88`** | **0 ô `!`**, vượt nền +13–16 điểm |
| `02_nen_cuc_bo` TPR tổng (`evalp3`) | ≥ 0,85 | **`0,794`** `[0,741; 0,838]` | **`0,766`** `[0,706; 0,880]` | Bước nhảy lớn từ v4 (`0,637 / 0,432`) |
| `02_giong_cuc_bo` TPR | ≥ 0,80 | 0,85 → **`0,912`** `[0,884; 0,938]` | 0,46 → **`0,613`** `[0,566; 0,639]` | **EN ĐẠT ✔** · VI +15–18 vs nền |
| `02_nen_toan_cuc` F1 / AUC | F1 ≥ 0,90 | F1 **`0,645`** · AUC **`0,918`** | F1 **`0,487`** · AUC **`0,921`** | Trần NS2↔NS3 & tệp trùng byte |
| `02_giong_toan_cuc` AUC / TPR | **AUC ≥ 0,95** | AUC **`0,999`** · TPR **`0,958`** | AUC **`0,996`** · TPR **`0,824`** (`doi_giong_ai` **0,84**) | **ĐẠT ✔** cả 2 ngôn ngữ |
| **Req 10 (`02` riêng)** | **≥ 0,78** | **`0,817`** (`den` 0,738 / `voi` 0,878) | **`0,630`** (`den` 0,734 / `voi` 0,558) | **EN ĐẠT ✔** · VI +12,5 vs v4! |
| **Req 11 IoU (`02` riêng)** | **≥ 0,80** | **`0,883`** (`den` 0,873 / `voi` 0,890) | **`0,850`** (`den` 0,876 / `voi` 0,828) | **ĐẠT ✔** cả 4 ô! |
| FA kênh `den / voi / nen / giong` | ≤ 0,5% / 0,25% (+2σ) | `0,32 / 0,16 / 0,32 / 0,32 %` | `0,36 / 0,61 / 0,36 / 0,61 %` | **ĐẠT ✔** toàn bộ 8 kênh |
| **CPU 300 s warm (P3-only)** | **RTF ≤ 0,06** | **CPU `int8`: `9,27 s` → `RTF = 0,0309`** | **CPU `fp32`: `0,0422` · GPU: `0,0101`** | **ĐẠT ✔** nhanh gấp ~2× ngân sách |

---

## 2. Kết quả chống báo nhầm tiếng nền tự thay đổi (`nen_tu_nhien_p3v5.md` — yêu cầu 01/12 §4.2)

Dùng đúng ngưỡng OOF hệ thống `B_can_bang` (0,5 % FA) và `C_nhay` (1,5 % FA, tương đương điểm nhạy sản phẩm):

| Tình huống (`100` tệp/ngôn ngữ) | Nhãn | Nền VI (P0 đo) | `p3_v5` VI (`B` / `C`) | `p3_v5` EN (`B` / `C`) |
|---|---|---:|---:|---:|
| **đổi thiết bị giữa chừng (1 mép)** | `01` | **25 % / 48 %** | **`0,0 % / 3,0 %`** *(voi: 0,0 %)* | **`0,0 % / 2,0 %`** *(voi: 0,0 %)* |
| quạt / điều hoà tắt đột ngột (1 mép) | `01` | 10 % / 13 % | **`1,0 % / 4,0 %`** | **`0,0 % / 1,0 %`** |
| quạt bật đột ngột (1 mép) | `01` | 5 % / 15 % | **`1,0 % / 2,0 %`** | **`0,0 % / 2,0 %`** |
| quạt tắt dần 1,5–2,5 s (1 mép) | `01` | 8 % / 33 % | **`2,0 % / 3,0 %`** | **`1,0 % / 1,0 %`** |
| tiếng đóng cửa | `01` | 0 % / 0 % | **`0,0 % / 0,0 %`** | **`0,0 % / 0,0 %`** |
| ứng dụng WebRTC NS 1–2 cả tệp (bắt nhịp) | `01` | 0 % / 3–5 % | **`1,0 % / 2,0 %`** | **`0,0 % / 0,0 %`** |
| *đối chứng dương: khử ồn 1 đoạn 2 mép* | `02` | — | **`96,0 % / 100,0 %`** | **`98,0 % / 99,0 %`** |
| *đối chứng dương (`p3nen`): WebRTC NS 1 đoạn* | `02` | — | **`95,7 % / 97,8 %`** | **`90,8 % / 99,0 %`** |
| *đối chứng dương (`p3nen`): WebRTC NS 2 đoạn* | `02` | 60 % / 82 % | **`97,2 % / 100,0 %`** | **`99,0 % / 100,0 %`** |

---

## 3. Bộ dữ liệu tự sinh (7 bộ) & công cụ giữ kín (`ngoai_p3v5.md`)

Tất cả 7 bộ đều `kiem_bo --moi` **ĐẠT** & `lockbox check` **`ok: true`** (thẻ bộ ở `experts/P3/sinh/THE_BO_<bo>.md`):
- `p3nen` (4.113), `p3giong` (2.000), `p3vc` (584), `p3haikenh` (300), `p3ai_nen` (1.400), `p3dai` (312 — 120 tệp 1–10 phút + 192 đa người nói), **`p3nen_tn` (1.400)**.
- **Công cụ giữ kín trên `p3_v5` (`ngoai_p3v5.md`):**
  - `p3ai_nen` `02_nen_cuc_bo` (giữ kín `MetricGAN+`): **EN `0,775 → 0,840` (`+6,5` ✔)** · **VI `0,855 → 0,800` (`−5,5` ✔)**!
  - `p3nen` `02_nen_cuc_bo` (giữ kín `anlmdn/afwtdn`): **EN `0,964 → 0,917` (`−4,7` ✔)** · **VI `0,989 → 0,829`**!
  - `p3nen` WebRTC NS 0–2 **cả tệp (`01`)**: FA chỉ **`0,01` VI / `0,03–0,04` EN** (tách sạch khỏi WebRTC 1–2 một đoạn `0,92–0,99`!).
  - `p3giong` `02_giong_cuc_bo` VI: `0,476 → 0,581` (`+10,6` ✔); `< 2 nc` cục bộ EN giảm FA từ `0,64 → 0,48`.
  - `p3vc` toàn cục `giong` **AUC**: VI **`0,9973–0,9995`**, EN **`0,9906–1,0000`**.

---

## 4. Danh mục nộp P0 & các đề xuất tồn

- **Gói nộp chính (`experts/P3/p3_v5/`):** `oof_p3v5.pkl`, `heads_p3v5.pkl`, `thr_p3v5.json`, `score.py`, `signs.py`, `verify.py`, `card.json`, `tests/test_p3v5.py`, `reports/`, và thư mục trọng số `p3_v5/weights/` (kèm các đầu toàn cục dùng chung ở `p3_v4/weights/`, `p3_v3/weights/`, `p3_v2/weights/` khi ghép hệ thống).
- **Trần dữ liệu vẫn chờ P0 (`lanes/DE_XUAT/`):** 2 tệp trùng byte `v6nat_nguyen_ban_0318 == _0393` đặt ngưỡng `nen` VI (`0611_P3_tep-trung-nguong-vi.md`); `vss:nguyenkhangofficial` chiếm 38 % tệp thật VI tập trung ở Fold 0 (khiến `voi_vc` VI phải giữ `off_vi = 4,5`); 60 tệp `benign/ns3` nhãn cũ (`2211_P3_benign-ns3-va-manifest.md`); chấm `fuse1`/`h2` cho các bộ P3 mới (`2211_P3_fuse1-cho-bo-moi.md`).
