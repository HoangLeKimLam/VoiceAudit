# h01 — Tầng ĐỀ CỬ ứng viên cho kênh xoá (7b)

Agent nghiên cứu, 09/11/2026. Mã và số thô nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/nc0911/h01/`: `probe.py` (A–F), `probe2.py` (G–L), `probe3.py` (M–O), kết quả trong `out.txt`, `out2.txt`, `out3.txt`. Ba tệp chạy tổng cộng ≈ 70 s CPU (nice 19, OMP 2).

Mọi số dưới đây là **số thăm dò**, tính trên OOF natvi / naten cfg `goc`:
- vi tính theo dòng (b): ngưỡng đặt trên tệp thật không VSS, chấm tệp không VSS. en tính trên toàn bộ.
- Bỏ các tệp bị Constraint chuyển 04.
- Bản chấm là **t5** ở f03 = 0,4 %.
- Không dùng `p4_suatay_claude` và không dùng bộ nghe.

**Kết luận một dòng: THẤP cho mọi hướng chỉ thêm nguồn đề cử.** Lỗ đề cử chiếm 22 % mốc xoá vi và 10 % mốc en. Ở đúng các mốc đó, **không nguồn nào trong 8 nguồn** (fuse1, FT-2, 5 FT-3r, fu_e5) có bằng chứng: điểm trung vị chỉ bằng 1,5–2,3 % ngưỡng riêng của nguồn, và 0 % mốc có nguồn nào vượt ngưỡng. Phần lớn mốc trượt (69 % ở vi, 86 % ở en) **đã được đề cử** nhưng bị chấm thấp. Nếu đề cử hoàn hảo, F1 chỉ tăng +0,02 (thực tế) đến +0,07 (lạc quan) ở vi. Ngược lại, nếu chấm lại hoàn hảo trên đúng tập đề cử hiện tại, F1 lên 0,73 (vi) / 0,81 (en). Tức là đòn bẩy nằm ở bằng chứng tại mốc, không nằm ở đề cử.

## 0. Thước thăm dò (proxy 7b, dùng được làm cổng CPU 30 s)
**Cách tính.** Proxy làm lại phép chấm của `ghep_thu` theo các bước sau:
1. Giải mã bằng `D.decode_file`, rồi `F.cap_rows`, trên OOF t5.
2. Ngưỡng theo (ngôn ngữ, fold) = phân vị 99,6 % của điểm max trên tệp thật ở các fold khác.
3. Mốc xoá tính là bắt khi mối cách vùng dòng ≤ 0,5 s. Vì dòng = đỉnh ± 0,25 s, điều này tương đương **đỉnh cách mối ≤ 0,75 s**.
4. Không tính dòng vùng của TCN.

**Kiểm tái lập.**
- t5: vi (b) **0,401**, en **0,408** — trùng 3 chữ số với `bao_3_dong_p4_t5_ns004` / `ghep_thu_p4_t5_ns004`.
- fcombo @ 0,4 %: **0,364** — trùng `NGANSACH_CHAT.md`.

**Phân rã F1 của t5.**
| | R | P | F1 |
|---|---|---|---|
| vi | 0,283 | 0,686 | 0,401 |
| en | 0,281 | 0,741 | 0,408 |

Giữ nguyên P, muốn F1 = 0,65 thì cần **R ≥ 0,62 (vi) / 0,58 (en)**, tức recall phải tăng hơn gấp đôi.

## 1. Chẩn đoán từ số (lỗ nằm ở đâu, bao nhiêu điểm)

### 1.1 Trần đề cử (câu 1)
Cách đo: % mốc xoá có ít nhất một đỉnh cột 1 (top-8 / 16 s, cách nhau ≥ 0,3 s, sàn 0,02) trong **± 0,5 s**.
- n = 502 mốc vi, 541 mốc en.
- «Hợp 7 FT» = FT-2, B, D′, B s1, D′ s1, D3 (ft3v), B s2.
- Cột t5 = tập đỉnh khác 0 của 7 bản verify. Đây là đề cử **thực tế**: t5 đã là hợp đề cử của fuse1, fu_ft3b, fu_ft3d, fu_e3, fu_ebd, fu_e5, fu_e4. Riêng cột này đo ở ± 0,75 s.

| nhóm | n | fuse1 | FT-2 riêng | 5 FT-3r (khoảng) | fu_e5 | hợp 7 FT | hợp fuse1 + FT + e5 | t5 (± 0,75) |
|---|---|---|---|---|---|---|---|---|
| vi tất cả | 502 | 68 % | 77 % | 70–72 % | 65 % | 90 % | 90 % | 78 % |
| vi thường | 205 | 71 | 80 | 73–76 | 70 | 88 | 89 | 80 |
| **vi kỹ** | 109 | **51** | 65 | 54–59 | **40** | 84 | 85 | **66** |
| vi vụng | 88 | 82 | 85 | 78–86 | 85 | 97 | 98 | 91 |
| vi đa thao tác | 100 | 68 | 77 | 65–70 | 63 | 92 | 93 | 79 |
| en tất cả | 541 | 85 | 89 | 82–84 | 84 | 95 | 96 | 90 |
| en thường | 370 | 88 | 91 | 84–88 | 87 | 97 | 97 | 92 |
| **en kỹ** | 71 | **66** | 77 | 62–70 | 62 | 87 | 87 | **75** |
| en vụng | 53 | 92 | 96 | 89–94 | 94 | 98 | 100 | 100 |

Ở ± 0,1 s (dung sai nhãn học của verify), phủ thấp hơn:
- vi: fuse1 64 %, FT-2 71 %, hợp 84 %, t5 72 %.
- en: fuse1 84 %, FT-2 88 %, hợp 94 %, t5 89 %.

**Thứ chặn đề cử là sàn 0,02, không phải trần k = 8.** Phủ ± 0,1 s của fuse1 theo từng biến thể:
| biến thể | vi | en |
|---|---|---|
| k 8, sàn 0,02 (hiện tại) | 64 % | 84 % |
| k 16, sàn 0,02 | 64 % | 84 % |
| k 8, sàn 0 | 84 % | 96 % |

**Một số đọc thêm từ bảng:**
- FT-2 đứng riêng (trước khi trộn) đề cử nhiều hơn fuse1: +9 điểm ở vi, +14 điểm ở vi kỹ. Nghĩa là nửa TCN trong fuse1 kéo đỉnh xoá xuống.
- fu_e5 đề cử **kém** fuse1 ở vi kỹ (40 so với 51 %). Khớp với kết quả vfdt5e5 «không hơn».

### 1.2 Mốc nào bị bỏ sót (câu 1, phần hai)
Chia mốc thành ba trạng thái:
- **bắt**: t5 bắt được.
- **chấm lại**: có đỉnh t5 trong ± 0,75 s nhưng không bắt.
- **đề cử**: không có đỉnh nào.

«Trong lặng» = năng lượng 10 ms tại mối < p10 + 0,25 (p95 − p10) của tệp.

| | n | trong lặng | meta `cat_o_khoang_lang_dai` | có fade | fuse1 tại mối (trung vị) |
|---|---|---|---|---|---|
| vi bắt | 142 | 8 % | 11 % | 39 % | 0,934 |
| vi chấm lại | 252 | 30 % | 33 % | 62 % | 0,086 |
| **vi đề cử** | 108 | **49 %** | 44 % | 81 % | **0,001** (100 % < 0,02) |
| en bắt | 152 | 6 % | 8 % | 49 % | 0,967 |
| en chấm lại | 337 | 20 % | 16 % | 67 % | 0,363 |
| **en đề cử** | 52 | **42 %** | 40 % | 83 % | **0,001** (100 % < 0,02) |

**Theo thủ thuật** (meta của bộ sinh):
| thủ thuật | n | không đề cử | bắt |
|---|---|---|---|
| `cat_o_khoang_lang_dai` + `diem_qua_0` (kiểu kỹ) | 232 | 30 % | 12 % |
| `lam_muot_20ms` | 90 | 37 % | 8 % |
| `cat_lem_tu` + `khong_lam_muot` (vụng) | 204 | 8 % | 37 % |

**Theo nguồn:**
- vi: không lệch nguồn. Tỉ lệ không đề cử: celeb 22 %, vox 21 %.
- en: tỉ lệ không đề cử edacc 13 %, ami 12 %, voxp 6 %. Riêng **edacc chỉ bắt được 18 %** (voxp 33 %).

**Theo vị trí mối:**
| | trong lặng: không đề cử | trong lặng: bắt | trong dòng lời: không đề cử | trong dòng lời: bắt |
|---|---|---|---|---|
| vi | 38 % | 9 % | 15 % | 36 % |
| en | 22 % | 9 % | 7 % | 32 % |

### 1.3 Đề cử → bắt, và tách lỗ (câu 2)
| nhóm | bắt | có đỉnh t5 | bắt / có đỉnh | **lỗ đề cử** | **lỗ chấm lại** |
|---|---|---|---|---|---|
| vi tất cả | 28 % | 78 % | 36 % | **22 %** | **50 %** |
| vi thường | 36 | 80 | 45 | 20 | 43 |
| vi kỹ | 9 | 66 | 14 | 34 | 57 |
| vi vụng | 43 | 91 | 48 | 9 | 48 |
| en tất cả | 28 | 90 | 31 | **10 %** | **62 %** |
| en thường | 29 | 92 | 32 | 8 | 63 |
| en kỹ | 13 | 75 | 17 | 25 | 62 |
| en vụng | 45 | 100 | 45 | 0 | 55 |

Tính trên số mốc trượt, **69 % (vi) / 86 % (en) nằm ở tầng chấm lại**. Sáu quan sát dưới đây cho thấy vì sao.

**(a) Bắt gần như là hàm tất định của điểm fuse1 tại mối** (max trong ± 0,1 s):
| fuse1 tại mối | < 0,02 | 0,02–0,1 | 0,1–0,5 | 0,5–0,9 | ≥ 0,9 |
|---|---|---|---|---|---|
| vi | 1 % (n 176) | 0 % (64) | 9 % (67) | 49 % (109) | 95 % (86) |
| en | 0 % (83) | 0 % (66) | 3 % (105) | 30 % (128) | 70 % (159) |

Đối chiếu tệp thật: số tệp có max fuse1 cột xoá > 0,9 chỉ là 1 / 581 (vi) và 4 / 679 (en); > 0,5 là 27 và 25. Verify chủ yếu xếp lại thứ tự **bên trong dải fuse1 cao**.

**(b) Bằng chứng của cả 8 nguồn tại mốc trượt.** Tỉ số = điểm tại mối / ngưỡng 0,4 % riêng của nguồn đó (cột 1, tệp thật fold khác).
| | tỉ số max (trung vị) | có ≥ 1 nguồn vượt ngưỡng riêng | OR muộn 8 nguồn, ngưỡng chung 0,4 % |
|---|---|---|---|
| vi đề cử | **0,015** | **0 %** | 0 % |
| vi chấm lại | 0,95 | 15 % | 1 % |
| vi bắt | 1,08 | 87 % | 39 % |
| en đề cử | **0,023** | **0 %** | 0 % |
| en chấm lại | 1,00 | 37 % | 8 % |
| en bắt | 1,03 | 89 % | 36 % |

→ Mốc chưa được đề cử thì **không thành viên FT nào thấy**. Hợp đề cử chỉ thêm những đỉnh rất nhỏ (điểm ~0,001), do may theo thứ hạng.

**(c) Mốc đề cử một phần không bao giờ được bắt.** Đây là những mốc chỉ 1–6 trong 7 bản verify có đỉnh trong ± 0,1 s: 86 mốc vi, 79 mốc en.
- Bắt **0 %** dưới mọi cách gộp: trung bình (t5), max, trung bình trên các bản có đề cử.
- Ngược lại, 141 / 142 mốc vi và 152 / 152 mốc en được bắt đều có đủ 7 bản đề cử.

**(d) Phép trộn cột xoá đặt trần.** Công thức hiện tại: xoá = 0,5 logit(HGB) + 0,5 logit(p6). Với p6 = 0,02, muốn vượt ngưỡng t5 thì HGB phải đạt:
- ≥ 0,992 ở vi (ngưỡng ≈ 0,62);
- ≥ 0,999 ở en (ngưỡng ≈ 0,83).

Mọi ứng viên mới ở chỗ p6 ≈ 0 vì thế bị chặn về cấu tạo. Đây đúng là lý do `fz` từng tăng phủ 68 → 83 % mà F1 vẫn giảm.

**(e) Lệch nhãn học so với thước chấm.** Verify học với nhãn dương = đỉnh cách mối ≤ 0,1 s, trong khi thước tính trúng tới 0,75 s.
- Số đỉnh fuse1 nằm ở (0,1; 0,75] s quanh mốc xoá, tức bị học là ÂM dù chấm sẽ tính TRÚNG: **55 ở vi** (so với 321 đỉnh dương), 18 ở en.
- Số mốc chỉ có đỉnh lệch kiểu đó: 36 / 502 = 7 % ở vi, và bắt được **3 %**; en 5 / 541.

**(f) Ngưỡng xoá do vài tệp thật quyết định** (chỉ quan sát, không đề xuất đổi thước):
- vi: ngưỡng t5 = 0,60–0,64, do khoảng 2 tệp mỗi phần bù fold đặt (cao nhất celeb 0,81, vox 0,71, celeb 0,62).
- en: ngưỡng = 0,81–0,84; 5 / 6 điểm max cao nhất là VoxPopuli (0,95 / 0,89 / 0,84 / 0,83 / 0,75).

**Trần F1 (giữ P).**
| | hiện tại | đề cử hoàn hảo, mốc thêm bắt như mốc trong lặng (9 %) | đề cử hoàn hảo, bắt như mốc trong dòng lời (32–36 %) | chấm lại hoàn hảo trên đề cử hiện tại |
|---|---|---|---|---|
| vi | 0,401 | 0,419 (+0,018) | 0,472 (+0,071) | **0,732** (R 0,78) |
| en | 0,407 | 0,416 (+0,009) | 0,439 (+0,032) | **0,814** (R 0,90) |

Cột thứ ba là cận trên lỏng: (b) cho thấy mốc chưa đề cử có bằng chứng ≈ 0.

## 2. Ý tưởng (xếp hạng)
1. **I1 — Khớp nhãn học của verify với thước chấm, cộng «đỉnh tinh chỉnh» (snap).** Rẻ, đáng thử, tăng nhỏ.
   - Nhãn: ở cột xoá, ứng viên cách mối 0,1–0,75 s được **bỏ khỏi tập học**, thay vì học là âm.
   - Snap: dời ứng viên về điểm tốt nhất trong ± 0,3 s (max của FT-2 cột 1, hoặc điểm có gián đoạn hai phía lớn nhất), rồi mới tính 44 đặc trưng.
2. **I2 — Hợp đề cử từ FT-2 riêng / các thành viên FT-3r / fu_e5.** Thấp, **bị bác bằng số**: phủ ± 0,5 s tăng +22 điểm ở vi, nhưng (b) và (c) cho 0 % bằng chứng ở mốc thêm. Thử gộp 7 bản verify theo các cách khác (bảng ở §4) đều không hơn.
3. **I3 — Đề cử ranh giới từ / khoảng lặng.** Thấp.
   - Nguồn: VAD năng lượng; CTC của `wav2vec2-base-vietnamese-250h` (sản phẩm đã tải để làm mặt nạ tiếng nói, `v6/product/tai_mo_hinh.py`); whisper cho en.
   - Phủ 59–62 % mốc «đề cử» ở ± 0,1 s, 88–91 % ở ± 0,5 s.
   - Đổi lại, tệp thật có 1,3–1,9 ứng viên / s, tức ≈ 13–19 ứng viên / tệp so với 8 hiện nay.
4. **I4 — Kênh chấm riêng, không trộn p6, cho ứng viên ngoài fuse1** (để gỡ trần ở (d)). Thấp. Chỉ có nghĩa khi I3 tìm ra một nguồn có bằng chứng độc lập. `m1` (bỏ trộn cho mọi ứng viên) đã đóng: 0,399 → 0,274.

## 3. Cơ chế
- **I1:**
  - Thước 7b coi một dòng xoá là trúng khi đỉnh cách mối ≤ 0,75 s, trong khi HGB lại học chính những đỉnh đó là âm. Kết quả là HGB học cách **dìm đúng các đỉnh sẽ thành TP**.
  - Đặc trưng hai phía (cửa ± 300 ms) tính tại đỉnh lệch 0,1–0,75 s thì đo sai chỗ. Snap đưa cửa về đúng chỗ bất liên tục mạnh nhất.
- **I2:** cơ chế giả định là các thành viên học khác nhau nên thấy những mốc khác nhau. Số đo **bác** giả định này cho mốc xoá: mốc mà fuse1 bỏ sót có điểm ~0,001 ở mọi thành viên.
- **I3:**
  - Mốc xoá được cắt tại ranh giới từ (Assumption), nên ứng viên từ ranh giới từ / khoảng lặng phủ gần trọn theo cấu tạo.
  - Bằng chứng phải đến từ đặc trưng vật lý của vùng ngừng. Lần trước (h01 0711) đặc trưng này chỉ đạt AUC 0,6–0,86 và bắt 0–10 % ở ngân sách. Tài liệu cũng cho thấy cắt ở chỗ lặng trong cùng bản ghi gần như không để lại dấu (Moussa 2022).

## 4. Bằng chứng
**Thăm dò** (§1, chi tiết trong `out*.txt`). Thêm bảng gộp lại cột xoá từ 7 bản verify:
- Cột ghép giữ vfdt5.
- Ngưỡng đặt lại ở 0,4 %.
- «mf» = trước khi gộp, lấy max trong cửa ± 5 khung để căn đỉnh của các bản cho trùng nhau.

| gộp | vi (b) R / P / F1 | en R / P / F1 |
|---|---|---|
| trung bình (= t5) | 0,283 / 0,686 / **0,401** | 0,281 / 0,741 / **0,408** |
| mf + trung bình | 0,273 / 0,729 / 0,397 | 0,279 / 0,726 / 0,403 |
| mf + trung bình 2 bản cao nhất | 0,253 / 0,726 / 0,375 | 0,311 / 0,721 / **0,434** |
| mf + trung bình trên bản có đề cử | 0,257 / 0,721 / 0,379 | 0,275 / 0,730 / 0,400 |
| mf + max | 0,259 / 0,756 / 0,386 | 0,231 / 0,740 / 0,352 |
| chỉ fcombo | 0,247 / 0,693 / 0,364 | 0,235 / 0,734 / 0,356 |

Không cách nào thắng trên cả vi và en (top-2: en +0,026 nhưng vi −0,026). → Hợp đề cử ở tầng verify **không** phải đòn bẩy: ngưỡng trên tệp thật tăng theo đúng mức.

**Tài liệu:**
| Nguồn | Năm | Nội dung chính | Giấy phép | Liên quan |
|---|---|---|---|---|
| Xue et al., *Unifying Speech Editing Detection and Content Localization via Prior-Enhanced Audio LLMs* (PELM), [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | 2026 | Detector khung khó bắt **xoá** vì phần bị bỏ không để lại vết nghe được. Đề xuất: tiêm prior cấp **từ** từ detector khung vào audio LLM. Bộ AiEdit (≈ 140 h, hai ngôn ngữ, gồm thêm / xoá / sửa) | Trang abstract không nêu giấy phép; AiEdit ở HF `JunXueTech/AiEdit`, phải kiểm thẻ dữ liệu | Khớp chẩn đoán «xoá không vết». Nhưng AiEdit sửa bằng hệ sửa giọng thần kinh, thuộc phạm vi P5 hơn là cắt lời thật. Chưa có số riêng cho xoá |
| Wang et al., *Word-Anchored Temporal Forgery Localization* (WAFL), [arXiv 2603.06220](https://arxiv.org/abs/2603.06220) | 2026 | Định vị = phân loại nhị phân **từng token từ** (ranh giới từ lấy từ công cụ nhận dạng lời); nhóm cs.CV | Không có mã | Ủng hộ cách đặt ứng viên theo từ của I3, nhưng là cho giả mạo sinh máy, không cho cắt lời thật |
| Moussa et al., ICPR-W, arXiv 2207.14682 (trích lại từ h01 0711) | 2022 | Nối tại chỗ lặng trong cùng bản ghi chỉ đạt J 17–21 %, ngẫu nhiên là 16,7 % | — | Phần chấm của I3 khó thành |

**Phân biệt bằng chứng với suy đoán.** Mức tăng của I1 là suy đoán, chưa đo. Mọi khẳng định «lỗ nằm ở chấm lại / ở bằng chứng gốc» là số đo.

## 5. Khác gì các hướng đã đóng
- **`fz` / `kcombo_z`** (đề cử bằng bước nhảy khung XLS-R): đã đóng vì phủ tăng mà F1 giảm. Thăm dò này đưa ra **lý do định lượng** cho kết quả đó, cụ thể là (b), (c), (d). Nó không đề xuất lại hướng đó.
- **§19.C** (đề cử tương đối / TRACE) và **vfdt5e5** (đề cử từ fuse1″): ở đây đo **mới** cho các thành viên FT-3r sau 08/11 và cho cả hợp đề cử. Kết quả: fu_e5 đề cử kém fuse1 ở vi kỹ, và hợp đề cử thêm toàn mốc bằng chứng ≈ 0.
- **h01 0711** (khoảng lặng): lần đó đo ở ± 0,1 s, không gắn với t5. Lần này đo theo đúng luật trúng ± 0,75 s, tách đề cử / chấm lại, và đo bằng chứng của 8 nguồn tại mốc trượt.
- **Trộn muộn tầng verify:** đóng cho cả hai kênh (t3). Ở đây thử 5 cách gộp khác trên **riêng cột xoá**, coi như phép hợp đề cử; cả 5 đều không qua.
- **I1 chưa ai thử:** đổi luật nhãn học của cột xoá cho khớp `seg_match` (0,5 s + nửa dòng 0,25 s), cộng snap vị trí.

## 6. Cách làm trong khung P4 (I1)
1. **Nhãn.** Thêm chế độ nhãn cho kênh xoá trong `cham_bo_moi` (trong `hoc_fold`, hoặc một lớp bọc `labels_at`):
   - d ≤ 0,1 s: dương;
   - 0,1 < d ≤ 0,75 s: bỏ khỏi tập học;
   - còn lại: âm.

   Đặc trưng **không đổi**, vì `verify_feats.pkl` đã có (t, c) và meta. Chỉ phải học lại 5 fold HGB, CPU vài phút. OOF vẫn theo `person_fold`.
2. **Snap** (bước 2, chỉ làm nếu bước 1 không âm): trước `peak_feats`, dời t về argmax của FT-2 cột 1 trong ± 15 khung. Bước này phải tính lại đặc trưng (`dac_trung_nat`), CPU khoảng 1 giờ ở 16 job.
3. **Thứ tự chạy:** làm trên fcombo trước, so với proxy 0,364. Qua thì mới đưa sang 6 bản `v*` (`--p6-tron <tag>`), dựng lại t5′ = ghép vfdt5 + xoá là trung bình 7 bản mới.
4. **Ngân sách và RTF:** ngưỡng tệp thật 0,4 % như cũ. RTF thêm bằng 0 (snap là một argmax).

**Ghi chú RTF cho I2 / I3:**
- I2 đòi chạy các nhánh thành viên FT trong sản phẩm. Theo §25, mỗi nhánh tốn thêm ≈ +50 % chi phí FT, vượt 0,06.
- I3: VAD năng lượng ≈ 0,0005. CTC vi ≈ 0 nếu sản phẩm đã chạy (cần P0 xác nhận). Chấm 13–19 ứng viên / tệp ≈ +0,002 (ước từ RTF của verify_v1).

## 7. Ước lượng tăng điểm
| ý tưởng | vi 7b | en 7b | căn cứ |
|---|---|---|---|
| I1 | +0,005 … +0,015 | ≈ 0 | 7 % mốc vi có đỉnh lệch, đang bắt 3 %; nếu lên mức 15–30 % thì R +1…+2 điểm. Ở en chỉ 1 % mốc |
| I2 | ≈ 0 (đo) | ≈ 0 (đo) | §1.3 (b), (c); bảng gộp ở §4 |
| I3 | 0 … +0,018 | 0 … +0,009 | Trần với tỉ lệ bắt 9 % như mốc trong lặng hiện nay; dễ âm vì số ứng viên tăng thì ngưỡng tăng |
| Toàn bộ tầng đề cử, cận trên | ≤ +0,07 | ≤ +0,03 | Đề cử hoàn hảo và mốc thêm được bắt như mốc trong dòng lời |

Khoảng cách tới chỉ tiêu là +0,25 ở vi và +0,24 ở en. **Tầng đề cử đóng góp tối đa ~28 % (vi) / ~13 % (en) khoảng cách đó; thực tế < 8 %.**

## 8. Chi phí
| ý tưởng | công | GPU | CPU |
|---|---|---|---|
| I1 bước 1 | ½ ngày | 0 | < 1 h |
| I1 bước 2 | ½ ngày | 0 | ≈ 1–2 h |
| I1 lan sang 7 bản + t5′ | — | 0 | ≈ 3–4 h, chạy qua khoá chung |
| I3 + I4 | 2–3 ngày | 0 (nếu dùng CTC vi có sẵn) | — |

## 9. Rủi ro
- **Lệch chọn OOF:** I1 là một lựa chọn duy nhất định trước, nên lệch nhỏ.
- **Đỉnh trùng sinh FP:** bỏ đỉnh lệch khỏi tập học có thể làm HGB nâng cả hai đỉnh cạnh một mối. Một mối chỉ tính một TP, nên mỗi đỉnh thừa trong cùng vùng là một FP. Phải theo dõi P, không chỉ R.
- **I3:** nhiều ứng viên / tệp hơn thì max trên tệp thật cao hơn, nên ngưỡng lên (bài học `fz`). Kênh ứng dụng (DTX / NS) còn tạo khoảng lặng giả.
- **Proxy không phủ hết thước:** proxy bỏ dòng vùng và tương tác của nó trong `cap_rows`. Đã khớp 2 / 2 bản, nhưng vẫn phải đo chính thức bằng `ghep_thu`.

## 10. Cổng đo
1. **Proxy CPU** (`probe.py::danh_gia`, ≈ 30 s), so với fcombo @ 0,4 %:
   - vi (b) 7b ≥ 0,374 (+0,01);
   - en 7b ≥ 0,356;
   - vu oan xoá trên tệp thật không tăng.
2. **Chính thức** (agent chính chạy): `ghep_thu --name p4_t5l --col ghep=…t5l.pkl:0 --col xoa=…t5l.pkl:1 --f03 0.004 --freg 0.005 --fh 0.0025`, rồi `bao_3_dong.py --f03 0.004` và `bao_3_dong_en.py`. So với t5:
   - vi (b) 7b ≥ 0,411;
   - 7a vi / en không giảm;
   - vu oan (b) ≤ 5 / 570;
   - en thô 0 / 53;
   - en 7b không giảm.

   Thua bất kỳ điều nào → đóng I1.

## 11. Kết luận
- **Tầng đề cử: THẤP.**
  - Trần đề cử thực tế của t5 (± 0,75 s) là 78 % (vi) / 90 % (en). Chấm lại hoàn hảo trên chính tập đó đã cho F1 0,73 / 0,81, cao hơn chỉ tiêu 0,65.
  - Mốc chưa đề cử (22 % / 10 %) có bằng chứng ≈ 0 ở cả 8 nguồn. Hợp đề cử (I2) đo ra ≈ 0; I3 có trần ≤ +0,02.
- **Đáng thử, rẻ: I1** — sửa nhãn học cột xoá cho khớp luật trúng 0,75 s, cộng snap. +0,005…+0,015 ở vi, 0 GPU, RTF 0.
- **Đòn bẩy thật nằm ngoài tầng đề cử.** Đó là các mốc đã đề cử mà fuse1 chỉ cho 0,02–0,9:
  - vi 240 mốc (48 %), bắt 0–49 %;
  - en 299 mốc (55 %), bắt 0–30 %.

  Chỉ 15 % (vi) / 37 % (en) số mốc này có một thành viên FT nào vượt ngưỡng riêng. Vì vậy cần **thông tin mới tại mối**, không phải thêm thành viên hay thêm ứng viên. Nhóm cần ưu tiên: mối trong lặng / kỹ (vi kỹ bắt 9 %, `lam_muot_20ms` 8 %) và en EDACC (18 %).

## Pha A4 — làm thật I1 (09/11 17:30; chi tiết ở `experts/P4/dem/NHAN_LECH.md`)
**Mã.** `experts/P4/nhan_lech.py`: vá `cham_bo_moi.hoc_fold` lúc chạy, có selftest. Sinh ra `experts/P4/oof/vnl.pkl` và `vnls.pkl`; hàm `danh_gia` tự ghi 2 dòng vào `LEDGER.md`.

**Kết quả vnl** (bỏ các ứng viên lệch 0,1–0,75 s khỏi tập học kênh xoá), so với `vctl`:
- **vi (b): F1 +0,019 @ 0,4 %** (0,364 → 0,383); +0,038 / +0,010 / +0,012 / −0,001 ở FPR 0,2 / 0,75 / 1 / 2 %. 4 / 5 fold dương. Cặp mốc chỉ một bên bắt 12 so với 3 (p ≈ 0,035).
- en: +0,014 @ 0,4 %, nhưng dải đuôi lẫn lộn (−0,013 … +0,012), 3 / 5 fold dương → nằm trong nhiễu.
- **Giá phải trả:** vu oan 03 vi tăng 5 → 7 / 570 @ 0,4 % (proxy). LEDGER @ 0,5 %: FA03 (b) 0,011 → 0,016, en 7a 0,828 → 0,824.
- Ước lượng trước khi làm (+0,005…+0,015 vi) **trúng ở mức cận trên**.

**Kết quả vnls (cộng dời đỉnh về argmax FT-2): âm.** Cùng cột ghép, ΔF1 vi −0,004, en −0,009 @ 0,4 %. **Đóng.**

**Trong t5:** chỉ thay fcombo bằng vnl thì ΔF1 = 0,000 / −0,002. Lý do: t5 chỉ bắt mốc mà đủ 7 bản cùng đề cử. Muốn có tác dụng phải sửa nhãn cả 7 bản (6 lần chạy × ≈ 7 phút CPU); lệnh ở `NHAN_LECH.md`.

**Kết luận A4: đáng thử tiếp, với điều kiện ghep_thu xác nhận.**
1. Agent chính chạy `ghep_thu p4_vnl` @ f03 0,4 %.
2. Nếu vu oan vi (b) không vượt 5 / 570, dựng `t5nl` (7 bản đều sửa nhãn).
3. Nếu vu oan tăng, đóng I1.

**Cập nhật 09/11 (Claude): ĐÃ ĐÓNG theo cổng vu oan** — ghep_thu chính thức p4_vnl_ns004 @ 0,4 %: vi (b) 7b 0,364 → 0,383 nhưng vu oan 5 → 7/570; en 7b 0,356 → 0,369 (CONTEXT #86).
