# BAO sua_nguoi — bộ học mô phỏng «kiểu NGƯỜI sửa» cho requirement «tập sửa tay ≥ 60 %» (17/11)

Agent `sua_nguoi` (P4). Mã: `experts/P4/n1116/sua_nguoi/{sinh_nguoi.py, hoc_nguoi.py, h6ng.py, cong_ng.py, kiem.sh}`. Cache: `experts/P4/cache/n1116_sua_nguoi/` (≤ 30 GB). Bộ: `data_labels/v6/p4_dd_nguoi_{vi,en}`. Job: `9n_*`.

**Trạng thái (17/11 20:25): bộ sinh xong, kiem_bo ĐẠT; `9n_10_cache` xong (14 680 hàng, 1 597 s, VRAM đỉnh 1 107 MiB / reserved 1 144); `9n_11_hoc_f0` đang chạy (cuda1 chung 3 job → 0,71 s/bước, ~45 phút / fold; reserved 1 212 MiB). CHƯA có số mô hình.** Cổng đặt ở §3 trước khi chạy.

| bộ | tệp | giờ | người | xoá / thay / chèn | kiểu (cứng / fade / daw / video / podcast / cả lặng) | xuất WAV / AAC / MP3 · chuẩn hoá | nguồn nat / dd | kiem_bo |
|---|---|---|---|---|---|---|---|---|
| `p4_dd_nguoi_vi` | 2 014 | 5,65 | 188 | 672 / 671 / 671 | 537 / 377 / 365 / 317 / 160 / 258 | 895 / 722 / 397 · 822 | 1 800 / 214 | **ĐẠT** + lockbox ok |
| `p4_dd_nguoi_en` | 2 007 | 5,53 | 387 | 669 / 669 / 669 | 579 / 362 / 311 / 340 / 173 / 242 | 848 / 738 / 421 · 810 | 1 800 / 207 | **ĐẠT** + lockbox ok |

Bảng hàng học (`9n_03_bang`): 14 680 hàng = mốc xoá 1 341 (y 1) + mốc ghép 5 360 + âm trong tệp sửa 3 958 + đối chứng tệp gốc 4 021; fold 3 332 / 2 839 / 2 881 / 2 719 / 2 909; vi 7 361.
Sự cố: `9n_01` vào `loi/` vì kiem_bo báo 24 id trùng với bộ smoke của chính tôi (`p4_dd_nguoi_smoke`, cùng tiền tố). Đã chuyển bộ smoke sang `experts/P4/cache/n1116_sua_nguoi/smoke_bo_p4_dd_nguoi_smoke` (không xoá), chạy lại `kiem.sh p4_dd_nguoi_vi` tay → ĐẠT; bỏ điều kiện `xong/9n_01` khỏi DEP của `9n_03` (điều kiện kiem_bo giữ nguyên). Nguồn cho «khác bản ghi» ít (vi 27, en 87) vì `recording` của hosts vox / celeb = người; «cung_ban_ghi» ở đây là TỆP khác cùng người.

Vấn đề: ứng viên FTBE trên `p4_suatay_claude` vi thay / chèn / xoá 38 / 38 / 19 %, en 54 / 63 / 44 % (chỉ tiêu 60 %); `p4_suatay_mophong` ×0,2–0,45; `p4_xoakhop_mophong` ×0,2–0,4; `p4_catlang_B` en thay 0 %. Giả thuyết: bộ sinh dữ liệu học khác cách người thật sửa.

Ràng buộc đã giữ: không mở wav nào của tập chỉ chấm. Chỉ dùng số tổng (bảng trên), README của các bộ chấm, và mã tạo bộ chấm (`claude_sua_tay.py`, `mo_phong_tay.py`) để biết công cụ. Xem chỗ yếu §6.

## 1. Người thật sửa lời thế nào (nguồn công khai đã đọc)

| # | Thao tác người thật | Dấu vết để lại | Nguồn |
|---|---|---|---|
| H1 | Audacity Cut / Delete: bỏ vùng chọn, phần sau dồn sang trái, **không có fade / crossfade tự động** | nối thẳng, có thể có bước nhảy biên độ (tiếng «tách») | [Audacity manual — Edit menu](https://manual.audacityteam.org/man/edit_menu.html) |
| H2 | Chọn vùng **bằng mắt trên dạng sóng**: phóng to, tìm ranh giới giữa hai âm, nghe lại, làm lại nếu mối nối nghe sai; LibriVox khuyên kết thúc vùng xoá trong khoảng lặng rồi tỉa lặng cho tới khi nghe tự nhiên | mốc cắt ở chỗ năng lượng thấp gần ranh giới từ, không phải điểm giữa khe theo ASR; khoảng lặng sau sửa do người tỉa | [LibriVox wiki — Deleting Errors in Audacity](https://wiki.librivox.org/index.php/Deleting_Errors_in_Audacity) |
| H3 | Phím **Z** («At Zero Crossings» / «Find Zero Crossings»): dời mép vùng chọn rất ít, tới điểm qua 0 đi lên có biên độ trung bình lân cận thấp nhất (không nhất thiết là điểm gần nhất), để bớt tiếng click. Chỉ người cẩn thận mới bấm | mép cắt ở điểm qua 0 → không có bước nhảy biên độ | [Audacity manual — At Zero Crossings](https://manual.audacityteam.org/man/select_menu_at_zero_crossings.html), LibriVox (trên) |
| H4 | Audacity **Crossfade Clips**: không có tham số; độ dài = phần người chọn; dùng khi không có điểm qua 0 thuận tiện | crossfade chồng lấn do người chọn độ dài | [Audacity manual — Crossfade Clips](https://manual.audacityteam.org/man/crossfade_clips.html) |
| H5 | Audacity **Fade In / Fade Out** (tuyến tính, áp riêng lên một vùng nhỏ ở mỗi mép) | biên độ «lõm» về 0 ở mối nối, không phải trộn chồng | quy trình `HUONG_DAN_SUA_TAY.md` («được làm mượt (fade, chỉnh âm lượng)») + Audacity manual |
| H6 | REAPER: «Default media item fade length» và tuỳ chọn «Crossfade (overlap) items when splitting» — độ dài mặc định thường được ghi là **10 ms** | fade / crossfade ngắn ~10 ms ở mọi điểm tách | [Cockos wiki — Project Defaults](https://www.cockos.com/wiki/index.php/Preferences_Project_Defaults), [Reaper Accessibility wiki](https://reaperaccessibility.com/wiki/Reaper_Preferences_General) (10 ms chưa có xác nhận từ tài liệu chính thức) |
| H7 | Cubase (dựng podcast): Cut Time (dồn trái), **Auto Fades** áp khi phát; macro «Cut Time And Fade» thêm fade ngắn hai bên; hơi thở thì giảm ~6 dB thay vì xoá; khác micro thì dùng match EQ | fade ngắn ở mọi chỗ cắt; hơi thở còn nhưng nhỏ đi | [Sound On Sound — Podcast dialogue editing in Cubase](https://www.soundonsound.com/techniques/podcast-dialogue-editing-cubase) |
| H8 | Audition multitrack: crossfade tự động khi hai clip chồng lên nhau (Preferences + Clip ▸ Automatic Crossfades), đường Linear hoặc Cosine; **Match Loudness** đo cả clip rồi chỉnh gain theo chuẩn (vd EBU R128 −23 LUFS) | crossfade theo độ chồng; âm lượng khớp theo **cả clip**, không theo vùng sát mối nối | [Adobe Audition — match, fade, mix clip volume](https://helpx.adobe.com/dk/audition/desktop/mixing-multitrack-sessions/clip-volume-matching-fading-mixing.html), [Adobe — Match Loudness](https://helpx.adobe.com/audition/using/match-loudness.html) |
| H9 | Premiere: chuyển cảnh âm thanh mặc định Constant Power, dài mặc định 1 s (Ctrl+Shift+D); Essential Sound «Auto-Match» chỉ đặt gain của clip về −23 LUFS (clip quá ngắn thì không đo được) | crossfade công suất không đổi; gain của đoạn dán do máy đặt theo LUFS; mốc cắt theo **lưới khung hình** | [PremiumBeat — default transitions](https://www.premiumbeat.com/blog/quickly-applying-default-transitions-in-premiere-pro), [Adobe community — Auto-Match](https://community.adobe.com/t5/premiere-pro-bugs/auto-match-volume-is-simply-lowering-volume-not-matching-volume/idc-p/14870816) |
| H10 | CapCut / app điện thoại: Split rồi xoá đoạn giữa, các clip **tự dồn khít**; fade phải bật tay (các hướng dẫn gợi ý 1–2 s, cho nhạc) | nối thẳng ở biên khung hình, thường không fade | [vidpros — How to edit audio on CapCut](https://vidpros.com/how-to-edit-audio-on-capcut/), [geekchamp — remove split in CapCut](https://geekchamp.com/?p=240434) (nguồn bên thứ ba; tài liệu chính thức của CapCut không mô tả) |
| H11 | Biên tập lời chuyên nghiệp: cắt **trên phụ âm tắc** (t, k, p) vì trước tiếng bật có khoảng im; mối nối lộ khi tiếng nền đổi đột ngột ở chỗ cắt | mối nối nằm trong từ, ngay trước tiếng bật | [Podcast Engineering School — Mid-word edit points](https://podcastengineeringschool.com/mid-word-edit-points/), Lynda «Cutting plosives» |
| H12 | Lấp khoảng trống bằng **room tone** (thu 30–60 s tiếng phòng) hoặc chép một đoạn lặng ngắn từ chỗ khác trong bản ghi; crossfade lời 2–10 ms, crossfade room tone / khác lần thu 20–100 ms; > 50 ms làm nhoè lời | khe sau sửa là tiếng nền lặp lại, có thể lệch phổ so với nền thật | LibriVox (trên), [frame.io — room tone](https://workflow.frame.io/guide/roomtone), [videomaker — hide audio transitions](https://www.videomaker.com/how-to/audio-how-to/audio-editing/how-to-hide-audio-transitions-for-a-cleaner-sounding-video/) |
| H13 | Xuất: chuẩn hoá loudness trên WAV **rồi mới** mã hoá; podcast −16 LUFS (stereo) / −19 LUFS (mono), đỉnh thật ≤ −1 dBTP; MP3 / AAC | gain toàn tệp + giới hạn đỉnh, rồi **một lần** mã hoá cho cả tệp (mối nối đi qua codec) | [Descript — podcast loudness](https://descript.com/blog/article/podcast-loudness-standard-getting-the-right-volume), [podnews — LUFS FAQ](https://podnews.net/article/lufs-lkfs-for-podcasters) |
| H14 | AAC có encoder delay (priming, thường 2 112 mẫu; ffmpeg 1 024, FDK 2 048), báo trong `iTunSMPB` / edit list; thiếu thì bộ giải mã đoán | mốc lệch vài chục ms nếu không bù | [Apple TN2258](https://developer.apple.com/library/mac/technotes/tn2258/_index.html), [Vimeo — gapless audio](https://medium.com/vimeo-engineering-blog/a-brief-history-of-gapless-audio-and-what-you-can-do-about-it-ea9e1c343215) |

## 2. Chênh lệch: bộ sinh hiện có ↔ người thật

Bộ sinh đã đọc (mã, không phải wav):
- natvi / naten mức **thường**: `VoiceAudit_dl/he_thong_p2/v6/natural/build_natural.py` `make_one` + `vaudit/edits.py`;
- mức **kỹ / vụng**: thẻ `meta.thu_thuat` của natvi / naten;
- `experts/P4/mo_phong_tay.py` `ghep` / `xoa` / `*_khop`: dùng cho `p4_dd_tepdai_*`, `p4_cao_*` qua `n1116/cao_da_dang/sinh_dd.py`;
- `experts/P4/sinh_hoc_bien.py`, mức csm.

| khía cạnh | bộ sinh hiện có | người thật (§1) | hệ quả có thể |
|---|---|---|---|
| **Mốc cắt** | thường: **điểm giữa khe giữa hai từ theo ASR wav2vec2** (`gap_before` = (end k−1 + start k)/2), kể cả khi khe = 0 trong lời liền; mo_phong_tay: biên VAD 30 ms; kỹ: «cắt ở khoảng lặng dài + điểm qua 0» | nhìn dạng sóng: chỗ năng lượng thấp nhất gần ranh giới (H2), sai số tay ~5–15 ms; chỉ một phần người bấm Z (H3); app video bám lưới khung 25/30 fps (33–40 ms) (H9, H10); dân chuyên cắt trên phụ âm tắc (H11) | mối người thật nằm ở vị trí khác với «khe ASR». Lưới khung có thể cắt lẹm vào từ |
| **Làm mượt** | thường: crossfade **chồng lấn cosin nâng** 0 / 5 / 20 ms (mỗi mức 1/3); kỹ: 20–50 ms; vụng: không; mo_phong_tay: fade-out + fade-in **10–50 ms** (rộng hơn đa số người sửa) | mặc định Audacity: **không fade** (H1); nếu làm mượt: Fade Out / In tuyến tính riêng từng mép, 5–30 ms (H5); DAW: crossfade công suất không đổi ~10 ms (H6–H8); Premiere: Constant Power 1–2 khung khi bật (H9) | bộ học thiếu mối **nối thẳng cắt đúng chỗ lặng** (khó nhất vì không có bước nhảy) và mối **lõm biên độ** kiểu Fade Out/In ngắn |
| **Âm lượng đoạn dán** | thường: `seg *= rms(ref) / rms(seg)`, **khớp RMS cục bộ chính xác** với đoạn bị thay (luôn luôn); vụng: lệch ±3–8 dB; mo_phong_tay ±2 dB | người thường **không chỉnh** (H1); chỉnh theo tai ±vài dB; Audition / Premiere khớp loudness **cả clip / cả tệp** (H8, H9), nên mức cục bộ vẫn lệch | bộ học dạy rằng đoạn dán «luôn khớp mức». Người thật để lại lệch mức nhỏ, tự nhiên |
| **Khoảng lặng quanh chỗ xoá** | xoá từ giữa khe trước tới giữa khe sau, nên khe còn lại ≈ nửa khe trước + nửa khe sau | người hay xoá **cả khoảng lặng** (nối sát tiếng), hoặc tỉa / chèn lặng cho tới khi nghe tự nhiên (H2); dân podcast lấp khe bằng **room tone chép từ chỗ khác** (H12) | thiếu mối «sát» không còn khe và mối có khe nền lặp |
| **Đoạn dán kèm lặng** | đoạn cho cắt đúng biên từ ASR | chọn vùng tay hay lấy kèm 50–250 ms lặng / nền của bản cho | khe nền khác bản ghi ngay cạnh mối |
| **Nguồn đoạn cho** | thường: 60–70 % cùng «cluster» (`by_cluster`), RMS khớp; csm: nối hai tệp thật tại khoảng lặng | lấy từ chính tệp, hoặc từ bản thu khác của cùng người (khác micro / phòng), không khớp EQ trừ dân chuyên (H7) | — (bộ mới giữ cả hai) |
| **Xuất tệp** | thường: WAV; kỹ: AAC 64 / 128, MP3 96, chuẩn hoá (≈ 1/4 mỗi loại, CHỈ ở mức kỹ, 550 / 7 000 tệp vi) | gần như mọi người xuất lại: chuẩn hoá loudness toàn tệp rồi **MP3 / AAC (m4a) ở 44,1 / 48 kHz** (H13); điện thoại lưu m4a | mối nối của người thật đi qua codec + đổi tần số lấy mẫu; trong bộ học điều này hiếm |
| **Bù trễ codec** | `channels.codec` bù trễ bằng tương quan chéo ±150 ms | AAC có priming 1 024–2 112 mẫu (H14) | bộ mới dùng cùng `channels.codec` (kiểm ±2 mẫu trong selftest) để nhãn không lệch |
| **Độ dài sửa** | 1–12 từ (30 / 20 / 15 / 20 / 15 %) | 1 tiếng → 1 câu (`DU_LIEU.md`) | giữ phân bố tương tự |

## 3. Bộ mới `p4_dd_nguoi_{vi,en}` + cổng (ĐẶT TRƯỚC khi chạy, 17/11 19:40)

**Nguồn:**
- bản gốc `data/natural_v6/hosts{,_en}` (vi bỏ VSS, ≤ 1 800 / ngôn ngữ, dùng từ ASR có sẵn);
- clip 12–25 s cắt quanh giữa tệp thật `nguyen_ban` của `p4_dd_tepdai_vi`, `p4_dd_tepdai_en`, `p4_dd_tepdai_en_earn`.

Fold = crc32(person) % 5. Bỏ kênh tập chấm (`supplement/kenh_tap_cham_long.md`); `Guard` lockbox v2 cho từng bản ghi, kể cả nguồn đoạn cho. Mỗi nguồn sinh 1 tệp sửa, thao tác xoay vòng xoá → thay → chèn.

**Kiểu người sửa** (tỉ lệ rút, ghi `edits[0].kieu_nguoi_sua` + `tool`):

| kiểu | tỉ lệ | mốc cắt | nối | âm lượng đoạn dán |
|---|---|---|---|---|
| `audacity_cung` | 0,28 | min năng lượng 10 ms quanh khe ± tay 10 ms; Z p 0,4 | thẳng | không chỉnh |
| `audacity_fade` | 0,18 | như trên, Z p 0,3 | Fade Out / In tuyến tính 5–30 ms mỗi mép | khớp theo tai ± 3 dB |
| `daw_xfade` | 0,16 | ± tay 6 ms | crossfade công suất không đổi, 10 ms (p 0,5) hoặc 3–15 ms | Match Loudness theo cả tệp |
| `app_video` | 0,16 | bám lưới 25 / 30 fps | thẳng (0,7) / Constant Power 1–2 khung (0,3) | Auto-Match theo đoạn (0,5) / không |
| `podcast` | 0,10 | ± tay 5 ms | crossfade 3–10 ms; xoá: lấp khe 0,12–0,35 s bằng room tone chép từ đoạn 0,3 s yên nhất của tệp | Match Loudness theo cả tệp |
| `cat_ca_lang` | 0,12 | xoá: nối sát hết tiếng trước → đầu tiếng sau (bỏ cả khe); dán: lấy kèm 0–0,25 s lặng của bản cho | thẳng / Fade 5–20 ms | không chỉnh |

**Xuất cả tệp** (độc lập với kiểu):
- chuẩn hoá âm lượng p 0,4: −26 … −18 dBFS RMS, đỉnh ≤ −1 dBFS;
- định dạng: WAV 16 bit 0,45, MP3 64–192 k @ 44,1 kHz 0,20, AAC 64–160 k @ 44,1 / 48 kHz 0,25, AAC 128 k @ 48 kHz («xuất từ điện thoại») 0,10;
- codec qua `v6.phone.channels.codec` (bù trễ).

**Đoạn cho:**
- thay / chèn: 50 % từ bản ghi khác của cùng người (ưu tiên khác `recording`), 50 % từ chính tệp;
- đoạn 0,1–5 s;
- xoá 1–12 từ.

**Học:** cột xoá theo công thức FTBE (LoRA w2v-BERT `ssl_ft`, r16 tầng 13–18, 2 epoch, bs 32, lr 3e-4, `FT_SEED`). Tập học = `tam_hn` (f12 của `ssl_ft`, chỉ đọc) ∪ khối mới. Hàng khối mới:
- mốc xoá (y 1);
- mốc ghép (y 0);
- 1 điểm ngẫu nhiên trong tệp sửa, cách chỗ sửa ≥ 1 s (y 0);
- 1 hàng **đối chứng** trên tệp GỐC tại đúng chỗ cắt (`t_goc`, y 0: cùng âm, chưa sửa).

Không tăng cường thêm, không lặp hàng. Cột ghép (Zipformer TR) **không** làm ở vòng này — xem §6.

**CỔNG (đặt trước; `cong_ng.py`).** Sàng lọc NG = LoRA seed 0 × 3 seed nền, so với FTBE (cùng cấu trúc 1 seed LoRA).

(i) Thước cuối natvi / naten (`tc.py --thuoc cuoi`):
- 7a vi không giảm quá 0,005;
- 7b vi và 7b en không giảm quá 0,01;
- vu oan ghép vi ≤ +1.

(ii) Bộ thử thực tế (harness `thuc_te`, seed 0, cùng ngưỡng; so hàng FTBE của `N1116_THUC_TE.md`):
- **(ii-a) CHÍNH:** `p4_suatay_claude`, trung bình 3 loại (thay / chèn / xoá) tăng ≥ +5 điểm % ở vi HOẶC en.
- **(ii-b)** «không loại nào tụt > 2 điểm %»: với mỗi cặp (ngôn ngữ, thao tác), gộp 4 bộ sửa tay (`suatay_claude`, `suatay_mophong`, `xoakhop_mophong`, `catlang_B`), tỉ lệ bắt giảm ≤ 2 điểm %.
- **(ii-c)** vu oan tổng `p4_that_ngoai_*` không tăng. Tệp dài dev vi / en và `vangtruoc`: không ô nào tụt > 2 điểm % (trừ lệch đúng 1 tệp khi n < 50: ghi lại, không trượt). Vu oan mọi bộ không tăng > 2 điểm %.

**QUA ⇒ tự chạy xác nhận 3 seed** (LoRA seed 1 / 2), rồi CỔNG 3 = (i) cho NG3 so FTBE3. **TRƯỢT ⇒** job `9n_22` tự huỷ chuỗi seed 1 / 2.

## 4. Chuỗi job (hàng đợi `experts/P4/dem/hang/`)

| job | hàng | việc | DEP | ra |
|---|---|---|---|---|
| `9n_01_sinh_vi` / `9n_02_sinh_en` | cho (CPU) | sinh + thẻ bộ + kiem_bo --moi + lockbox | en: `9d_23` không đang chạy | `data_labels/v6/p4_dd_nguoi_*/{manifest.json, README.md, kiem_bo.txt}` |
| `9n_03_bang` | cho (CPU) | bảng hàng khối mới | 2 bộ có `rc kiem_bo=0 lockbox=0` | `cache/n1116_sua_nguoi/bang.pkl` |
| `9n_10_cache` | cho1 (GPU 2 000) | hs[12] khối mới | 9n_03 | `f12_ng.npy` |
| `9n_11..15_hoc_f0..4` | cho1 (GPU 2 400), xích | LoRA seed 0 | job trước | `m_ng_f*.pt`, `oof_ng_f*.npz` |
| `9n_20_tc` | cho (CPU) | `bao` → `oof_ft_ng.npy`, `h6ng.py` → `ghep_thu` 3 nền → `tc.py` | 9n_15 | `dem/N1116_NG_AUC.md`, `dem/N1116_NG_TC.md` |
| `9n_21_day` | cho1 (GPU 2 300) | `thuc_te/ft.py hs` + `day` 18 bộ (FT_CD / FT_TAG=_ng) | 9n_15 + `oof_ft_ng.npy` | `cache/n1116_thuc_te/ft/day_ft_ng_*.pkl` |
| `9n_22_cong1` | cho (CPU) | `thuc_te/bao.py --ban NG` + `cong_ng.py`; TRƯỢT → huỷ 9n_3* / 9n_4* / 9n_50 | 9n_20 + 9n_21 | `dem/N1116_NG_THUC_TE.md`, **`dem/N1116_NG_CONG1.txt`** |
| `9n_31..35`, `9n_41..45` | cho1 (GPU 2 400), xích | LoRA seed 1, 2 | cổng 1 QUA | `m_ng_s{1,2}_f*.pt` |
| `9n_50_tc3` | cho (CPU) | bao s1 / s2, h6ng3, ghep_thu, tc, cổng 3 | 9n_45 | `dem/N1116_NG3_TC.md`, **`dem/N1116_NG_CONG3.txt`** |

Lệnh tay tương đương (từ KHO, env như job): `python experts/P4/n1116/sua_nguoi/sinh_nguoi.py --lang vi|en`; `bash experts/P4/n1116/sua_nguoi/kiem.sh p4_dd_nguoi_vi`; `python experts/P4/n1116/sua_nguoi/hoc_nguoi.py bang|cache|hoc --fold f|bao` (FT_SEED=s); `FT_TAG=[_s1] python experts/P4/n1116/sua_nguoi/h6ng.py --vi a2z,x1x,x1g,ft --en --enm ft --ra h6ng [--seeds vft4vs1]`; thực tế: `FT_CD=$PWD/experts/P4/cache/n1116_sua_nguoi FT_TAG=_ng [FT_NAT=h6ng_vft4v] python experts/P4/n1116/thuc_te/{ft.py hs|ft.py day --bo …|bao.py --ban NG …}`.

Kiểm đã chạy: `sinh_nguoi.py selftest` (bien rơi vào khe lặng; độ dài + mốc của nối thẳng / dip / crossfade; mọi kiểu × thao tác; AAC 48 k lệch ≤ 2 mẫu) ĐẠT; `hoc_nguoi.py selftest` ĐẠT; bộ thử 24 tệp `p4_dd_nguoi_smoke` (vi) kiem_bo --moi ĐẠT, lockbox ok (bộ smoke không dùng để học); `cong_ng.py` chạy thử trên bảng có sẵn (FTBE3 vs FTBE) đọc đúng.

## 5. Kết quả

(chưa có — điền khi `N1116_NG_CONG1.txt` có)

## 6. Chỗ yếu / chưa đo

- **Đã đọc mã tạo bộ chấm** (`claude_sua_tay.py`, `mo_phong_tay.py`) và README của chúng, theo giao việc. Không mở wav. Một lựa chọn của bộ mới **trùng ý** với `claude_sua_tay.bien()`: mốc = min năng lượng 10 ms gần ranh giới từ. Tôi đặt nó từ H2 (LibriVox: phóng to tìm ranh giới giữa hai âm), nhưng người đọc nên coi số trên `p4_suatay_claude` là **có thể lạc quan**. Các tham số khác (fade 5–30 ms, ±3 dB, tỉ lệ kiểu, xuất MP3 / AAC) lấy từ §1, không từ mã bộ chấm (mã đó dùng fade 10 ms, không chỉnh gain). Hai bộ `mophong` dùng fade 10–50 ms ±2 dB biên VAD; bộ mới không dùng biên VAD.
- Nguồn natvi hosts **trùng bản gốc** với tệp gốc của `p4_suatay_*`; an toàn OOF vì fold theo người (mô hình fold k không học người của fold k), nhưng không độc lập về nội dung.
- Mô phỏng, không phải người thật: tỉ lệ kiểu là ước đoán từ tài liệu công cụ, chưa có dữ liệu thống kê về hành vi người sửa.
- **Cột ghép không làm** (thay / chèn vi 38 %): muốn đổi cột ghép vi phải học lại Zipformer TR (`zc.py`, 3 seed × 5 fold) rồi chấm lại `tt.py` (CPU, RTF ≈ 1,5) trên các bộ thực tế. Không rẻ; để vòng sau nếu cột xoá cho thấy dữ liệu này có ích.
- Thước thực tế chỉ seed 0 (giới hạn của harness `thuc_te`).
