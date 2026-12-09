# HANDOFF — Lane P3 (Nhãn 02: khử ồn chuyên nghiệp / mạnh · đổi giọng) — cập nhật 09/12/2026 (gói nộp mới nhất: `experts/P3/p3_v5/`, xem §4e)

> Bản trước của tệp này mô tả sai cơ chế chấm (xem «Đính chính» trong `lanes/P3/BAO_CAO_0611.md`, Đợt 2 §0). Bản này thay thế toàn bộ.
> Luật: `lanes/CHUNG.md` §2 (không sửa `v6/`, OOF 5 fold theo người nói, không chọn trên tập chấm, không sửa tệp lane khác, không `git push` khi chưa được yêu cầu).

## 1. Cơ chế chấm THẬT (đã đọc mã)
- `python -m v6.product.ghep_thu ...` → `v6/boundary/fuse9.py` `Ctx9.records`:
  - Ngưỡng kênh khung (den, voi) = phân vị `1 − freg` của **điểm MAX mỗi tệp thật** (`items[i]["real"]` = không có `level2`; gồm WebRTC NS ≤ 2 nay là 01), cùng ngôn ngữ, **fold khác** fold đang chấm.
  - Dòng 02 cục bộ = đoạn **liền** điểm ≥ ngưỡng, dài **0,4–8 s** (`fusion.decode_regions`). Đoạn > 8 s bị bỏ.
  - Đầu cả tệp (nen, giong): dòng toàn cục nếu điểm ≥ phân vị `1 − fh` trên tệp thật cùng ngôn ngữ fold khác.
  - Nhãn tệp: 04 (K1) > 03 > 02 > 01; «đúng» = nhãn cuối trùng nhãn kỳ vọng (dòng 02 loại nào cũng đúng cho tệp 02; dòng 03 của P4 làm tệp 02 thành sai).
  - Req 5 (`v6/natural/req_check.py contrib`): trong tệp **chỉ khử ồn cả tệp** (02 và WebRTC ≤ 2 cả tệp), tỉ lệ không bị 03 và không có dòng đổi giọng.
- Hệ quả thiết kế: biến điểm khung bằng phép «mở» 21 khung → max điểm = mức có đoạn ≥ 0,4 s → ngưỡng tệp thật không bị gai ngắn đẩy lên (`experts/P3/p3_v2/post.py`). Ở ngân sách 0,5 % / 0,25 %, ngưỡng vi do **2–4 tệp** quyết định → số rất nhạy, luôn báo KTC và theo fold.

## 2. Dữ liệu trên máy này
- Tập chấm `Ctx9.ids` = 9.010 tệp natvi / naten `goc`; 1.618 tệp thật (vi 939, en 679).
- `.wav`: 13.493 tệp — đủ cho mọi kiểu của P3 + mọi tệp thật + benign (540) + biến thể `app_*`; **không có** `.wav` cho kiểu của P4 / P5 (ghép, xoá, giọng máy).
- `data_labels/realistic_v4/xlsr_frames/<id>.npy` = (T, **64**) PCA-64; `xlsr_pooled/<id>.npy` = 6144.
- Cache P3 v2 (tạo lại được): `.tmp_v6/cache/p3v2_ff/` (đặc trưng khung, `feats.py run`, ~80 s), `p3v2_pause.pkl` (`feats_pause.py`), `p3v2_raw_*.pkl`, `p3v2_seq_s1.pkl`, `p3v2_heads_raw.pkl`.
- Cache p3_v1 (`p3_wav_feats.pkl`, `p3_X_bwav.npy`, `p3_X_loc_*.npy`) **không có mã tạo** → p3_v1 không tái tạo được; `signs.py` / `score.py` của p3_v1 là giả lập.

## 3. Hiện trạng: gói `experts/P3/p3_v2/` (nộp được, tự chứa)
Số OOF ở ngân sách (`.tmp_v6/results/ghep_thu_p3_v2.md`; chi tiết + KTC: `lanes/P3/BAO_CAO_0611.md` Đợt 2):

| | en | vi | đích |
|---|---|---|---|
| Req 1 / 4 / 5 | 0,704 / 0,038 / 0,955 | 0,543 / 0,061 / 0,922 | — / ≤ nền / ≥ 0,92 |
| khử ồn đoạn TPR | 0,56 | 0,25 | ≥ 0,85 |
| đổi giọng đoạn TPR | 0,91 | 0,56 | ≥ 0,80 |
| khử ồn cả tệp TPR (F1 chưa tính riêng) | 0,32 | 0,27 | F1 ≥ 0,90 |
| đổi giọng cả tệp AUC | 0,996 | 0,947 | ≥ 0,95 |
| Req 10 / 11 | 0,527 / 0,721 | 0,313 / 0,641 | ≥ 0,78 / ≥ 0,80 |

Tái tạo từ đầu (tuần tự; tổng ~2 giờ CPU):
```
python experts/P3/p3_v2/feats.py run --jobs 20                 # dac trung khung tu .wav
python experts/P3/p3_v2/feats_pause.py --jobs 8                # pho khoang lang / khung noi
python experts/P3/p3_v2/train_frames.py --tag st2 --stack --drop-file-ctx --rel-only --jobs 8
python experts/P3/p3_v2/train_seq.py --tag s1 --epochs 10      # TCN, ~60-80 phut
python experts/P3/p3_v2/train_heads.py ; python experts/P3/p3_v2/train_heads2.py ; python experts/P3/p3_v2/train_heads_b2.py
python experts/P3/p3_v2/make_mix.py                            # ens55 / ens73 (gop logit st2 & seq) + heads_vi_mix.pkl
python experts/P3/p3_v2/compose.py --den "rawp:ens55:9,9,21" --voi "vi=rawmx:ens55:9,9,1;en=rawp:ens73:9,9,21" \
   --nen "vi=file:experts/P3/p3_v2/heads_vi_mix.pkl;en=file:experts/P3/p3_v2/heads_b2.pkl" \
   --giong "vi=file:experts/P3/p3_v2/heads_vi_mix.pkl;en=file:experts/P3/p3_v2/heads_b2.pkl" --name p3v2 --out experts/P3/p3_v2 --eval
python -m v6.product.ghep_thu --name p3_v2 --col den=experts/P3/p3_v2/oof_p3v2.pkl:0 --col voi=experts/P3/p3_v2/oof_p3v2.pkl:1 \
   --head nen=experts/P3/p3_v2/heads_p3v2.pkl:0 --head giong=experts/P3/p3_v2/heads_p3v2.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
python experts/P3/p3_v2/fit_final.py ; python experts/P3/p3_v2/train_seq.py --final --epochs 10   # trong so san pham -> weights/
python experts/P3/p3_v2/tests/test_p3v2.py
```
Đo nhanh mọi biến thể trong bộ nhớ (cùng thước `ghep_thu`, thêm Req 5/10/11, TPR đúng loại, AUC, KTC): `experts/P3/p3_v2/evalp3.py` (`P3Eval().run(den=..., voi=..., nen=..., giong=...)`).

## 4. Nút thắt đã định lượng (đừng thử lại hướng cũ mà không có ý mới)
1. **Khử ồn đoạn ↔ WebRTC NS ≤ 2 (01)**: AUC 0,67 vi / 0,71 en với đặc trưng tương phản trong–ngoài đoạn; RNNoise trộn (N4) không tách được. Cần dấu vết đặc thù công cụ hoặc cặp đối chứng cùng bản ghi.
2. **WebRTC NS3 (02) ↔ NS2 (01) cả tệp**: gần như không tách (TPR ~0–6 %).
3. **Fold 0 vi = `vss:nguyenkhangofficial`** (38 % tệp thật vi, phỏng vấn nhiều người) → vu oan `voi` vi do đổi lượt người nói; âm tổng hợp A–B–A không giúp.
4. **Tệp trùng byte** `v6nat_nguyen_ban_0318` = `_0393` đặt ngưỡng `nen` vi → `lanes/DE_XUAT/0611_P3_tep-trung-nguong-vi.md` (chờ P0).

## 4b. Cập nhật 22/11
- P0 gửi `lanes/PHU_DU_LIEU_5_LANE.md` (quy định phủ dữ liệu cho 5 lane, mục 6 là P3). Rà phủ: `python experts/P3/p3_v2/phu_du_lieu.py` → `experts/P3/p3_v2/phu_du_lieu_p3.md`; báo theo cách chia bắt buộc: `evalp3.breakdown` → `experts/P3/p3_v2/chia_p3v2.md`. Tóm tắt + kế hoạch dữ liệu: `lanes/P3/BAO_CAO_2211.md`.
- 60 tệp `benign/ns3` còn nhãn 01 cũ → đã bỏ khỏi tập học (`train_frames.nhan_cu_mau_thuan`); đề xuất `lanes/DE_XUAT/2211_P3_benign-ns3-va-manifest.md`.
- Bước 1 kế hoạch dữ liệu ĐÃ LÀM (người dùng duyệt 22/11): bộ `data_labels/v6/p3nen` (4.113 bản ghi, cặp WebRTC 0–3 / công cụ chuyên nghiệp / khử vang trên cùng bản ghi; giữ kín `anlmdn`, `afwtdn`), sinh bằng `experts/P3/sinh/sinh_doi_chung_nen.py` (WebRTC qua `.venv` Python 3.13: `experts/P3/sinh/webrtc_ns_batch.py`). Thẻ bộ `experts/P3/sinh/THE_BO_p3nen.md`; đo `experts/P3/p3_v3/do_p3nen.py` → `p3nen_do.md`; kết quả BAO_CAO_2211 mục 6. Chưa nghe tay; tệp mới chưa có khung XLS-R / `fuse1` (cần mã trích của P0).

## 4c. Gói mới nhất `experts/P3/p3_v3/` (22/11, tối) — thay p3_v2 khi nộp
- Bộ dữ liệu mới (đều `kiem_bo --moi` ĐẠT, `lockbox` ok, chưa nghe tay): `p3nen` 4.113, `p3giong` 2.000, `p3vc` 584 (chuyển giọng AI FreeVC24 / OpenVoice v2, giữ kín OpenVoice v1; người đích vi = VIVOS ở `.tmp_v6/nguon/vivos`), `p3haikenh` 300. Mã sinh: `experts/P3/sinh/`; thẻ: `THE_BO_*.md`. Cách ly: `data_labels/v6/_quarantine/NHAT_KY.txt`. Thư viện cần Python 3.13 (WebRTC APM, pyworld) ở `.venv`.
- Đặc trưng XLS-R cho tệp mới dựng lại: `python experts/P3/p3_v3/xlsr_tai_tao.py hieu-chinh` → `hieu-chinh-gop` → `trich --sets ...` (GPU) → `.tmp_v6/cache/p3v3_xlsr/`. `train_frames.zpath` / `train_heads_v3.pooled_path` tự lấy bản P0 nếu có, không thì bản dựng lại.
- Công thức (`compose_v3.py`): `den` = post2(TB-logit(LightGBM st2, TCN s4tb)); `voi` vi = post_raw_mx(cùng TB-logit), en = p3_v2; `nen` = LR h1 (học thêm 3 bộ); `giong` = TB-logit(p3_v2, LR h1). Số: en Req 1 0,715 · Req 5 0,957; vi Req 1 0,554 · Req 5 0,932; vu oan trong ngân sách; không ô nào tụt > 5 điểm (`p3_v3/ghep_thu_p3_v3.md`, `evalp3_p3v3.md`, `card.json`). Bộ ngoài / công cụ giữ kín: `p3_v3/ngoai_p3v3.md`. Chi tiết + các thử bị loại: `lanes/P3/BAO_CAO_2211.md` mục 7.
- Tái tạo (sau các bước p3_v2 §3):
```
python experts/P3/p3_v2/train_seq.py --tag s4 --seed 0 --epochs 10 --device cuda --extra-sets p3nen p3giong --train-extra    # va --tag s4b --seed 1
python experts/P3/p3_v3/tb_seq.py .tmp_v6/cache/p3v2_seq_s4tb.pkl .tmp_v6/cache/p3v2_seq_s4.pkl .tmp_v6/cache/p3v2_seq_s4b.pkl
python experts/P3/p3_v3/train_heads_v3.py --tag h1 --extra ; python experts/P3/p3_v3/compose_v3.py
python -m v6.product.ghep_thu --name p3_v3 --col den=experts/P3/p3_v3/oof_p3v3.pkl:0 --col voi=experts/P3/p3_v3/oof_p3v3.pkl:1    --head nen=experts/P3/p3_v3/heads_p3v3.pkl:0 --head giong=experts/P3/p3_v3/heads_p3v3.pkl:1 --f03 0.005 --freg 0.005 --fh 0.0025
python experts/P3/p3_v3/fit_final_v3.py ; (TCN cuoi: xem card.json "weights")                      # trong so san pham -> p3_v3/weights
python experts/P3/p3_v3/tests/test_p3v3.py
```
- Đo bộ ngoài: `do_ngoai.py --seq <pkl {frames, heads}>` (ngưỡng hệ thống), `cham_tcn_cuoi.py` (chấm bộ chưa học bằng TCN cuối), `tom_tat_ngoai.py`.
- Chờ P0: `lanes/DE_XUAT/2211_P3_fuse1-cho-bo-moi.md` (điểm `fuse1` / `h2` cho bộ mới), `2211_P3_benign-ns3-va-manifest.md`, `0611_P3_tep-trung-nguong-vi.md`.

## 4d. Gói mới nhất `experts/P3/p3_v4/` (26/11/2026) — thay `p3_v3` khi nộp (giữ `p3_v3` làm bản siêu nhẹ CPU RTF `0,0056`)
- **Dọn dẹp & hạ tầng:** Lưu trữ `p3_v1` sang `experts/P3/_archive/p3_v1/`; dựng lại `.venv` Python 3.13.13 qua `uv` (`aec-audio-processing`, `pyworld`); thêm `signs.py` cho `p3_v3` & `p3_v4` và `verify.py` độc lập (K7/V5 thuần vật lý) cho `p3_v4`.
- **2 bộ dữ liệu mới (đều `kiem_bo --moi` ĐẠT, `lockbox check` `ok: true`):**
  - `data_labels/v6/p3ai_nen/` (1.400 bản ghi: `fb_dns64`, `deepfilternet3`, giữ kín `metricgan_plus`; thẻ `THE_BO_p3ai_nen.md`).
  - `data_labels/v6/p3dai/` (312 bản ghi: 120 tệp dài 1–10 phút từ `VietMed` & `AMI sdm` lọc lockbox — 60 tệp ≥ 5 phút sửa đầu/giữa/cuối `> 300 s` + 192 tệp hội thoại 2–4 người nói; thẻ `THE_BO_p3dai.md`).
- **Kiến trúc & công thức chốt (`V4 + N2 + GM2` trong `compose_v4.py` & `score.py`):** 4 họ mô hình nền (Gustking XLS-R 6-layer LoRA `lora1`, Pretrained ResNet18d 2D-STFT `s2df1`, Pretrained ResNet34d 2D-Sorted `r34`, Pretrained `microsoft/wavlm-base-plus` `wonly/wx1/tpl5`) + Clean Physics LightGBM `stk1` (12 đặc trưng `rich_physics`) + thành phần `p3_v3`.
- **Số đo OOF 5-fold chính thức (`experts/P3/p3_v4/reports/ghep_thu_p3_v4.md`, `evalp3_p3v4.md`, `card.json` — 0 ô `!`, đạt 100 % cổng an toàn):**
  - **EN (`v6naten`):** Req 1 **0,730** · Req 2 **0,704** · Req 3 **0,989** · Req 4 **0,036** (< nền 0,038!) · Req 5 **0,971** · `F1_nen` **0,647** · TPR `den 0,637 / voi 0,927 / nen 0,495 / giong 0,958` · AUC `nen 0,920 / giong 0,999` · `Req 10_02 0,731` · `Req 11_02 0,843`.
  - **VI (`v6natvi`):** Req 1 **0,576** · Req 2 **0,504** · Req 3 **0,971** · Req 4 **0,066** · Req 5 **0,934** · `F1_nen` **0,477** · TPR `den 0,432 / voi 0,615 / nen 0,313 / giong 0,829` · `doi_giong_ai` **0,84** · AUC `nen 0,923 / giong 0,996` · `Req 10_02 0,505` · `Req 11_02 0,833`.
- **5 bộ ngoài & công cụ giữ kín (`ngoai_p3v4.md`):** độ tụt `asetrate/pv` cục bộ EN giảm từ `−26 → −4,7` điểm (VI `+6,7`); `p3ai_nen` cục bộ `+2,5 / +5,0`; `p3vc` cục bộ EN `0,941 → 0,906` (`−3,4`), `p3vc` toàn cục VI `0,992 / 0,857` (`AUC 0,9976–0,9996`), EN `AUC 0,9909–1,0000`; đối chứng 01 hội thoại 2–4 người FA chỉ **`0,02`**, WebRTC ≤ 2 cả tệp `0,01–0,03`.
- **Tệp dài 1–10 phút & tốc độ CPU (`dai_p3v4.md`):** kiểm định toàn bộ 120 tệp `p3dai` (VI 0/12 FA, 10/12 `giong_cuc_bo` & `giong_toan_cuc`; EN 10/12 `giong_cuc_bo`, 11/12 `nen_cuc_bo`, 4/6 đoạn `> 300 s`); **CPU `int8`-động 300 s warm = `8,76 s` → `RTF = 0,0292 ≤ 0,06`** (CPU `fp32 = 0,0412`, GPU RTX 5070 `= 0,0099`).
- **Tái tạo & kiểm thử:** `python experts/P3/p3_v4/tests/test_p3v4.py` (báo cáo tổng hợp tại `lanes/P3/BAO_CAO_P3.md`).

## 4e. Gói nộp mới nhất `experts/P3/p3_v5/` (09/12/2026 — chuẩn luật P0 01/12)
- **Đáp ứng trọn vẹn thư P0 01/12 (`gui_P3_0112/P3_thu_0112.md`):**
  1. Cập nhật đủ 424 nhãn (`natvi`: 304, `naten`: 120) về `02_nen_cuc_bo` theo `doi_lai_02_khu_on_mot_doan_0112.tsv`; mốc nền mới `ngansach3_moi` khớp 100 % số P0.
  2. Sinh bộ âm cứng tiếng nền tự thay đổi **`data_labels/v6/p3nen_tn/`** (1.400 tệp, `kiem_bo --moi` ĐẠT, `lockbox` `ok: true`, thẻ `THE_BO_p3nen_tn.md`) + xây 10 đặc trưng vật lý 2 mép vs 1 mép (`experts/P3/p3_v5/src/edge_guard.py`).
  3. Huấn luyện lại toàn bộ 5 nhánh khung theo luật 01/12 (`st2_v5`, `s4_v5` TCN, `s2df_v5` ResNet18d 2D-STFT, `lora_v5` XLS-R 6-layer LoRA, `stk_v5` 65 đặc trưng có `edge_guard`), giữ nguyên đầu toàn cục `GM2` của `p3_v4`.
- **Kết quả chính thức (`experts/P3/p3_v5/reports/{ghep_thu_p3_v5,evalp3_p3v5,nen_tu_nhien_p3v5,ngoai_p3v5}.md`, `card.json` — **0 ô `!`**):**
  - **EN (`v6naten`):** Req 1 **0,732** (nền 0,651) · Req 2 **0,715** · Req 3 **0,991** · **Req 4 = `0,030` (< nền `0,032`!)** · Req 5 **0,981** · `nen_cuc_bo = 0,79 / ky = 0,89` · `giong_cuc_bo = 0,93` · `Req 10_02 = 0,817 ✔` · `Req 11_02 = 0,883 ✔` · FA `0,32 / 0,16 / 0,32 / 0,32 %`.
  - **VI (`v6natvi`):** Req 1 **0,581** (nền 0,525) · Req 2 **0,529** · Req 3 **0,979** · Req 4 `0,058` (mọi kênh đều trong ngân sách + 2σ: `0,36 / 0,61 / 0,36 / 0,61 %`) · Req 5 **0,955** · `nen_cuc_bo = 0,74 / ky = 0,88` · `doi_giong_ai = 0,84` · `Req 10_02 = 0,630` · `Req 11_02 = 0,850 ✔`.
  - **Chống báo nhầm tiếng nền tự thay đổi (`nen_tu_nhien_p3v5.md`):** **`doi_thiet_bi` 1 mép = `0,0 %` (`B`) / `2–3 %` (`C`)** (so với nền VI 25 % / 48 %!), `dong_cua` `0 %`, quạt bật/tắt/tắt dần & WebRTC bắt nhịp `0–2 %` (`B`), đối chứng 2 mép & WebRTC NS 1–2 đoạn đạt **`91–99 %` (`B`) / `98–100 %` (`C`)**!
  - **Tốc độ CPU 300 s warm (P3-only):** **CPU `int8` = `9,27 s` → `RTF = 0,0309 ≤ 0,06`** (`CPU fp32 = 0,0422`, `GPU RTX 5070 = 0,0101`).
- **Kiểm thử trọn gói:** `python experts/P3/p3_v5/tests/test_p3v5.py` (chi tiết tại `lanes/P3/BAO_CAO_P3.md`).

## 5. Việc tiếp theo (bàn giao & chờ P0)
1. **Nộp gói `experts/P3/p3_v5/` cho P0** (kèm trọng số `p3_v5/weights/` + trọng số dùng chung `p3_v4/weights/`, `p3_v3/weights/`, `p3_v2/weights/` và `oof_p3v5.pkl`, `heads_p3v5.pkl`, `thr_p3v5.json`, `card.json`, `reports/`).
2. **Chờ P0:** đẩy commit 01/12 lên `main` (để đồng bộ `v6/data/kiem_bo.py` và đổi nhãn đĩa cho 400 đoạn WebRTC 1–2 của `p3nen`), chấm `fuse1`/`h2` cho các bộ P3 mới (`2211_P3_fuse1-cho-bo-moi.md`), xử lý 2 đề xuất tồn (`0611_P3_tep-trung-nguong-vi.md`, `2211_P3_benign-ns3-va-manifest.md`), và chạy `e2e_test` trên dev ghi âm thật.
