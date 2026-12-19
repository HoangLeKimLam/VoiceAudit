# Sổ model VoiceAudit (P4) trước khi xoá weight — 19/12/2026

Long yêu cầu 19/12: xoá toàn bộ weight của VoiceAudit (cả weight của bản commit `p4_ghep_xoa_v1` 1.2.0 + W45), ghi lại thông số để tải / dựng lại khi cần. Chỉ xét `VoiceAudit_longvnm`, `VoiceAudit_dl`, `VA_i8du`.

Danh sách đầy đủ từng tệp (đường dẫn, bytes, ngày, sha256, số tham số, vai trò, thư mục, dòng CONTEXT, liên kết): `experts/P4/dem/SO_MODEL_1912.tsv`. Các tệp trong `VA_i8du` phần lớn là symlink về `VoiceAudit_longvnm` (762 symlink), không tính dung lượng.

## 1. Tổng

| nhóm | tệp / repo | GB | cách lấy lại |
|---|---:|---:|---|
| Weight của gói (bản commit) | 19 | 2.92 | giải nén `p4_checkpoints_1212.zip` trong `xuat_p4_1212/p4_tat_ca_1212.zip` (sha256 khớp 40/40 với MANIFEST, kiểm 19/12) |
| Nguồn của gói (cùng inode / bản gốc) | 1 | 0.02 | như trên |
| Chuỗi gói: fold 0-4, seed, biến thể cùng vòng (tạo OOF của gói) | 228 | 22.13 | học lại bằng job trong `p4_ghep_xoa_v1/hoc_cuoi/` + job gốc ở `dem/hang/xong/` |
| P0 / gói gửi P0 (FT-4v, FT-k) | 59 | 0.92 | P0 giữ bản gốc; `gui_P0_1211` đã gửi P0 |
| Model ngoài tải về (TTS, ASR, diarization) | 9 | 4.89 | tải lại theo §3 |
| Cache HuggingFace | 24 | 20.82 | tải lại theo §3 (repo + revision) |
| Đã thử: hướng đã đóng / không vào gói | 263 | 12.98 | không cần; học lại từ mã + job nếu muốn tái lập (§5) |
| **Tổng** | | **64.68** | |

## 2. Weight của gói `p4_ghep_xoa_v1` 1.2.0 + W45

Sha256 từng tệp nằm trong `experts/P4/p4_ghep_xoa_v1/weights/MANIFEST.json` (giữ lại, không xoá). Bản dự phòng duy nhất trên máy chủ: `xuat_p4_1212/p4_tat_ca_1212.zip` → `p4_checkpoints_1212.zip`. **Không xoá zip này khi chưa có bản ở nơi khác.**

Khôi phục:
```bash
cd /data/work/longvnm/local/VoiceAudit_longvnm
unzip -p ../xuat_p4_1212/p4_tat_ca_1212.zip p4_checkpoints_1212.zip > /tmp/ck.zip && unzip -o /tmp/ck.zip && rm /tmp/ck.zip
HF_HOME=../VoiceAudit_dl/.cache/hf .venv/bin/python experts/P4/h6i8_v1/lay_xlsr12.py   # xlsr12/model.pt (không có trong zip)
```

| tệp | GB | số tham số | sha256 |
|---|---:|---:|---|
| `VoiceAudit_longvnm/experts/P4/cache/n1118_vong/ft8/m_g6_f5.pt` | 0.02 | 5.8 M | `7ca69dd8783982a3…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a1_m_f5.pt` | 0.17 | 45.1 M | `d0263494d63c22e4…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a1_m_s1_f5.pt` | 0.17 | 45.1 M | `806c1376e0e202d1…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a1_m_s2_f5.pt` | 0.17 | 45.1 M | `44ea1dc7a741cdf4…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a2z_m_f5.pt` | 0.24 | 64.4 M | `0540798436e3b057…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a2z_m_s1_f5.pt` | 0.24 | 64.4 M | `94d92006f0586c48…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/a2z_m_s2_f5.pt` | 0.24 | 64.4 M | `6999db18ed929a6f…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/ft_ft2_cuoi.pt` | 0.01 | 2.1 M | `03937dd88e4cd5f5…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/ft_ft4v_f5.pt` | 0.01 | 3.9 M | `28a5af1f5df38683…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/x1_m_f5.pt` | 0.24 | 64.4 M | `73803b6315d22c98…` |
| `VoiceAudit_longvnm/experts/P4/h6i8_v1/weights/xlsr12/model.pt` | 0.61 | 164.3 M | `462ad712465f287e…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_bg_f5.pt` | 0.01 | 3.1 M | `36892a132ea192ba…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_g6_f5.pt` | 0.02 | 5.8 M | `7ca69dd8783982a3…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_mepd_d24_cuoi.pt` | 0.00 | 0.3 M | `b3f3f81bcc25a394…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_tr_s0_f5.pt` | 0.24 | 64.4 M | `a2a57f6e584aa36d…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_tr_s1_f5.pt` | 0.24 | 64.4 M | `0823793964f5beb1…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/ghep_tr_s2_f5.pt` | 0.24 | 64.4 M | `96f5692b33daba18…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/xoa_w6b2_s0_f5.pt` | 0.02 | 5.8 M | `292341af543fc56d…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/xoa_w6b2_s1_f5.pt` | 0.02 | 5.8 M | `f82956f3a4cb7935…` |
| `VoiceAudit_longvnm/experts/P4/p4_ghep_xoa_v1/weights/xoa_w6b2_s2_f5.pt` | 0.02 | 5.8 M | `4850258006b49ce4…` |

Nền dựng lại (không có trong zip):
- `h6i8_v1/weights/xlsr12/model.pt`: 12 tầng đầu của `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` @ `f7050b586236dc910d1157f430def2d0647b02b4`, dựng bằng `experts/P4/h6i8_v1/lay_xlsr12.py` (script tự kiểm mã tensor).
- `cache/n1111_m01_nen_vi/a2z/pretrained.pt` (sha256 `b81cf364…`): Zipformer-vi VietASR `zzasdf/viet_iter3_pseudo_label` (Apache-2.0), chỉ cần khi học lại A2Z.

## 3. Model nền HF và model ngoài

| repo | revision | GB | dùng cho |
|---|---|---:|---|
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236` | 1.18 | GÓI: xlsr12 (FT-4v / FT-2 / verify / H6) |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | `f826b80d2822` | 0.65 | thí nghiệm / sinh dữ liệu |
| `capleaf/viXTTS` | `` | 0.00 | thí nghiệm / sinh dữ liệu |
| `diarizers-community/speaker-segmentation-fine-tuned-callhome-jpn` | `60aec22381cc` | 0.01 | thí nghiệm / sinh dữ liệu |
| `facebook/mms-tts-eng` | `c71de0fe7204` | 0.00 | thí nghiệm / sinh dữ liệu |
| `facebook/mms-tts-vie` | `b58928d03393` | 0.14 | thí nghiệm / sinh dữ liệu |
| `facebook/w2v-bert-2.0` | `da985ba0987f` | 2.16 | GÓI: LoRA xoá W6B2 × 3, LoRA ghép bg, MEPD, G6 |
| `facebook/wav2vec2-base-960h` | `22aad52d435e` | 0.35 | thí nghiệm / sinh dữ liệu |
| `facebook/wav2vec2-xls-r-1b` | `35eaea9a0ed0` | 3.60 | thí nghiệm / sinh dữ liệu |
| `hexgrad/Kokoro-82M` | `f3ff3571791e` | 0.00 | thí nghiệm / sinh dữ liệu |
| `microsoft/wavlm-base-plus` | `4c66d4806a42` | 0.35 | thí nghiệm / sinh dữ liệu |
| `microsoft/wavlm-base-plus-sv` | `feb593a6c23c` | 0.38 | thí nghiệm / sinh dữ liệu |
| `nguyenvulebinh/wav2vec2-base-vietnamese-250h` | `69e900059162` | 0.70 | thí nghiệm / sinh dữ liệu |
| `openai/whisper-large-v3-turbo` | `41f01f3fe87f` | 1.51 | thí nghiệm / sinh dữ liệu |
| `openai/whisper-small` | `973afd24965f` | 1.81 | GÓI (khi học lại A1) |
| `speechbrain/spkrec-ecapa-voxceleb` | `0f99f2d0ebe8` | 0.08 | thí nghiệm / sinh dữ liệu |
| `vinai/PhoWhisper-base` | `7ebdb9e88f5c` | 0.27 | thí nghiệm / sinh dữ liệu |
| `vinai/PhoWhisper-small` | `a86b604c346c` | 0.90 | thí nghiệm / sinh dữ liệu |
| `xlm-roberta-base` | `e73636d4f797` | 1.05 | thí nghiệm / sinh dữ liệu |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236` | 1.18 | GÓI: xlsr12 (FT-4v / FT-2 / verify / H6) (bản trùng) |
| `facebook/wav2vec2-xlsr-53-espeak-cv-ft` | `2c733782da56` | 2.35 | thí nghiệm / sinh dữ liệu |
| `openai/whisper-small` | `973afd24965f` | 0.90 | GÓI (khi học lại A1) (bản trùng) |
| `speechbrain/spkrec-ecapa-voxceleb` | `0f99f2d0ebe8` | 0.08 | thí nghiệm / sinh dữ liệu (bản trùng) |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | `f7050b586236` | 1.18 | GÓI: xlsr12 (FT-4v / FT-2 / verify / H6) (bản trùng) |
| `zzasdf/viet_iter3_pseudo_label` (ONNX, `VoiceAudit_dl/.cache/hf/zipformer-vi-2025-04-20`) | epoch-12-avg-8 | 0,24 | GÓI: nền Zipformer TR |
| Coqui `tts_models/multilingual/multi-dataset/xtts_v2` + `WavLM-Large.pt` | — | 2,93 | sinh dữ liệu TTS |
| `OpenMOSS-Team/MOSS-Transcribe-Diarize` (`models_ngoai/moss_vi`) | — | 1,69 | thử diarization |
| ModelScope `iic/speech_campplus_sv_zh_en_16k-common_advanced` v1.0.0, `iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` v2.0.4 | — | 0,03 | thử diarization |

Tải lại HF: `HF_HOME=/data/work/longvnm/local/VoiceAudit_dl/.cache/hf huggingface-cli download <repo> --revision <revision>` (job chạy `HF_HUB_OFFLINE=1`, nên phải tải trước khi chạy lại).

## 4. P0 / gói gửi P0

59 tệp, 0.92 GB: `.tmp_v6/cache/ft_*.pt` (FT-4v / FT-4vs1 / FT-4vs2, FT-k của P0, pipeline v6 nạp theo tên) và `gui_P0_1211/ft4v/*.pt` (đã gửi P0 11/12). Lấy lại từ P0 hoặc học lại bằng mã v6 của P0.

## 5. Chuỗi gói và các hướng đã thử

| thư mục | vai trò | tệp | GB | số tham số / tệp (TB) | CONTEXT |
|---|---|---:|---:|---:|---|
| `n1111_m01_nen_vi` | chuỗi gói | 72 | 14.22 | 53.0 M | 608 |
| `n1115_tr_zip` | chuỗi gói | 15 | 3.60 | 64.4 M | 296,439 |
| `n1118_vong` | chuỗi gói | 98 | 3.47 | 9.5 M | 338,367,438,522 |
| `n1111_q10_m2` | đã thử | 16 | 3.19 | 53.5 M | — |
| `n1111_q07_dieukien` | đã thử | 12 | 2.45 | 54.8 M | 608 |
| `n1111_q03_xoa_tvien` | đã thử | 7 | 1.68 | 64.4 M | 268,608 |
| `n1118_nen_cuc_bo` | đã thử | 5 | 1.20 | 64.4 M | 327 |
| `n1113_x1_cao` | đã thử | 5 | 1.20 | 64.4 M | — |
| `n1111_q01_7a_vi` | đã thử | 4 | 0.82 | 54.8 M | — |
| `n1116_ssl_ft` | chuỗi gói | 31 | 0.70 | 6.0 M | 332,343 |
| `n1112_r1_ghep_vi` | đã thử | 2 | 0.39 | 52.4 M | 608 |
| `n1211_y` | đã thử | 15 | 0.33 | 5.8 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/lora` | đã thử | 60 | 0.32 | 2.1 M | — |
| `n1111_q11_distill` | đã thử | 1 | 0.24 | 64.4 M | — |
| `n1118_h1` | đã thử | 11 | 0.24 | 5.8 M | — |
| `n1116_sua_nguoi` | đã thử | 10 | 0.23 | 6.1 M | 332 |
| `n1211_x` | đã thử | 4 | 0.17 | 11.6 M | — |
| `n1212_gem2_c` | đã thử | 15 | 0.17 | 3.1 M | 607,608 |
| `n1116_ft_ben` | chuỗi gói | 12 | 0.14 | 3.1 M | 326,332,439,608 |
| `n1117_ket_hop` | đã thử | 10 | 0.11 | 3.1 M | 326,407 |
| `n1116_dd_hoc` | đã thử | 5 | 0.06 | 3.1 M | 332 |
| `n1118_h2` | đã thử | 2 | 0.03 | 3.7 M | — |
| `n1205_dau_nho` | đã thử | 2 | 0.02 | 3.0 M | — |
| `n1116_ssl_lon` | đã thử | 15 | 0.02 | 0.3 M | 332 |
| `n1111_m03_xoa_tinhieu` | đã thử | 1 | 0.01 | 2.8 M | — |
| `n1206_c1w` | đã thử | 1 | 0.00 | 1.2 M | 496 |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s1_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s1_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s2_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s1_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s2_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s2_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s1_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s1_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s1_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s2_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s1_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s1_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s1_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s2_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s2_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s2_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s2_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s2_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_s1_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_s2_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2g_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2k_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2k_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2g_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2a_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2g_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2a_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2k_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_f4.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2a_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2c_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2a_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2g_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_f2.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2g_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2t_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2k_f3.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2k_f0.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cache/bien_v2a_f1.pt` | đã thử | 1 | 0.00 | 0.6 M | — |
| `VoiceAudit_longvnm/experts/P4/cao_1113/cao_vi_hoithoai` | đã thử | 9 | 0.00 | 0.0 M | — |
| `VoiceAudit_longvnm/experts/P4/cao_1113/cao_vi_dai` | đã thử | 4 | 0.00 | — | — |
| `n1205_h1` | đã thử | 1 | 0.00 | 0.0 M | — |
| `VoiceAudit_longvnm/.hf_cache/hub/models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/.no_exist` | đã thử | 1 | 0.00 | — | — |

Kết luận của từng hướng (qua / trượt / đóng) xem các dòng CONTEXT tương ứng và `lanes/P4/BAO_CAO_1212.md` §6. Mã, job, log, báo cáo `.md`, OOF `.pkl` của mọi hướng đều GIỮ.

