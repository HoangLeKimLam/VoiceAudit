# Trục 5 — Dữ liệu, công cụ mở, tài nguyên tiếng Việt, đặc trưng SSL cho phát hiện biên (agent tra cứu 25/10/2026; P4 tổng hợp ở `../NGHIEN_CUU_2510.md`)

Chỉ ghi thứ tìm được và kiểm chứng qua trang gốc (Zenodo/HF/arXiv). Ký hiệu P4: **H** = dùng để học, **C** = chỉ chấm/kiểm chứng, **S** = nguyên liệu sinh dữ liệu.

## (a) Bộ dữ liệu

### Mối nối có nhãn thời gian (phần lớn là TTS/edit-model, KHÔNG phải lời người thật)

| Bộ | Năm | Nguồn | Giấy phép | Kích cỡ | Mốc biên | P4 |
|---|---|---|---|---|---|---|
| **PartialSpoof v1.2** | 2021–22 | [Zenodo 5766198](https://zenodo.org/records/5766198), code [nii-yamagishilab/PartialSpoof](https://github.com/nii-yamagishilab/PartialSpoof) | CC BY 4.0 | 10 GB, en (nền ASVspoof2019 LA) | nhãn đoạn đa độ phân giải (v1.1: 0,16 s); v1.3 timestamps chi tiết (bonafide/spoof/nonspeech/**concatenated parts**) trên Google Drive | **C** (sanity cross-domain). Lưu ý [Negroni 2024](https://arxiv.org/abs/2408.13784): chỉ phân tích dynamic range đã cho EER 6,16 % PartialSpoof / 7,36 % HAD **không cần huấn luyện** → bộ này mang artefact mối nối thiên lệch, model học trên nó overfit artefact. |
| **HAD (Half-truth)** | 2021 | [Zenodo 10377492](https://zenodo.org/records/10377492) | CC BY 4.0 | 8,1 GB, zh (AISHELL-3), đổi vài từ bằng TTS | nhãn frame + utterance | **C** |
| **LlamaPartialSpoof v1.0.b** | 2024 | [Zenodo 14214149](https://zenodo.org/records/14214149) | CC BY 4.0 | ~130 h, en (LibriTTS dev-clean), 6 TTS | nhãn `start-end-label`; **hai phần tách theo kiểu nối: crossfade vs cut/paste–overlap/add** | **C** — bộ duy nhất gắn nhãn *phương pháp nối*, dùng để đo độ nhạy của P4 với crossfade 0/5/20 ms. |
| **PartialEdit** | Interspeech 2025 | [Zenodo 15519188](https://zenodo.org/records/15519188), [trang](https://yzyouzhang.com/PartialEdit/) | CC BY 4.0 | 21,1 GB, en (VCTK), E1 VoiceCraft, E2 SSR-Speech (+bản codec); E3/E4 Audiobox không phát hành | CSV start/end giây cho 1–2 vùng sửa | **C** — bài gốc: model học PartialSpoof **thất bại** trên neural editing. |
| **AiEdit** | 2026 | [HF JunXueTech/AiEdit](https://huggingface.co/datasets/JunXueTech/AiEdit), [arXiv 2601.21463](https://arxiv.org/abs/2601.21463) | metadata Apache-2.0 **nhưng** card ghi non-commercial (xung đột) | 59.554 mẫu, 138,17 h, **zh + en**; A3T, FluentSpeech, Ming-UniAudio, PlayDiffusion, SSR-Speech, VoiceCraft; ops ADD/DELETE/MODIFY | card chỉ có `edited_words` + transcript, **không timestamp** (phải forced-align) | **C** (bộ duy nhất có op DELETE quy mô lớn) |
| **SPADE** | 2026 | [HF rogertseng/spade](https://huggingface.co/datasets/rogertseng/spade), [arXiv 2609.25197](https://arxiv.org/abs/2609.25197) | không ghi; gated | 211 GB, **12 ngôn ngữ, không có tiếng Việt**; F5-TTS, VoiceCraft(-X), SSR-Speech, XTTS v2 (ghép + crossfade); ≤10k utt/ngôn ngữ/split | nhãn nhị phân 0,16 s + `original_labels` độ phân giải gốc | **C** đa ngữ |
| **HQ-MPSD** | 2025 | [Zenodo 17929533](https://zenodo.org/records/17929533) | CC BY 4.0 | 41,9 GB, 350,8 h, 8 ngôn ngữ Âu (không Việt), audiobook, 1 TTS | **nhãn mỗi 30 ms {0 thật, 1 giả, 2 = chuyển tiếp}**; điểm cắt bằng forced alignment | **C** — nhãn lớp "transition" hợp với định nghĩa mốc mối nối của P4 nhất. |
| **LAV-DF** | 2022 | [HF ControlNet/LAV-DF](https://huggingface.co/datasets/ControlNet/LAV-DF), [arXiv 2204.06228](https://arxiv.org/abs/2204.06228) | **CC BY-NC 4.0**, gated | 25,6 GB; 136.304 video (36.431 thật), VoxCeleb2 en; thay từ bằng SV2TTS + Wav2Lip; đoạn giả 0–1,6 s (TB 0,65 s) | nhãn frame theo modality | **C** (NC) |
| **AV-Deepfake1M(++)** | 2023–25 | [HF ControlNet/AV-Deepfake1M](https://huggingface.co/datasets/ControlNet/AV-Deepfake1M) | EULA + CC BY-NC 4.0 | 1,15 M video (++: 2 M); word replace/**delete**/insert (TTS) | word-level | **C** (NC, quá lớn) |
| **ADD 2023 Track 2** | 2023 | [addchallenge.cn/downloadADD2023](http://addchallenge.cn/downloadADD2023), [arXiv 2408.04967](https://arxiv.org/html/2408.04967v2) | theo thoả thuận BTC | zh; train 26.554 real/26.554 fake (HAD), test 20k real/30k fake = Once/Twice/Speech-edit 10k mỗi loại | khoảng thao túng (F1 đoạn) | **C quan trọng**: test ghép **lời thật cùng người nói** (AISHELL-1) hoặc Tacotron2-LPCNet, CampNet — bộ công khai duy nhất có mối nối lời thật thực sự, nhưng cùng người và tiếng Trung. |

### Pháp y splicing (lời thật, cũ, nhỏ)
- **Moussa/Hirsch/Riess 2022** [arXiv 2207.14682](https://arxiv.org/abs/2207.14682): ghép tự tạo từ **ACE corpus + Hi-Fi TTS**, Transformer seq2seq, chống MP3/AMR/nhiễu; code trên server FAU (csl.tf.fau.de), không GitHub. **S**: quy trình sinh có thể sao chép.
- **Cuccovillo/Leonzio TIFS 2023** (device traces, [PoliMi](https://re.public.polimi.it/bitstream/11311/1246218/1/TIFS_Audio_Device_Splicing-11.pdf)): bộ tự dựng, **không thấy phát hành công khai**. Capoferri (reverberation), Zhao 2014 (60 bản ghi), MOBIPHONE (4.800 utt, 21 điện thoại) — quá nhỏ.

### Edit thật ngoài tự nhiên (raw vs edited)
- **Không tìm thấy** bộ nào có bản thô + bản đã biên tập với EDL. [Spotify Podcast Dataset](https://arxiv.org/abs/2004.04270) đã **ngừng cấp quyền từ 12/2023**. RealEdit (VoiceCraft) 310 utt, edit do model. DAPS là ghi âm lại + xử lý, không phải cùng take.
- **PodcastFillers** (Adobe/Rochester, Interspeech 2022) [Zenodo 7121457](https://zenodo.org/records/7121457), [trang](https://podcastfillers.github.io/): 199 tập podcast en, 145 h, >350 người nói, **~35k "uh/um" + ~50k sự kiện non-filler (thở, cười, nhạc, lặp từ) có mốc thời gian tay** (85.803 sự kiện). Audio CC (SoundCloud), **annotation non-commercial**. → **S hạng nhất**: nhãn thật về *vị trí* ừm/à và nhịp thở trong hội thoại thật, podcast nhiều người nói cùng kênh thu.
- Thở: [Layton 2024](https://arxiv.org/abs/2404.15143) có detector CNN+BiLSTM (mel+ZCR+RMSE, hop 2,5 ms, bỏ thở <150 ms) nhưng **không phân phối audio** (chỉ link bài báo); [Breathing-Classification](https://github.com/tomaszsankowski/Breathing-Classification) ~1.000 mẫu.

### Tiếng Việt
| Bộ | Giấy phép | Kích cỡ / dạng | P4 |
|---|---|---|---|
| [VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) | CC BY-NC-SA 4.0 | 15 h đọc, câu ngắn | S (cùng người, ngắn) |
| [VietMed](https://huggingface.co/datasets/leduckhai/VietMed) | **MIT trên HF** (paper ghi CC BY 4.0) | 16 h có nhãn + 1.000 h y khoa + 1.200 h tổng quát không nhãn; radio/TV call-in, vai Doctor/Patient/Host, `rec_condition` Tel | **S tốt nhất cho ghép KHÁC người cùng kênh**: cùng chương trình, nhiều người nói, giấy phép thoáng |
| [Bud500](https://huggingface.co/datasets/linhtran92/viet_bud500) | xung đột: metadata cc-by-nc-sa-4.0 vs text Apache-2.0; gated; "research only" | ~500 h, 634k đoạn ≈2,8 s; podcast/du lịch/sách | S (đoạn quá ngắn cho tệp dài) |
| [viVoice](https://huggingface.co/datasets/capleaf/viVoice) | CC BY-NC-SA 4.0, gated (email cơ quan, 2–3 ngày) | 1.017 h, 888k đoạn ≈4 s, 186 kênh YouTube (có channel ID) | S; đoạn ngắn |
| Common Voice vi v17 | CC0 | ~5,9 h, 150 người | S (ít) |
| [FOSD](https://data.mendeley.com/datasets/k9sxg2twv4) | FPT Public License (kiểu MIT, cho thương mại) | ~30 h | S |
| VLSP 2020 ASR | theo đăng ký VLSP | 100 h (20 h đọc + 80 h tự nhiên) | S nếu có quyền |
| [VSASV](https://www.isca-archive.org/interspeech_2024/hoang24b_interspeech.html) | — | 174k spoof + 164k thật, 1.382 người; replay/VC/adversarial, **không có partial** | C phụ |
| [VietPrism](https://arxiv.org/abs/2609.30005) | **chưa ghi giấy phép/link tải** | 993 h thật (1.262 người, 8.388 video), 3,1k h spoof, 4 TTS, code-switching | theo dõi |
| "ViSpoof" | **không tồn tại** trong kết quả | | |

Tệp dài tiếng Việt: không bộ công khai nào giữ nguyên tệp dài; Bud500/viVoice công khai channel ID nên có thể tải lại tập gốc (phải tự lo bản quyền).

## (b) Công cụ sinh sửa "giống người"

- **sox `splice`** ([man](https://manpages.ubuntu.com/manpages/noble/en/man1/sox.1.html)): `splice [-h|-t|-q] {pos[,excess[,leeway]]}`; mặc định excess = leeway = **5 ms**; `-h` half-cosine (tương quan, mượt), `-t` tam giác, `-q` quarter-cosine constant-power; **tự tìm điểm nối bằng so khớp dạng sóng trong leeway** = mô phỏng "cắt tại zero-crossing" của editor. Công cụ mở gần "tay người" nhất; kết hợp `trim`, `fade`, `silence`.
- **auto-editor** ([wyattblue/auto-editor](https://github.com/wyattblue/auto-editor), **Unlicense**): `--edit audio:threshold=0.04` (hoặc dB/%), `--margin 0.2s` (trước/sau tách được) → bộ xoá khoảng lặng chuẩn podcast. **unsilence** ([MIT](https://github.com/lagmoellertim/unsilence), API `detect_silence`), **jumpcutter** (carykh, MIT), av-slice.
- **Phát hiện ừm/à để xoá**: [CrisperWhisper](https://github.com/nyrahealth/CrisperWhisper) ghi verbatim filler với timestamp (~30 ms sai số đọc / 41 ms hội thoại, tự báo); code MIT, **weights không MIT (CC BY-NC theo bên thứ ba)**; không rõ hỗ trợ tiếng Việt. Thương mại: Descript filler detection chỉ en/de/fr/pt/it, có tuỳ chọn "Avoid harsh cuts" (bỏ qua filler không cắt sạch được) và "delete and replace with gap" ([help](https://help.descript.com/hc/en-us/articles/10164806394509-Remove-filler-words)); Cleanvoice (filler, tiếng miệng, lắp, lặng dài, 20+ ngôn ngữ, mô tả bên thứ ba); Auphonic chỉ loudness/noise.
- **Thực hành editor** (diễn đàn Adobe/Audacity, Podcast Engineering School): snap zero-crossing; room tone phải bắt đầu/kết thúc ở mức lặng; kéo dài room tone bằng overlap/crossfade; plugin DeBreath crossfade **0,1–200 ms**, thở thường **giảm chứ không xoá**, chỗ xoá thở được lấp room tone. Không tìm được chuẩn "fade N ms" công bố.
- Audacity mod-script-pipe (PyAudacity) cần GUI chạy, không headless → không dùng để sinh hàng loạt.

## (c) Đặc trưng SSL cho biên

- **Tầng thấp/giữa thắng tầng cao**: [El Kheir NAACL 2025](https://arxiv.org/abs/2502.03559) (frozen w2v2/HuBERT/WavLM + learnable layer weights, 8 bộ gồm PartialSpoof/HAD/ADD23): tầng thấp phân biệt nhất; **4–6 tầng đủ cho base, 10–12 cho large**, EER gần như không giảm → cắt bớt tầng là cách hạ RTF. Code [Yaselley/SSL_Layerwise_Deepfake](https://github.com/Yaselley/SSL_Layerwise_Deepfake).
- **TRACE** ([arXiv 2604.01083](https://arxiv.org/abs/2604.01083), training-free): mối nối = đứt gãy đạo hàm bậc nhất của quỹ đạo embedding; PartialSpoof EER 8,08 %; tầng tối ưu theo supplement: **WavLM-Large 18, WavLM-Base 10, XLS-R 20, w2v2-base 9**; gợi ý fuse tầng 15–21. Đây là bài kiểm chứng rẻ nhất cho giả thuyết "lớp 12 XLS-R" hiện tại.
- Boundary-aware: [BAM](https://arxiv.org/abs/2407.21611) (code [media-sec-lab/BAM](https://github.com/media-sec-lab/BAM)): **WavLM > W2V2-XLSR** cho localization. [BISL](https://arxiv.org/abs/2609.25822): WavLM-Large weighted-sum + Conformer + giám sát biên bằng **hiệu frame kề**, PartialSpoof EER 2,52 %/F1 97,4 %, code "upon acceptance". [TDAM](https://arxiv.org/abs/2507.15101): temporal-difference attention, PartialSpoof EER 0,59 %, không cần nhãn biên, không thấy code.
- Mô hình nhỏ ([bench 2306.00452](https://arxiv.org/pdf/2306.00452)): DistilHuBERT **23,5 M** (−75 % kích cỡ, nhanh hơn 73 % so HuBERT), wav2vec2-base 95 M, WavLM Base+ 94,7 M; large ≈317 M. Không có số RTF CPU công bố cho so sánh trực tiếp.
- Pha/CQT: [Negroni](https://arxiv.org/abs/2408.13784) dynamic-range không huấn luyện EER 6–7 %; CQTMGD (modified group delay trên CQT) cho replay; Cordeiro & Pipa so STFT/mel/CQT cho splicing CNN. **Không có bài localization biên bằng pha**.

## (d) Repo
PartialSpoof (nii-yamagishilab) · BAM (media-sec-lab) · SSL_Layerwise_Deepfake · auto-editor · unsilence · CrisperWhisper · tiếng Việt: [chunkformer-ctc-large-vie](https://huggingface.co/khanhld/chunkformer-ctc-large-vie) (CC BY-NC 4.0, 110 M, 3.000 h, timestamp **đoạn**, VIVOS WER 4,18) · [PhoWhisper](https://github.com/VinAIResearch/PhoWhisper) (**Apache 2.0** → ghép whisper-timestamped/WhisperX cho mốc từ) · [wav2vec2-base-vietnamese-250h](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h) (CC BY-NC 4.0, CTC → align ký tự) · torchaudio MMS_FA (1.100+ ngôn ngữ, uroman, vocab a–z, **deprecated 2.8/xoá 2.9**, weights CC BY-NC) hoặc wrapper ctc-forced-aligner. ADD2023 (DKU, Vicomtech): chỉ bài báo, **không có code**.

## Kết luận

**(1) 5 việc dữ liệu đáng làm nhất**
1. **Dựng bộ "xoá kiểu thật" từ PodcastFillers** (en; audio CC, nhãn NC → chỉ nghiên cứu): xoá tại 35k ừm/à + thở theo mốc tay, nối bằng sox splice/room tone; ~2–3 ngày công. Đồng thời là bộ **ghép KHÁC người cùng kênh thu** (nhiều người trong một tập).
2. **Ghép khác người tiếng Việt từ VietMed** (MIT): cùng chương trình call-in, Host/Doctor/Patient, cùng điều kiện thu → donor khác người thực tế; dùng chunkformer/PhoWhisper lấy mốc từ; ~3 ngày.
3. **Kiểm chứng chéo trên ADD2023 Track 2 test "Once/Twice"** (lời thật cùng người, zh) — bộ công khai duy nhất có mối nối lời thật; cần thoả thuận BTC; ~1 ngày khi có data.
4. **Đo độ nhạy kiểu nối trên LlamaPartialSpoof** (CC BY, nhãn crossfade vs cut/paste) và **lớp "transition" của HQ-MPSD** (CC BY, 30 ms) làm thước đo mốc biên chuẩn hoá; ~1 ngày.
5. **Lọc artefact tự tạo theo Negroni**: chạy phép đo dynamic-range trên bộ tự tạo của nhóm; nếu EER không huấn luyện <10 % thì bộ sinh đang để lộ artefact → sửa nguồn/crossfade trước khi học; ~0,5 ngày.

**(2) Bộ sinh "xoá kiểu thật" đề xuất (toàn công cụ mở)**
- Đầu vào: podcast/VietMed có transcript → mốc từ (PhoWhisper + whisper-timestamped, hoặc chunkformer); filler: CrisperWhisper (en) hoặc danh sách từ "ừm/à/ờ" khớp trên transcript vi.
- Ba thao tác, tỉ lệ theo thực hành editor: **um-removal** (cắt từ filler ±margin 0–200 ms), **breath removal/reduction** (cắt hoặc hạ −12 dB, lấp room tone lấy từ chính tệp), **silence trim** (auto-editor `--margin 0.2s`, threshold 0.04 hoặc dB).
- Nối: `sox splice -h` excess/leeway 1–20 ms (so khớp dạng sóng), `-q` cho room-tone fill; lưu EDL để nhãn 20 ms.
- Đối chứng: không có bộ raw/edited tự nhiên nào — 150 ca sửa tay là thước đo duy nhất; giữ nguyên để chấm.

**(3) Tầng SSL/đặc trưng nên thử**
- Lặp phép TRACE (training-free, đạo hàm bậc nhất embedding) trên XLS-R **tầng 9–12 vs 18–20**; literature nghiêng về **tầng thấp/giữa**, và lớp 12 có thể chưa tối ưu cho biên — kiểm trên LlamaPartialSpoof/HQ-MPSD trước khi đổi.
- Thử **WavLM-Base+** (94,7 M, cùng cỡ) hoặc **DistilHuBERT** (23,5 M) thay XLS-R để hạ RTF; BAM/BISL cho thấy WavLM thắng XLSR ở localization.
- Thêm **hiệu frame kề** (BISL/TDAM) làm đặc trưng, không chỉ embedding thô; kênh phụ rẻ: dynamic-range/zero-crossing-jump (Negroni) và modified group delay — chưa có bằng chứng localization nhưng chi phí CPU gần 0.
