# D2: tiếng Việt qua điện thoại / ứng dụng / cuộc họp (08/11)

Góc: cuộc gọi băng rộng, tin nhắn thoại, họp trực tuyến, lớp học, tổng đài, micro xa. Loại 8 kHz.
Mẫu kiểm nằm ở `/tmp/claude-2422/-GuestShare-NAS-WorkingSpace-Personal-longvnm/e6911149-b4d8-4cda-93f9-1ddaac3dd852/scratchpad/dl_ngoai/d2_vi_dien_thoai_hop/` (tệp tạm). "Băng hiệu dụng" là mức phổ khi đoạn có tiếng giảm hơn 40 dB so với đỉnh 0,3 đến 3 kHz.

**Kết luận chính:** đến 11/2026, Hugging Face, OpenSLR, Zenodo và Mozilla Data Collective **không có** bộ cuộc gọi, họp hay lớp học tiếng Việt nào vừa băng rộng, vừa mang giấy phép CC lớn. Ứng viên sạch duy nhất là một bộ **mẫu nhỏ** (DataHive, khoảng 3,5 giờ). Các bộ điện thoại tiếng Việt cỡ 100 giờ trở lên đều là hàng thương mại, hoặc NC, hoặc chỉ dùng được trong cuộc thi.

| Bộ | Kiểu lời | Giấy phép (nguyên văn) | Hợp CS | SR đã kiểm | Lượng vi | Dùng cho |
|---|---|---|---|---|---|---|
| **datahiveai/vietnamese-conversations-sample** | cuộc gọi qua ứng dụng (Hive Calls, LiveKit, Opus), người quen nói chuyện, không kịch bản; stereo, mỗi người một kênh | "CC BY 4.0" | **có** | mp3 48 kHz stereo 128 kbps (đã kiểm vi_000001). Băng hiệu dụng: kênh trái khoảng 12 kHz, kênh phải chỉ khoảng 7 kHz (gần mức WB của Opus) | 8 cuộc, 8 người, 3 giờ 27 phút | **cả hai**: âm cứng hội thoại thật (codec Opus, DTX/VAD, chồng lời 10–15 %) và chấm vu oan |
| humyn-labs/Asian-High-Fidelity-ASR-Dataset (phần vi) | 3 hội thoại hai người dài 10–30 phút (hàng 0–2; hàng 3–5 API báo lỗi, chưa rõ). Thêm 20 tệp một người: mẫu đã nghe là **độc thoại diễn cảm xúc** (than phiền ngân hàng), có vẻ đọc hoặc diễn | "CC BY 4.0" | có | tệp một người: mp3 48 kHz stereo, băng khoảng 10–12 kHz (đã kiểm VietAudio11). Thẻ ghi "16–24 kHz". Tệp hai người: chưa kiểm (quá 50 MB) | khoảng 23 tệp | chấm vu oan (phần hội thoại). Phần độc thoại thì dè dặt |
| VN-SLU (tuyen-tran1/VN-SLU, Interspeech 2024) | lệnh trợ lý ảo hoặc nhà thông minh, ghi qua công cụ web crowdsource, câu khoảng 4 giây | **chưa rõ**: repo GitHub không có LICENSE. Zenodo 10.5281/zenodo.12734274 ghi `cc-by-4.0`, nhưng bản phát hành đó chỉ là zip README 918 byte | chưa rõ | **PCM 16 kHz mono**, băng thật khoảng 7 kHz (đã kiểm 1 tệp lấy bằng range-request) | 17.321 câu, 240 người (ước khoảng 19 giờ) | chấm vu oan cho micro ứng dụng hoặc trình duyệt (nếu làm rõ giấy phép) |
| MLC-SLM 2025 (Nexdata/Datatang), phần vi | hội thoại hai người khoảng 20 phút theo chủ đề, ghi bằng iPhone hoặc Android trong phòng yên tĩnh | DUA của cuộc thi: "redistribution or any other use is strictly prohibited". Nhãn Eval (bsmu/MLC-SLM-Eval, chỉ text) là "cc-by-sa-4.0" | **không** | thẻ ghi 16 kHz wav (chưa kiểm) | train 100,45 giờ; Eval 1 và 2 khoảng 4 giờ (phải đăng ký) | không dùng (chỉ để tham khảo) |
| SilencioNetwork/complete-voiceai-speech-dataset (vietnamese_vietnam) | độc thoại tự phát, ghi bằng thiết bị riêng của người đóng góp, có metadata thiết bị/OS/môi trường | "cc-by-nc-4.0" | không | thẻ ghi 48 kHz stereo WAV (chưa kiểm) | 16 tệp | không dùng |
| psdn-ai/CROWS-multilingual (vi) | đọc kịch bản qua ứng dụng crowdsource, có phân vùng nghi giọng tổng hợp | "cc-by-nc-4.0" | không | WAV gốc (chưa kiểm) | archives/vi/* | không dùng |
| UniDataPro / ud-nlp vietnamese-speech-recognition | cuộc gọi điện thoại (crowdsource) | "cc-by-nc-nd-4.0", bản đầy đủ phải mua | không | chưa kiểm | khoảng 10 giờ (HF chỉ có 1 mp3) | không dùng |
| Nexdata Vietnamese_Conversational_Speech_Data_by_Mobile_Phone; SpeechDataAI; DataoceanAI Dolphin | hội thoại qua điện thoại di động | thương mại (repo HF rỗng hoặc chỉ có thẻ) | không | chưa kiểm | — | không dùng |
| hustep-lab/VSASV-Dataset | xác minh người nói và giả mạo (VLSP 2023) | "cc-by-nc-4.0", gated | không | chưa kiểm | 164k thật, 174k giả | không dùng |
| FBK-MT/Speech-MASSIVE (vi-VN) | lệnh trợ lý ảo, crowdsource | "cc-by-nc-sa-4.0" (bản mirror doof-ferb/Speech-MASSIVE_vie ghi cc-by-4.0 là **sai**) | không | chưa kiểm | khoảng 1 nghìn câu | không dùng |
| vietkemmai/Data_voice_AI_human_scam | thật và clone (một phần là podcast YouTube) | "research and non-commercial purposes only" | không | chưa kiểm | 756 thật, 147 AI | không dùng |
| nectec/LOTUSDIS (**tiếng Thái**) | họp đa thiết bị, 9 micro, xa 0,12–10 m | "cc-by-sa-4.0" | có | thẻ ghi 16 kHz (chưa kiểm) | 0 giờ vi | học âm micro xa / đa thiết bị (âm học không phụ thuộc ngôn ngữ). Không dùng để chấm vi |

Đã tìm mà không có: Common Voice Spontaneous Speech tiếng Việt (MDC chỉ có Scripted 27.0), bộ họp hay lớp học tiếng Việt có giấy phép mở (VLSP 2021 Task 2 có lời họp và giảng bài nhưng không phát hành, chỉ cho người đăng ký), bộ wake-word hoặc micro xa tiếng Việt, tin nhắn thoại. CallFriend Vietnamese (LDC) và IARPA Babel 107 đều là 8 kHz kèm giấy phép LDC, nên loại.

Dữ liệu **sửa thật** tiếng Việt qua điện thoại/họp: không tìm thấy. VietPrism (arXiv 2609.30005) và SEA-Spoof chỉ có giọng tổng hợp toàn phần, không có bản ghép.

## Cách tải
- DataHive: `curl -L -O https://huggingface.co/datasets/datahiveai/vietnamese-conversations-sample/resolve/main/preview/vi_00000{1..8}.mp3`, kèm `preview/metadata.jsonl`. Không cần đăng nhập. Mỗi tệp 12–50 MB, tổng khoảng 200 MB. Bộ `datahiveai/multilingual-conversations-sample` chứa đúng 8 tệp vi này, không có thêm.
- humyn-labs: tải parquet `data/train-0000{0..10}-of-00011.parquet` (tổng 1,9 GB, không cần đăng nhập). Có thể lấy từng hàng qua `https://datasets-server.huggingface.co/rows?dataset=humyn-labs/Asian-High-Fidelity-ASR-Dataset&config=default&split=train&offset=N&length=1` (vi ở hàng 0–2 và 222–241).
- VN-SLU: thư mục Google Drive `1BDKK8vg-tByTY2EUWi6aYDjqG1NIFG8H`, gồm data.zip (id `1Kx2AGykuyqsWgKMaJF_fXPFxfx-PncoB`, 1,8 GB) cùng train/dev/test.jsonl. Không cần đăng nhập: `curl -L "https://drive.usercontent.google.com/download?id=<id>&export=download&confirm=t"`. Nên hỏi giấy phép qua tuyencbt@gmail.com trước khi dùng.

## Lưu ý
- Kênh phải của cuộc gọi DataHive bị cắt khoảng 7 kHz, kênh trái lên tới khoảng 12 kHz. Băng thông **khác nhau giữa hai người trong cùng một tệp**. Nếu trộn mono, phổ sẽ đổi theo lượt nói. Đây đúng là kiểu âm cứng dễ làm mô hình báo nhầm ghép, nên chấm theo **từng kênh** và cả bản trộn.
- Opus/LiveKit có DTX (ngắt gói khi im lặng, sinh nhiễu nền) và ẩn mất gói (PLC). Cả hai tạo ra "đường nối" thật mà không có sửa, nên là âm cứng tốt.
- Chưa bộ nào ở đây đã chạy `kiem_bo`. Phải chạy trước khi dùng.
