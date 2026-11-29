# Mô hình K1 / sản phẩm / P1 dùng (29/11/2026)

Trang này chỉ liệt kê mô hình, **không chứa tệp trọng số**. Mục đích: người chạy lại kiểm được mình đang dùng đúng bản.

- sha256 tính trên máy P1 ngày 29/11.
- Giấy phép đọc từ `README.md` của snapshot Hugging Face, hoặc từ tệp `LICENSE` / metadata gói, không ghi theo trí nhớ.
- **P1 không có checkpoint riêng.** K1 là luật DSP. Các mô hình vang (`gbm_F1`) và SNR (`E2`) được huấn luyện lại ngay khi chạy, từ đặc trưng có sẵn (`huan_luyen.mo_hinh(...).fit`), nên chạy lại được nhờ mã, đặc trưng và seed.

## Mô hình bên thứ ba

| Mô hình | Ai dùng | Snapshot / bản | Tệp | Byte | sha256 | Giấy phép |
|---|---|---|---|---|---|---|
| `openai/whisper-small` | K1 mở rộng: Ngôn ngữ (`vaudit/k1x.py`) | `973afd24…` | `model.safetensors` (transformers nạp mặc định) | 966 995 080 | `1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b` | apache-2.0 |
| | | | `pytorch_model.bin` | 967 092 419 | `ea40d8f6c99cada3695b9ddec20d5ee228a58292650b79c94d8600f567bf9b37` | |
| `MIT/ast-finetuned-audioset-10-10-0.4593` | K1: Loại âm thanh (`vaudit/events.py`) | `f826b80d…` | `model.safetensors` | 346 404 948 | `ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d` | bsd-3-clause |
| | | | `pytorch_model.bin` | 346 445 675 | `9ca280ba0276a0d2243f7dd561c72b10cc7c3955a2b1f12e42e93983f24b8ca4` | |
| `nguyenvulebinh/wav2vec2-base-vietnamese-250h` | K1: mặt nạ lời CTC (`vaudit/asr.py`) | `69e90005…` | `pytorch_model.bin` | 377 906 903 | `2529ffc057c90b3d576ea109999ea49f3bab9691f7a93297a91d69ce8c981f84` | **cc-by-nc-4.0** |
| resemblyzer `VoiceEncoder` | K1: Số người nói | gói pip 0.1.4 | `resemblyzer/pretrained.pt` | 17 090 379 | `39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e` | metadata gói ghi `UNKNOWN`; chưa kiểm repo gốc |
| pyannote segmentation 3.0 (bản sherpa-onnx) | K1 mở rộng: Nói chồng (`vaudit/k1x.py`) | bản phát hành sherpa-onnx | `model.onnx` | 5 992 913 | `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079` | MIT |
| `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` | Sản phẩm: XLS-R (`v6/product/pipeline.py`) | `f7050b58…` | `model.safetensors` | 1 262 859 296 | `8bff7244579a5c0f22f9994848c7eee2e038a07358bfebfbe75b38bd11d39b90` | apache-2.0 |
| `pyannote/brouhaha` | P1 đo SNR / C50 / tỉ lệ lời làm nhãn độc lập (`experts/P1/build_cond/do_gpu.py`); không thuộc sản phẩm | `c93c9b53…` | `pytorch_model.bin` | 47 224 097 | `9c237e4a7b1de8b456dbee25db853342bf374b19d8732b72b61356519e390ae1` | mã MIT, trọng số OpenRAIL, **có cổng: không phát lại**, mỗi người tự đồng ý điều khoản trên HF |

**Cần nhóm lưu ý:** mô hình CTC tiếng Việt mà K1 dùng có giấy phép **CC BY-NC 4.0**, tức không được dùng thương mại. P1 không đưa mô hình này vào; nó có trong K1 từ trước. Nếu sản phẩm có mục đích thương mại thì nhóm cần quyết.

## Checkpoint sản phẩm của nhóm (không phải của P1)

- Gồm `tcn_*`, `ft_ft2_*`, `heads_final_*`; nằm ở `.tmp_v6/cache/` (khoảng 156 MB).
- sha1 từng tệp đã ghim trong `.tmp_v6/results/thresholds_v9F.json` (`params.ckpt_sha1`). e2e chạy với `strict` sẽ từ chối checkpoint lệch sha1.
- P1 không sửa và không push các tệp này.

## Đường dẫn và môi trường trên máy P1

| Môi trường | Dùng cho |
|---|---|
| `.venv` (CPU) | sản phẩm, e2e, K1 khi ghép |
| `D:/venv_k1gpu` (`K1_GPU=1`, `K1_THREADS=3`, tắt TF32) | chấm K1 trên GPU |
| `D:/venv_brouhaha`, `D:/venv_gpu` (Python 3.11, torch 2.5.1 cpu / 2.7.1+cu128) | Brouhaha |

- Cache HF: `F:/hf_cache/hub`. `v6/common.setup_env` đổi `HF_HOME` sang `D:/VoiceAudit/.hf_cache`, mà cache đó thiếu `preprocessor_config.json` của XLS-R, nên phải đặt thêm `HF_HUB_CACHE=F:/hf_cache/hub`.
- Đặt cả `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1`.
