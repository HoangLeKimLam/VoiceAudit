# Mô hình K1 / sản phẩm / P1 dùng (29/11/2026, cập nhật 01/12/2026)

Trang này chỉ liệt kê mô hình, **không chứa tệp trọng số**. Mục đích: người chạy lại kiểm được mình đang dùng đúng bản.

- sha256 tính trên máy P1 ngày 29/11 và 01/12.
- Giấy phép đọc từ `README.md` của snapshot Hugging Face, hoặc từ tệp `LICENSE` / metadata gói, không ghi theo trí nhớ.
- K1 là luật DSP. Các mô hình vang (`gbm_F1`) và SNR (`E2`, X4) được huấn luyện lại ngay khi chạy, từ đặc trưng có sẵn (`huan_luyen.mo_hinh(...).fit`), nên chạy lại được nhờ mã, đặc trưng và seed.
- Từ 01/12, P1 có mô hình lưu thành tệp (mục ngay dưới).

## Mô hình nhóm / P1 tự tạo: tải từ Hugging Face (01/12)

- **Repo (public):** https://huggingface.co/MihuCoding/voiceaudit-p1-models (thẻ mô hình và `LICENSE.md` ghi nguồn dữ liệu, ghi công).
- **Tải và đặt đúng chỗ:** `python experts/P1/tai_mo_hinh_p1.py`. Kiểm sha256; `--kiem` chỉ kiểm, không tải.
- Thiếu `vaudit/cond_rt60.joblib` thì `vaudit/cond.py` tự quay về bộ vang cũ. Sản phẩm vẫn chạy, nhưng hàng RT60 về lại E0 (bắt 15/66 trên `p1_vang_v7`).

| tệp trên HF | đặt vào | dùng cho | trạng thái | Byte | sha256 |
|---|---|---|---|---|---|
| [`cond/cond_rt60.joblib`](https://huggingface.co/MihuCoding/voiceaudit-p1-models/resolve/main/cond/cond_rt60.joblib) | `vaudit/cond_rt60.joblib` | X2-RT60, hàng «Phòng RT60 ≤ 1,0 s» (NHAT_KY 2.100) | **đã cài** | 1 748 043 | `8c5d699096da9a9d2f6d4b471a86ddd011d0e717acf25c40cfb32b92bbeeefde` |
| [`cond/cond_models.joblib`](https://huggingface.co/MihuCoding/voiceaudit-p1-models/resolve/main/cond/cond_models.joblib) | `vaudit/cond_models.joblib` | bộ điều kiện gốc của `vaudit/cond.py` | đang dùng | 5 586 853 | `e0a04fa67b3733820ef8e2614e42ac189c41fa83eaa49d1279114f768708db6c` |
| [`seg30_ovft/model.onnx`](https://huggingface.co/MihuCoding/voiceaudit-p1-models/resolve/main/seg30_ovft/model.onnx) | `.tmp_research/models/seg30_ovft_3011/model.onnx` | seg-3.0 tinh chỉnh cùng giới, hàng «Nói chồng» (2.85) | thử nghiệm, chưa cài | 5 916 114 | `eb16531ca122f1421cfc96ede9938e0d6a8cdb490dd73a02f6f09a360b68903c` |
| [`loai16/lr.npz`](https://huggingface.co/MihuCoding/voiceaudit-p1-models/resolve/main/loai16/lr.npz) | `.tmp_v6/results/loai16/lr.npz` | L16m, hàng «Loại âm thanh» (2.76) | thử nghiệm, chưa cài | 24 302 | `dfec0c681c7145b736340e3f6066392f31ea4732160ecb0971a6056d2c4c6e09` |
| [`loai16/chon.json`](https://huggingface.co/MihuCoding/voiceaudit-p1-models/resolve/main/loai16/chon.json) | `.tmp_v6/results/loai16/chon.json` | ngưỡng L16m | thử nghiệm | 598 | `d779f981a25c5237b1c5b4221a141cc5632729b4e4d64c562bc3ce1c2036c08a` |

| `efficientat-mn10_as-ts/mn10_as.ts.pt` (**chưa tải lên HF, chờ Huấn**) | `.tmp_research/models/efficientat-mn10_as-ts/` | mạng EfficientAT mn10_as dạng TorchScript cho `vaudit/efat.py` (hàng 16 + 17, 2.137) | **đã cài** | 20 043 366 | `639656684d64e688de098f8dcc45bb9056626a54cbb1e621c521e7501691fbcb` |
| `efficientat-mn10_as-ts/loai16_lr.npz` (chưa tải lên) | như trên | L16m bản `loai16_v2` (sửa `_cua_so`, t = 0,65; 2.131 / 2.132) | **đã cài** | 24 568 | `9306c361792ec02caa0e8bdb469007b8b9faf3c055438c8b97b76d7dece20759` |
| `efficientat-mn10_as-ts/kieunoi17_lr.npz` (chưa tải lên) | như trên | LR hàng 17 khớp trên dev `kieunoi17_v2`, t_lr 2.79 | **đã cài** | 20 424 | `4a595e3425ceaf29258211502d27b3ee54218c0aa54300c907e4bb49717b484b` |

- Không đưa lên: `emb.npz`, `diem.npz`, `cond_learn.npz`. Đó là đặc trưng trích từ dữ liệu, không phải mô hình.
- `loai16/lr.npz` và `loai16/chon.json` trên HF là **bản cũ** (trước khi sửa `_cua_so`), chỉ giữ để đối chiếu.
- Từ 06/12, hàng 17 có tệp LR riêng (`kieunoi17_lr.npz`), không học lại lúc chạy nữa. X4 (hàng 13) vẫn học lại lúc chạy.
- `mn10_as.ts.pt` sinh từ `mn10_as_mAP_471.pt` (MIT, bảng dưới) bằng `experts/P1/coverage/xuat_efat_ts.py xuat`. Khi phát hành phải kèm giấy phép MIT của EfficientAT.

## Mô hình bên thứ ba P1 tải khi thử 30/11–01/12: tải từ nguồn gốc (không chép lại)

| Mô hình | Link tải chính thức | Tệp | Byte | sha256 | Giấy phép |
|---|---|---|---|---|---|
| Silero VAD (gói pip `silero-vad` 6.3) | https://github.com/snakers4/silero-vad · `pip install silero-vad==6.3` | `silero_vad.onnx` (trong gói) | 2 204 103 | `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31` | MIT |
| | | `silero_vad.jit` | 2 241 404 | `07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a` | |
| EfficientAT mn10_as | https://github.com/fschmid56/EfficientAT (bản phát hành `mn10_as_mAP_471.pt`) | `mn10_as_mAP_471.pt` | 19 708 753 | `0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e` | MIT |
| WeSpeaker ResNet34-LM | https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM | `voxceleb_resnet34_LM.onnx` | 26 530 309 | `7bb2f06e9df17cdf1ef14ee8a15ab08ed28e8d0ef5054ee135741560df2ec068` | CC BY 4.0 |
| CAM++ (3D-Speaker, bản ONNX sherpa-onnx) | https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models | `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` | 28 281 165 | `53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b` | Apache-2.0 |
| | | `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` | 29 596 979 | `98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5` | |
| | | `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | 28 281 139 | `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25` | |
| DNSMOS P.835 | https://github.com/microsoft/DNS-Challenge (thư mục `DNSMOS/DNSMOS`, commit `785ab122…`) | `sig_bak_ovr.onnx` | 1 157 965 | `269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd` | mã MIT; mô hình CC BY 4.0 (suy từ LICENSE repo) |
| GTCRN | https://github.com/Xiaobin-Rong/gtcrn | `gtcrn_simple.onnx` | 535 638 | `e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534` | MIT |
| SpeechBrain ECAPA | https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb | `embedding_model.ckpt` (và 3 tệp nhỏ) | 83 316 686 | `0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2` | Apache-2.0 |
| pyannote community-1 | https://huggingface.co/pyannote/speaker-diarization-community-1 (có cổng, mỗi người tự đồng ý) | snapshot `3533c8cf` | – | xem NHAT_KY 2.59 | CC BY 4.0 |
| NVIDIA Sortformer 4spk-v2 | https://huggingface.co/nvidia/diar_sortformer_4spk-v2 (chạy trong `venv_nemo` riêng) | – | – | – | **cần kiểm lại:** 2.62 ghi CC BY 4.0, nhưng các bản khác trong họ ghi NVIDIA Open Model License / CC BY-NC (nghiên cứu 01/12) |
| SepFormer WSJ0-2mix (hàng 20, **đã thử, trượt**, NHAT_KY 2.112) | https://huggingface.co/speechbrain/sepformer-wsj02mix | `masknet.ckpt` (và `encoder.ckpt`, `decoder.ckpt`, `hyperparams.yaml`) | 113 108 458 | `57dd5f49bf21c5a2101bb4e46648d05d34d517a59e26f0b06646d0bebe8214c7` | Apache-2.0 |
| MossFormer2_SS_16K (hàng 20, **đã thử, trượt**, NHAT_KY 2.112) | https://huggingface.co/alibabasglab/MossFormer2_SS_16K · mã: ClearerVoice-Studio commit `6b3774dc` (Apache-2.0) | `last_best_checkpoint.pt` | 670 353 271 | `00a3a48bda492db1e829b85dd443f8f43a43039a3e90f1a24962ea9caf14a11a` | Apache-2.0 (HF) / MIT (GitHub) |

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
| `D:/venv_brouhaha`, `D:/venv_gpu` (Python 3.11, torch 2.5.1 cpu / 2.7.1+cu128) | Brouhaha; `venv_gpu` còn dùng cho whisper (M2), SepFormer, MossFormer2. 01/12: thêm `rotary-embedding-torch==0.9.2` (`--no-deps`) vào `venv_gpu` cho MossFormer2 |

- Cache HF: `F:/hf_cache/hub`. `v6/common.setup_env` đổi `HF_HOME` sang `D:/VoiceAudit/.hf_cache`, mà cache đó thiếu `preprocessor_config.json` của XLS-R, nên phải đặt thêm `HF_HUB_CACHE=F:/hf_cache/hub`.
- Đặt cả `HF_HUB_OFFLINE=1` và `TRANSFORMERS_OFFLINE=1`.
