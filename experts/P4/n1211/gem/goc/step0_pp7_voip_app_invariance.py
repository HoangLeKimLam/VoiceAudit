#!/usr/bin/env python3
"""
Phương pháp 7 (Bước 0 & Pipeline Augment - Chặng C):
Huấn luyện bất biến chuỗi DSP app gọi (WebRTC-APM HPF/NS/AGC/CNG + Opus-SILK / AMR-WB + NetEQ-PLC âm tính)
và trích 8 đặc trưng hồi âm / màu kênh THUẦN HỮU THANH (Voiced-Only RIR & Modulation Decay) cho mối thay Zalo.

Cổng kiểm tra trên val OOF qua mô phỏng VoIP (tuyệt đối không chạm tập đánh giá kênh app).
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt


# ==============================================================================
# 1. Mô phỏng chuỗi DSP app gọi (HPF + Noise Gate/CNG + PLC + Opus/AMR-WB)
# ==============================================================================
def simulate_voip_chain_numpy(x: np.ndarray, sr: int = 16000, mode: str = "opus_voip", plc_rate: float = 0.02, rng: np.random.Generator = None) -> np.ndarray:
    """
    Mô phỏng chuỗi WebRTC + CELP/SILK + mất gói PLC:
    1. HPF 100 Hz (như mic/WebRTC).
    2. Giả lập WebRTC NS + CNG: làm mượt/thay khoảng lặng bằng nhiễu tiện nghi đồng nhất.
    3. Chèn vết vá mất gói NetEQ-PLC (20-40ms lặp khung + cross-fade) cho mẫu thật 01 / mẫu train.
    4. Đi qua codec thật `libopus -application voip` (14 kbps) hoặc `libopencore_amrwb` (12.65 kbps) qua ffmpeg.
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. HPF 100 Hz
    b, a = butter(2, 100.0 / (0.5 * sr), btype="highpass")
    y = filtfilt(b, a, x).astype(np.float32)

    # 2. WebRTC NS + CNG (triệt bước nhảy nền lặng giữa hai phía)
    hop = 320  # 20ms
    n_f = len(y) // hop
    frames = y[: n_f * hop].reshape(n_f, hop).copy()
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    vad_thr = np.percentile(rms, 80) * 0.08
    cng_level = float(np.percentile(rms, 15)) * 0.4
    for i in range(n_f):
        if rms[i] < vad_thr:
            frames[i] = rng.normal(0.0, cng_level, size=hop).astype(np.float32)

    # 3. Giả lập NetEQ Packet-Loss Concealment (PLC 20-40ms)
    if plc_rate > 0:
        for i in range(2, n_f - 2):
            if rng.random() < plc_rate:
                # Lặp lại chu kỳ trước + suy giảm nhẹ (giống PLC thực tế)
                frames[i] = frames[i - 1] * 0.85

    y_proc = frames.reshape(-1)
    if len(y) > len(y_proc):
        y_proc = np.concatenate([y_proc, y[len(y_proc) :]])

    # 4. Đi qua codec thoại thực (nếu có ffmpeg)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return y_proc

    with tempfile.TemporaryDirectory() as td:
        in_wav = Path(td) / "in.wav"
        out_wav = Path(td) / "out.wav"
        pcm = np.clip(y_proc * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(str(in_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

        if mode == "amrwb":
            enc = Path(td) / "tmp.amr"
            cmd1 = [ffmpeg, "-y", "-loglevel", "error", "-i", str(in_wav), "-ar", "16000", "-ac", "1", "-c:a", "libvo_amrwbenc", "-b:a", "12.65k", str(enc)]
        else:
            enc = Path(td) / "tmp.opus"
            cmd1 = [ffmpeg, "-y", "-loglevel", "error", "-i", str(in_wav), "-ar", "16000", "-ac", "1", "-c:a", "libopus", "-b:a", "14k", "-application", "voip", str(enc)]

        r1 = subprocess.run(cmd1, capture_output=True)
        if r1.returncode != 0 or not enc.exists():
            return y_proc
        cmd2 = [ffmpeg, "-y", "-loglevel", "error", "-i", str(enc), "-ar", "16000", "-ac", "1", str(out_wav)]
        r2 = subprocess.run(cmd2, capture_output=True)
        if r2.returncode != 0 or not out_wav.exists():
            return y_proc
        with wave.open(str(out_wav), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


# ==============================================================================
# 2. 8 đặc trưng Hồi âm & Màu Kênh Thuần Hữu Thanh (cho mối thay Zalo)
# ==============================================================================
def extract_voiced_only_rir_features(x: np.ndarray, sr: int = 16000, hop: int = 320) -> np.ndarray:
    """
    Tính đặc trưng trên CHỈ các khung nguyên âm năng lượng cao (nơi WebRTC NS mở cổng hoàn toàn).
    Trả về (T_20ms, 8):
      [0..3]: Năng lượng phổ điều chế (Modulation spectrum 2-16 Hz) trên 4 dải tần hữu thanh
      [4..7]: 4 hệ số cepstrum bậc cao (quefrency 5-25 ms) phản ánh RIR phòng sớm trong nguyên âm.
    """
    n_f = len(x) // hop
    if n_f < 10:
        return np.zeros((max(1, n_f), 8), dtype=np.float32)
    frames = x[: n_f * hop].reshape(n_f, hop)
    e = np.mean(frames ** 2, axis=1)
    # Mặt nạ nguyên âm năng lượng cao (> 35% phân vị 90)
    voiced_hi = e > (np.percentile(e, 90) * 0.12)

    spec = np.abs(np.fft.rfft(frames * np.hanning(hop)[None, :], n=512, axis=1)) + 1e-7
    log_s = np.log(spec)
    # 4 dải tần thoại sống qua app: [200-600, 600-1400, 1400-2600, 2600-3800 Hz]
    df = sr / 512.0
    bands = [(int(200 / df), int(600 / df)), (int(600 / df), int(1400 / df)), (int(1400 / df), int(2600 / df)), (int(2600 / df), int(3800 / df))]
    band_env = np.column_stack([log_s[:, b0:b1].mean(axis=1) for b0, b1 in bands])

    # Modulation energy 2-16 Hz (cửa sổ trượt 15 khung = 300ms)
    mod_feats = np.zeros((n_f, 4), dtype=np.float32)
    for i in range(n_f):
        lo, hi = max(0, i - 7), min(n_f, i + 8)
        sub = band_env[lo:hi]
        v_sub = voiced_hi[lo:hi]
        if np.sum(v_sub) >= 3:
            mod_feats[i] = np.std(sub[v_sub], axis=0)

    # Cepstrum bậc cao quefrency 5-25ms (bin 80..400 ở 16kHz với FFT 512 -> bin 80..250)
    ceps = np.fft.irfft(log_s, axis=1)
    q_bins = [(40, 80), (80, 120), (120, 170), (170, 230)]
    rir_ceps = np.column_stack([np.mean(np.abs(ceps[:, q0:q1]), axis=1) for q0, q1 in q_bins])
    # Khoá về 0 ở khung không phải nguyên âm cao năng lượng
    rir_ceps[~voiced_hi] = 0.0
    return np.concatenate([mod_feats, rir_ceps], axis=1).astype(np.float32)


# ==============================================================================
# 3. Hàm mất mát nhất quán Sạch - VoIP (dùng khi fine-tune LoRA / Side-Net)
# ==============================================================================
def clean_voip_consistency_loss(z_clean: torch.Tensor, z_voip: torch.Tensor, voiced_mask: torch.Tensor) -> torch.Tensor:
    """
    Ép biểu diễn ẩn hai bên vết cắt trên khung hữu thanh của bản qua VoIP khớp với bản sạch.
    z_clean, z_voip: (B, T, D); voiced_mask: (B, T) bool/float.
    """
    diff2 = (z_clean - z_voip).pow(2).mean(dim=-1)
    w = voiced_mask.float()
    return (diff2 * w).sum() / (w.sum() + 1e-6)


def main():
    ap = argparse.ArgumentParser(description="Bước 0 PP7: Tạo tập val VoIP mô phỏng & trích 8 đặc trưng RIR hữu thanh")
    ap.add_argument("--in-wav", required=True)
    ap.add_argument("--out-voip-wav", required=True)
    ap.add_argument("--mode", choices=["opus_voip", "amrwb"], default="opus_voip")
    args = ap.parse_args()

    with wave.open(args.in_wav, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    y = simulate_voip_chain_numpy(x, sr=sr, mode=args.mode)
    pcm = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(args.out_voip_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    f8 = extract_voiced_only_rir_features(y, sr=sr)
    print(json.dumps({"out_voip_wav": args.out_voip_wav, "voiced_rir_shape": list(f8.shape)}, indent=2))


if __name__ == "__main__":
    main()
