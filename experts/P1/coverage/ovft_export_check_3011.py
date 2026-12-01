"""Hàng 20, bước 4 (2.70): kiểm đường xuất ONNX. Nạp seg-3.0 PyTorch (gói community-1, cùng kiến trúc PyanNet), xuất ONNX
(N,1,160000)->(N,589,7) bằng torch.onnx.export, so với ONNX sản phẩm.
  D:/venv_gpu/Scripts/python.exe experts/P1/coverage/ovft_export_check_3011.py export      (xuất + lưu đầu ra torch)
  .venv/Scripts/python.exe       experts/P1/coverage/ovft_export_check_3011.py so          (so với ONNX sản phẩm bằng onnxruntime)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CKPT = glob.glob("F:/hf_cache/hub/models--pyannote--speaker-diarization-community-1/snapshots/*/segmentation/pytorch_model.bin")[0]
WORK = os.path.join(ROOT, ".tmp_v6", "ovft")
PROD = os.path.join(ROOT, ".tmp_research", "models", "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
W = 160000
sys.path.append(os.path.join(ROOT, ".tmp_v6", "pydeps"))   # chỉ có onnx + protobuf (không đè numpy của venv)


def nap_goc():
    """seg-3.0 PyTorch từ checkpoint đã có sẵn (weights_only=True + add_safe_globals cho đúng 3 lớp)."""
    import torch
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from pyannote.audio.models.segmentation import PyanNet
    torch.serialization.add_safe_globals([Specifications, Problem, Resolution])
    ck = torch.load(CKPT, map_location="cpu", weights_only=True)
    hp = ck["hyper_parameters"]
    m = PyanNet(sincnet=hp["sincnet"], lstm=hp["lstm"], linear=hp["linear"], sample_rate=16000, num_channels=1)
    m.specifications = ck["pyannote.audio"]["specifications"]
    m.build()
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def xuat_onnx(m, path: str) -> None:
    import torch
    m = m.cpu().eval()
    with torch.no_grad():
        torch.onnx.export(m, torch.randn(1, 1, W), path, opset_version=13, input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "N", 2: "T"}, "y": {0: "N", 1: "T"}}, dynamo=False)


def mau() -> np.ndarray:
    ds = sorted(glob.glob(os.path.join(ROOT, "data_labels", "v6", "p1_tunhien_v2", "*", "*.wav")))[::40][:8]
    xs = []
    for p in ds:
        x, sr = sf.read(p, dtype="float32")
        assert sr == 16000 and x.ndim == 1
        x = np.pad(x[:W], (0, max(0, W - len(x))))
        xs.append(x.reshape(1, 1, W))
    return np.concatenate(xs)


def main() -> None:
    os.makedirs(WORK, exist_ok=True)
    if sys.argv[1] == "export":
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m = nap_goc()
        xuat_onnx(m, os.path.join(WORK, "goc_export.onnx"))
        x = mau()
        with torch.no_grad():
            y = m(torch.from_numpy(x)).numpy()
        np.save(os.path.join(WORK, "mau_x.npy"), x)
        np.save(os.path.join(WORK, "mau_torch_y.npy"), y)
        print("xuat xong", y.shape)
    else:
        import onnxruntime as ort
        x, yt = np.load(os.path.join(WORK, "mau_x.npy")), np.load(os.path.join(WORK, "mau_torch_y.npy"))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        out = {}
        for ten, p in (("sanpham", PROD), ("xuat_lai", os.path.join(WORK, "goc_export.onnx"))):
            s = ort.InferenceSession(p, so)
            out[ten] = np.concatenate([s.run(None, {s.get_inputs()[0].name: x[i:i + 4]})[0] for i in range(0, len(x), 4)])
        res = {"shape": list(out["sanpham"].shape)}
        for a, b, k in (("sanpham", "xuat_lai", "onnx_sanpham_vs_xuat_lai"), ("sanpham", None, "onnx_sanpham_vs_torch"), ("xuat_lai", None, "onnx_xuat_lai_vs_torch")):
            A, B = out[a], (out[b] if b else yt)
            res[k] = {"max_abs": float(np.abs(A - B).max()), "mean_abs": float(np.abs(A - B).mean()),
                      "argmax_khac": int((A.argmax(-1) != B.argmax(-1)).sum()), "so_khung": int(A.shape[0] * A.shape[1])}
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
