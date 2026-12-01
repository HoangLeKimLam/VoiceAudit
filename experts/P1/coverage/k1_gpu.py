"""Chạy K1 trên GPU KHI CHẤM (Huấn duyệt 26/11, NHAT_KY_P1 2.37). Không sửa mã sản phẩm: K1 khi ghép vẫn chạy CPU.
Môi trường D:\\venv_k1gpu (gói như .venv, torch 2.11.0+cu128). TF32 tắt. CPU chỉ giữ 2 luồng cho phần còn lại (giải mã, DSP, onnx).
Gọi `bat()` một lần trước khi gọi k1.check: chuyển ASR CTC, AST (k1x / events), Resemblyzer sang cuda; Whisper (extended) cũng chuyển.
Trước khi sửa vaudit/k1.py theo kết quả chấm GPU, phải chạy lại trên CPU và so khớp (luật P1 3.8).
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)


def _boc(m, dev):
    """Bọc mô hình HF: đầu vào → cuda, đầu ra (tensor / ModelOutput) → cpu, để mã K1 gọi .numpy() như cũ."""
    import torch

    class G(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner.to(dev).eval()
            self.config = getattr(inner, "config", None)

        def forward(self, *a, **kw):
            mv = lambda v: v.to(dev) if torch.is_tensor(v) else v  # noqa: E731
            out = self.inner(*[mv(x) for x in a], **{k: mv(v) for k, v in kw.items()})
            if torch.is_tensor(out):
                return out.cpu()
            for k in list(out.keys()):
                if torch.is_tensor(out[k]):
                    out[k] = out[k].cpu()
            return out

        def generate(self, *a, **kw):
            mv = lambda v: v.to(dev) if torch.is_tensor(v) else v  # noqa: E731
            return self.inner.generate(*[mv(x) for x in a], **{k: mv(v) for k, v in kw.items()}).cpu()
    return G(m)


def nhe_cpu() -> None:
    """Huấn cần CPU cho việc khác (26/11): tiến trình chấm chạy ưu tiên Idle (Windows) và ít luồng."""
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "2")
    if os.name == "nt" and os.environ.get("K1_UU_TIEN") != "thuong":     # Huấn 30/11: J0 chạy 4 luồng, ưu tiên thường
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)   # IDLE_PRIORITY_CLASS


def bat(dev: str = "cuda", threads: int = 2) -> None:
    import torch
    assert torch.cuda.is_available(), "không có CUDA: chạy bằng D:\\venv_k1gpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("K1_THREADS", threads)))     # Huấn 27/11: máy rảnh thì cho nhiều nhân hơn
    nhe_cpu()
    from vaudit import asr, events, k1, k1x
    asr._load()
    asr._state["model"] = _boc(asr._state["model"], dev)
    fx, m, g = k1x._ast()
    k1x._CACHE["ast"] = (fx, _boc(m, dev), g)
    if events.available():
        fx, m, g = events._ast()
        events._CACHE["ast"] = (fx, _boc(m, dev), g)
    from resemblyzer import VoiceEncoder
    k1.count_speakers.enc = VoiceEncoder(dev, verbose=False)
    try:
        sess = k1x._seg()                      # onnx CPU (không có onnxruntime-gpu): giới hạn luồng
        del sess
    except Exception:  # noqa: BLE001
        pass


def selftest() -> None:
    """So K1 GPU với K1 CPU trên một tệp T1.x: cùng quyết định, số đo lệch nhỏ."""
    import json
    import copy
    from vaudit import k1
    p = os.path.join(ROOT, "data_labels", "v6", "k1axes", "v2", json.load(open(os.path.join(ROOT, "data_labels", "v6", "k1axes", "v2", "cases.json"),
                                                                               encoding="utf-8"))["files"][0]["file"])
    a = copy.deepcopy(k1.check(p))
    bat()
    b = k1.check(p)
    ka, kb = a["measures"]["kenh"][0], b["measures"]["kenh"][0]
    print(p, a["decision"], b["decision"], ka.get("tieng_noi_s"), kb.get("tieng_noi_s"), ka.get("so_nguoi_noi"), kb.get("so_nguoi_noi"))
    assert a["decision"] == b["decision"] and a["reasons"] == b["reasons"]
    print("k1_gpu selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    selftest()
