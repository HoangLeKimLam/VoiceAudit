# -*- coding: utf-8 -*-
"""Hàng 20, ứng viên K1 `OVft` (NHAT_KY 2.70): dòng «nói chồng» dùng seg-3.0 TINH CHỈNH (.tmp_research/models/seg30_ovft_3011/model.onnx).
Chỉ vá `k1x.overlap_share`; `k1x._seg` (seg-3.0 gốc) giữ nguyên cho hàng 19 và mọi chỗ khác. Không sửa vaudit/* hay uv_3011.py:
vá `uv_3011._mot` lúc chạy, theo mẫu chay_sw19_3011 / chay_ghep19_3011.
Tên: `OVft` (mặc định model.onnx ở trên) hoặc `OVft@<đường dẫn .onnx>`; ghép được với ứng viên khác bằng «+» (vd. k1moi+OVft).

  .venv/Scripts/python.exe experts/P1/coverage/ovft_3011.py selftest
  .venv/Scripts/python.exe experts/P1/coverage/ovft_3011.py quet <p1set|bo:<bộ>|that> <uv1,uv2,...>     ví dụ: bo:p1_noichong_v3 k1moi,OVft   (CHỈ Claude mở test)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uv_3011 as V  # noqa: E402

ROOT = V.ROOT
OVFT_ONNX = os.path.join(ROOT, ".tmp_research", "models", "seg30_ovft_3011", "model.onnx")
_SES: dict = {}
_truoc = V._mot


def phien(path: str):
    """Phiên onnxruntime của mô hình ứng viên; cùng tuỳ chọn như k1x._seg (CPU, 2 luồng). Nhớ đệm theo đường dẫn."""
    if path not in _SES:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 2
        _SES[path] = ort.InferenceSession(path, so)
    return _SES[path]


def overlap_share_onnx(sess):
    """Đúng từng dòng k1x.overlap_share (cửa sổ 10 s không chồng, lô 4, argmax, lớp ≥ 4 là chồng) nhưng với phiên `sess`."""
    def overlap_share(y: np.ndarray) -> dict:
        W = 10 * 16000
        n = len(y)
        pad = (-n) % W
        x = np.pad(y.astype(np.float32), (0, pad)).reshape(-1, 1, W)
        cls = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 4]})[0].argmax(-1).ravel() for i in range(0, len(x), 4)])
        cls = cls[:int(n / W * 589) + 1] if pad else cls
        speech = cls > 0
        ov = cls >= 4
        return {"noi_chong": float(ov.sum() / max(1, speech.sum())), "khung_noi": int(speech.sum())}
    return overlap_share


def _mot(p: str, k1, k1x, events):
    if p != "OVft" and not p.startswith("OVft@"):
        return _truoc(p, k1, k1x, events)
    path = OVFT_ONNX if p == "OVft" else p.split("@", 1)[1]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    cu = k1x.overlap_share
    k1x.overlap_share = overlap_share_onnx(phien(path))
    return lambda: setattr(k1x, "overlap_share", cu)


V._mot = _mot


def selftest() -> None:
    from vaudit import events, k1, k1x
    rng = np.random.default_rng(0)
    y = (0.05 * rng.standard_normal(25 * 16000)).astype(np.float32)               # 25 s: có đệm (pad), khác bội của 10 s
    goc = k1x.overlap_share
    assert overlap_share_onnx(phien(k1x.SEG_ONNX))(y) == goc(y), "hàm chép phải trùng k1x.overlap_share trên mô hình gốc"
    if os.path.exists(OVFT_ONNX):
        s = phien(OVFT_ONNX)
        x = np.zeros((3, 1, 160000), np.float32)
        out = s.run(None, {s.get_inputs()[0].name: x})[0]
        assert out.shape == (3, 589, 7) and np.allclose(np.exp(out).sum(-1), 1.0, atol=1e-4), out.shape
        b1 = s.run(None, {s.get_inputs()[0].name: x[:1]})[0]
        assert np.abs(b1 - out[:1]).max() < 1e-3, "lô 1 và lô 3 phải cho cùng kết quả"
        go = _mot("OVft", k1, k1x, events)
        assert k1x.overlap_share is not goc
        r = k1x.overlap_share(y)
        assert set(r) == {"noi_chong", "khung_noi"} and 0.0 <= r["noi_chong"] <= 1.0
        sess_goc = k1x._seg()
        assert sess_goc is k1x._seg() and k1x._CACHE["seg"] is sess_goc, "seg gốc (hàng 19) không bị đổi"
        go()
        assert k1x.overlap_share is goc, "gỡ vá phải trả lại hàm gốc"
    else:
        print("(chưa có model ONNX ứng viên: chỉ kiểm hàm chép)")
    assert V._mot is _mot and _truoc("Zzz", None, None, None) is None
    print("ovft_3011 selftest dat")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "selftest":
        selftest()
    else:
        V.quet(sys.argv[2], sys.argv[3].split(","))
