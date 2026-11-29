# -*- coding: utf-8 -*-
"""P2 — chay v6.product.e2e_test voi MOI mo hinh mang no-ron tren GPU, KHONG sua ma san pham (va luc chay, trong tien trinh nay).

Len GPU (fp32): XLS-R, 6 tang FT-2 + dau FT, Whisper (ngon ngu), AST (loai am thanh, 2 ban), wav2vec2 nhan dang loi (mat na tieng noi).
Van o CPU (nhe): giai ma ffmpeg, so do tin hieu cua K1, pyannote ONNX (noi chong), TCN nho, dau ca tep sklearn, giai ma dong.

KHAC cau hinh phat hanh: XLS-R va FT chay fp32 thay vi int8 (luong tu hoa dong khong chay tren GPU) -> diem lech nhe so voi ban CPU.
Vi vay ket qua ghi tag rieng va phai doi chieu voi ban CPU truoc khi dung (lenh `so`).

Can PyTorch CUDA (ban +cpu trong .venv khong dung duoc): cai vao thu muc rieng roi dat PYTHONPATH:
  .venv/Scripts/python.exe -m pip install --target .cache/gpu_lib --no-deps "torch==2.14.0+cu130" --index-url https://download.pytorch.org/whl/cu130
  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/lanh_tinh/chay_gpu.py chay --tag _p2_lanh_gpu -- \
      --sets p2xlanhvi p2xlanhen --n-real 5000 --n-app 0 --no-pdf --threads 2
  .venv/Scripts/python.exe lanes/P2/lanh_tinh/chay_gpu.py so --tag _p2_lanh_gpu --tag-cpu _p2_lanh      (doi chieu GPU vs CPU tren cac tep chung)"""
from __future__ import annotations

import argparse
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chay_song_song as SS  # noqa: E402

DEV = "cuda"


def to_dev(x):
    import torch
    return x.to(DEV) if isinstance(x, torch.Tensor) else x


def to_cpu(x):
    """Tensor / tuple / list / ModelOutput -> cung cau truc, tensor ve CPU fp32."""
    import torch
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu() if x.is_floating_point() else x.detach().cpu()
    if isinstance(x, dict):
        return type(x)(**{k: to_cpu(v) for k, v in x.items()})
    if isinstance(x, (tuple, list)):
        return type(x)(to_cpu(v) for v in x)
    return x


class OnGpu:
    """Boc mot mo hinh: dau vao CPU -> GPU, chay khong gradient, dau ra ve CPU. Ma goi (cua lane khac) khong can biet thiet bi."""

    def __init__(self, model, move: bool = True):
        self._m = model.to(DEV).float().eval() if move else model

    def __call__(self, *a, **kw):
        import torch
        with torch.no_grad():
            return to_cpu(self._m(*[to_dev(x) for x in a], **{k: to_dev(v) for k, v in kw.items()}))

    def __getattr__(self, name):
        import torch
        v = getattr(self._m, name)
        return OnGpu(v, move=False) if isinstance(v, torch.nn.Module) else v


def boc_bo_nap(mod, ten_ham: str, cache: dict, khoa: str, vi_tri: int | None) -> None:
    """Sau khi ham nap goc chay, thay mo hinh trong bo dem bang ban boc GPU (mot lan). vi_tri None: gia tri bo dem la chinh mo hinh."""
    goc = getattr(mod, ten_ham)

    def nap(*a, **kw):
        goc(*a, **kw)
        v = cache[khoa]
        m = v if vi_tri is None else v[vi_tri]
        if not isinstance(m, OnGpu):
            cache[khoa] = OnGpu(m) if vi_tri is None else tuple(OnGpu(m) if i == vi_tri else t for i, t in enumerate(v))
        return goc(*a, **kw)
    setattr(mod, ten_ham, nap)


def va_gpu() -> None:
    """Dat moi mo hinh mang no-ron len GPU bang cach va cac ham nap (khong sua tep nao)."""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch nay khong co CUDA. Dat PYTHONPATH toi .cache/gpu_lib (xem dau tep).")
    ident = lambda m, *a, **kw: m                                   # noqa: E731  GPU khong chay luong tu hoa dong -> giu fp32
    torch.quantization.quantize_dynamic = ident
    torch.ao.quantization.quantize_dynamic = ident

    from vaudit import asr, events, k1x
    boc_bo_nap(asr, "_load", asr._state, "model", None)
    boc_bo_nap(k1x, "_whisper", k1x._CACHE, "whisper", 1)
    boc_bo_nap(k1x, "_ast", k1x._CACHE, "ast", 1)
    boc_bo_nap(events, "_ast", events._CACHE, "ast", 1)

    from v6.product import fthead, pipeline
    ft_init, ft_probs = fthead.FTHead.__init__, fthead.FTHead.chunk_probs

    def ft_init_gpu(self, *a, **kw):
        ft_init(self, *a, **kw)
        for ten in ("layers", "ln", "proj", "tcn"):
            setattr(self, ten, getattr(self, ten).to(DEV).float())

    def ft_probs_gpu(self, hs_first):
        return ft_probs(self, hs_first.to(DEV).float())

    fthead.FTHead.__init__, fthead.FTHead.chunk_probs = ft_init_gpu, ft_probs_gpu
    p_init = pipeline.Product.__init__

    def p_init_gpu(self, *a, **kw):
        p_init(self, *a, **kw)
        self.xlsr = OnGpu(self.xlsr)

    pipeline.Product.__init__ = p_init_gpu
    print(f"GPU: {torch.cuda.get_device_name(0)} · torch {torch.__version__} · XLS-R / FT / Whisper / AST / ASR chay fp32 tren GPU", flush=True)


def chay(tag: str, e2e_args: list[str]) -> int:
    va_gpu()
    SS.chay_phan(0, 1, tag, e2e_args)
    rows, bad = SS.gop(tag, 1)
    meta, r = SS.doc_dong(SS.duong_json(tag))
    meta["thiet_bi"] = "GPU fp32 (lanes/P2/lanh_tinh/chay_gpu.py), khác cấu hình phát hành int8 trên CPU"
    json.dump({"meta": meta, "rows": r}, open(SS.duong_json(tag), "w", encoding="utf-8"), ensure_ascii=False, default=float)
    print(f"da gop {rows} dong (bo {bad} dong hong) -> {SS.duong_json(tag)}", flush=True)
    return 0


def so_sanh(rows_gpu: list[dict], rows_cpu: list[dict]) -> dict:
    """Doi chieu tren cac tep co o ca hai ban: nhan cuoi, quyet dinh K1, lech diem dau ca tep."""
    cpu = {r["id"]: r for r in rows_cpu}
    chung = [(r, cpu[r["id"]]) for r in rows_gpu if r["id"] in cpu]
    lech_nhan = [(g["id"], c["got"], g["got"]) for g, c in chung if g["got"] != c["got"]]
    lech_k1 = [(g["id"], c.get("k1"), g.get("k1")) for g, c in chung if g.get("k1") != c.get("k1")]
    d = [abs(g["head"][k] - c["head"][k]) for g, c in chung if g.get("head") and c.get("head") for k in g["head"] if k in c["head"]]
    fa = lambda rs: sum(r["got"] in ("02", "03") for r in rs)      # noqa: E731
    return {"n_chung": len(chung), "lech_nhan": lech_nhan, "lech_k1": lech_k1, "lech_dau_tb": sum(d) / len(d) if d else None, "lech_dau_max": max(d) if d else None,
            "vu_oan_cpu": fa([c for _, c in chung]), "vu_oan_gpu": fa([g for g, _ in chung])}


def selftest() -> None:
    import torch
    assert to_cpu((torch.ones(2, dtype=torch.float16), [torch.zeros(1, dtype=torch.long)]))[0].dtype == torch.float32
    assert to_cpu({"a": 1}) == {"a": 1} and to_dev("x") == "x"
    cache = {"k": ("proc", "MODEL", "ids")}
    calls = []

    class Mod:
        @staticmethod
        def nap():
            calls.append(1)
            return cache["k"]

    global OnGpu
    real, OnGpu = OnGpu, type("Fake", (), {"__init__": lambda self, m, move=True: setattr(self, "m", m)})
    try:
        boc_bo_nap(Mod, "nap", cache, "k", 1)
        a, b = Mod.nap(), Mod.nap()
        assert a[0] == "proc" and isinstance(a[1], OnGpu) and a[1].m == "MODEL" and a[1] is b[1] and a[2] == "ids"
    finally:
        OnGpu = real
    g = [{"id": "a", "got": "01", "k1": "nhan", "head": {"nen": 0.5}}, {"id": "b", "got": "02", "k1": "nhan", "head": {"nen": 0.9}}, {"id": "x", "got": "01"}]
    c = [{"id": "a", "got": "01", "k1": "nhan", "head": {"nen": 0.4}}, {"id": "b", "got": "01", "k1": "canh_bao", "head": {"nen": 0.9}}]
    s = so_sanh(g, c)
    assert s["n_chung"] == 2 and s["lech_nhan"] == [("b", "01", "02")] and len(s["lech_k1"]) == 1 and abs(s["lech_dau_max"] - 0.1) < 1e-9
    assert (s["vu_oan_cpu"], s["vu_oan_gpu"]) == (0, 1)
    print("selftest dat")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("chay", "so", "selftest"))
    ap.add_argument("--tag", default="_p2_lanh_gpu")
    ap.add_argument("--tag-cpu", default="_p2_lanh")
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        selftest()
    elif a.cmd == "chay":
        return chay(a.tag, extra)
    else:
        s = so_sanh(SS.doc_dong(SS.duong_json(a.tag))[1], SS.doc_dong(SS.duong_json(a.tag_cpu))[1])
        sys.stdout.reconfigure(encoding="utf-8")
        print(json.dumps({**s, "lech_nhan": s["lech_nhan"][:30], "lech_k1": s["lech_k1"][:30], "so_lech_nhan": len(s["lech_nhan"]), "so_lech_k1": len(s["lech_k1"])},
                         ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
