# -*- coding: utf-8 -*-
"""P2 — chay cac buoc co mo hinh mang no-ron cua chuoi cao (v6.scrape.align, v6.scrape.lid, v6.scrape.spk_cluster) tren GPU va voi bo dem
mo hinh cua may nay, CHI cho cac kenh moi (lanes/P2/cao/kenh_chon_*.tsv), KHONG sua ma chuoi cao.

Cac viec lop boc lam truoc khi goi module:
  0. Thu hep cong ve cac kenh moi (chi_kenh_moi.thu_hep): align / lid bo qua doan cua kenh cu (wav cu van con nhung khong can lam lai).
  3. spk_cluster: bo ma hoa giong noi resemblyzer chay tren GPU; ket qua ghi ra tep RIENG cua P2 (meta/p2x_spk_groups.json,
     meta/p2x_spk_emb.npz) de KHONG ghi de spk_groups.json ma bo scrapevi / scrapeen cua nhom da dung.
  1. Bo dem mo hinh: align.py / lid.py dat cung HF_HOME = D:/hf-cache (may nhom truong). O day nap huggingface_hub + transformers TRUOC voi
     HF_HOME cua san pham (v6.common.setup_env -> <kho>/.hf_cache); cac thu vien nay doc bien moi truong luc nap nen gan lai sau do vo hieu.
  2. GPU: mo hinh nhan dang loi (vaudit.asr) va Whisper cua lid.WhisperLID duoc boc bang lanh_tinh/chay_gpu.OnGpu (dau vao len GPU, dau ra ve CPU).
Ket qua so hoc lech rat nho so voi CPU (fp32 ca hai ben); nguong LID / so tu cua hosts.py khong doi.

  PYTHONPATH="$PWD/.cache/gpu_lib" bash .tmp_v6/wf/run_serial.sh .venv/Scripts/python.exe lanes/P2/cao/chay_gpu_cao.py v6.scrape.align --lang vi --budget-min 9
  ... lanes/P2/cao/chay_gpu_cao.py v6.scrape.lid --lang vi --budget-min 9"""
from __future__ import annotations

import importlib
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DUOC_CHAY = ("v6.scrape.align", "v6.scrape.lid", "v6.scrape.spk_cluster")
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "lanes", "P2", "lanh_tinh"))


def chot_bo_dem() -> str:
    """Nap thu vien HF voi bo dem cua san pham; tra duong dan bo dem dang dung."""
    from v6 import common  # noqa: F401  (setup_env khi import)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import huggingface_hub.constants as K
    import transformers  # noqa: F401
    return K.HF_HUB_CACHE


def va_gpu_cao() -> None:
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch nay khong co CUDA: dat PYTHONPATH toi .cache/gpu_lib")
    import chay_gpu as G
    from vaudit import asr
    G.boc_bo_nap(asr, "_load", asr._state, "model", None)
    from v6.scrape import lid
    init = lid.WhisperLID.__init__

    def init_gpu(self, *a, **kw):
        init(self, *a, **kw)
        self.model = G.OnGpu(self.model)

    lid.WhisperLID.__init__ = init_gpu
    va_spk()
    print(f"[chay_gpu_cao] GPU {torch.cuda.get_device_name(0)}", flush=True)


def va_spk() -> None:
    """resemblyzer len GPU; spk_cluster ghi ra tep rieng cua P2."""
    import resemblyzer
    from v6.scrape import spk_cluster as S
    from v6.scrape import util as U
    goc = resemblyzer.VoiceEncoder

    class VoiceEncoderGpu(goc):
        def __init__(self, device=None, *a, **kw):
            super().__init__("cuda", *a, **kw)

    resemblyzer.VoiceEncoder = VoiceEncoderGpu
    from v6 import common as C
    chon = S.pick_segments
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import chi_kenh_moi as M

    def chon_khong_khoa(*a, **kw):
        """gom giong tren MOI kenh co doan (cu + moi) de bat kenh trung nguoi, tru kenh tap khoa (khong duoc xu ly);
        P2_LANG=en them luat khoa tieng Anh (crc32 % 2 == 1)."""
        import zlib
        en = M.ngon_ngu() == "en"
        # khoa kenh co dang '<nguon>:<kenh>' (yt:, fosdem:, ccc:, ia:) va chinh la nguoi noi cua tep cao -> luat tieng Anh ap len CA khoa
        return {k: v for k, v in chon(*a, **kw).items()
                if C.assign_fold([k]) != 0 and not (en and zlib.crc32(k.encode("utf-8")) % 2 == 1)}

    S.pick_segments = chon_khong_khoa
    S.OUT = os.path.join(U.META, f"p2x_spk_groups{M.duoi()}.json")
    S.EMB = os.path.join(U.META, f"p2x_spk_emb{M.duoi()}.npz")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    if sys.argv[1] not in DUOC_CHAY:
        print(f"DUNG: lop boc chi chay {DUOC_CHAY}, khong chay {sys.argv[1]!r}")
        return 4
    cache = chot_bo_dem()
    if not os.path.isdir(cache):
        print(f"DUNG: khong thay bo dem mo hinh {cache}")
        return 4
    print(f"[chay_gpu_cao] bo dem mo hinh: {cache}", flush=True)
    va_gpu_cao()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import chi_kenh_moi as M
    ids = M.kenh_chon()
    khoa = M.kiem_tap_khoa(ids)
    if not ids or khoa:
        print(f"DUNG: danh sach rong hoac co kenh thuoc tap khoa: {khoa}")
        return 4
    M.thu_hep(ids)
    print(f"[chay_gpu_cao] {len(ids)} kenh duoc phep", flush=True)
    mod, sys.argv = sys.argv[1], sys.argv[1:]
    # goi main() cua module DA nap (khong dung runpy: runpy tao ban sao module ten __main__, lop WhisperLID trong do se khong mang ban va GPU)
    importlib.import_module(mod).main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
