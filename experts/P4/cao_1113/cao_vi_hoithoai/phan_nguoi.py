# -*- coding: utf-8 -*-
"""cao_vi_hoithoai: tach nguoi noi (ai noi luc nao) + do noi chong, KHONG can mo hinh gated.
Phan doan cuc bo: pyannote PyanNet (segmentation-3.0 tinh chinh CallHome, diarizers-community, MIT, khong gated) nap tay vao pyannote.audio 3.3.2;
nhung giong: speechbrain/spkrec-ecapa-voxceleb; gom cum: pipeline SpeakerDiarization cua pyannote (AgglomerativeClustering centroid).
Goi pyannote / speechbrain tu experts/P4/cao_1113/cao_vi_hoithoai/pydeps (khong cai vao .venv).
  diarize(x) -> (turns [(spk, s, e)], overlap_frames bool[], frame_s) ; selftest: python -m ... selftest"""
import os
import sys

R = "/data/work/longvnm/local/VoiceAudit_longvnm"
sys.path.insert(0, f"{R}/experts/P4/cao_1113/cao_vi_hoithoai/pydeps")
os.environ.setdefault("HF_HOME", "/data/work/longvnm/local/VoiceAudit_dl/.cache/hf")
import torchaudio  # noqa: E402

torchaudio.AudioMetaData = object                                        # ponytail: torchaudio 2.11 bo AudioMetaData; pyannote 3.3 chi dung lam chu thich kieu
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
import numpy as np  # noqa: E402
import torch  # noqa: E402
from pyannote.audio.pipelines import SpeakerDiarization  # noqa: E402  (PHAI truoc speechbrain: nguoc thu tu -> segfault)
from speechbrain.inference.speaker import EncoderClassifier  # noqa: E402

_fh = EncoderClassifier.from_hparams.__func__
def _from_hparams(cls, *a, use_auth_token=None, revision=None, run_opts=None, **k):
    """ponytail: pyannote 3.3 goi speechbrain 0.5 (use_auth_token, revision, device kieu torch.device); speechbrain 1.1 khong nhan."""
    return _fh(cls, *a, run_opts={kk: str(v) for kk, v in (run_opts or {}).items()}, **k)


EncoderClassifier.from_hparams = classmethod(_from_hparams)

SEG = os.environ.get("SEG_MODEL", "diarizers-community/speaker-segmentation-fine-tuned-callhome-jpn")
PARAMS = {"segmentation": {"min_duration_off": 0.0},
          "clustering": {"method": "centroid", "min_cluster_size": 12, "threshold": float(os.environ.get("CLU_THR", "0.70"))}}
_P = {}


def seg_model(name: str = SEG):
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    from pyannote.audio.models.segmentation import PyanNet
    m = PyanNet(sincnet={"stride": 10}, lstm={"hidden_size": 128, "num_layers": 4, "bidirectional": True, "monolithic": True, "dropout": 0.0},
                linear={"hidden_size": 128, "num_layers": 2})
    m.specifications = Specifications(problem=Problem.MONO_LABEL_CLASSIFICATION, resolution=Resolution.FRAME, duration=10.0, warm_up=(0.0, 0.0),
                                      classes=["speaker#1", "speaker#2", "speaker#3"], powerset_max_classes=2, permutation_invariant=True)
    m.build()
    sd = {k[6:]: v for k, v in load_file(hf_hub_download(name, "model.safetensors")).items()}
    m.load_state_dict(sd, strict=True)
    return m.eval()


def pipeline(device: str):
    if device not in _P:
        p = SpeakerDiarization(segmentation=seg_model(), embedding="speechbrain/spkrec-ecapa-voxceleb", clustering="AgglomerativeClustering",
                               embedding_exclude_overlap=True, segmentation_batch_size=8, embedding_batch_size=8)   # 13/11: lo 32/32 giu 8,7 GB VRAM
        p.instantiate(PARAMS)
        _P[device] = p.to(torch.device(device))
    return _P[device]


def diarize(x: np.ndarray, sr: int = 16000, device: str = "cpu", min_spk: int = 1, max_spk: int = 4, step: float = 0.02):
    """-> turns [(spk, start, end)] (moi luot = mot doan lien cua mot nguoi, pyannote Annotation), so khung noi chong / khung co tieng, step."""
    ann = pipeline(device)({"waveform": torch.from_numpy(x[None].astype(np.float32)), "sample_rate": sr}, min_speakers=min_spk, max_speakers=max_spk)
    turns = [(str(lb), round(s.start, 3), round(s.end, 3)) for s, _, lb in ann.itertracks(yield_label=True)]
    return turns, do_chong(turns, len(x) / sr, step)


def do_chong(turns, dur: float, step: float = 0.02):
    """(so khung >= 2 nguoi, so khung >= 1 nguoi) tren luoi step (ham thuan)."""
    n = int(dur / step) + 1
    act = {}
    for spk, s, e in turns:
        a = act.setdefault(spk, np.zeros(n, bool))
        a[int(s / step):int(e / step)] = True
    tot = np.sum(list(act.values()), axis=0) if act else np.zeros(n)
    return int((tot >= 2).sum()), int((tot >= 1).sum())


def selftest():
    o, s = do_chong([("A", 0, 1.0), ("B", 0.5, 2.0)], 3.0)
    assert (o, s) == (25, 100), (o, s)
    print("phan_nguoi selftest dat")


if __name__ == "__main__":
    selftest()
