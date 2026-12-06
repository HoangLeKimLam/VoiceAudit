# -*- coding: utf-8 -*-
"""Ứng viên K1 ngày 30/11 (NHAT_KY 2.53) và bộ chạy quét nhiều cấu hình trong MỘT tiến trình.
Phần mô hình nặng không đổi giữa các cấu hình (ASR, AST, resemblyzer, whisper, seg) được nhớ đệm theo băm của tín hiệu,
nên mọi cấu hình trong một lượt quét dùng CÙNG đầu ra mô hình (so công bằng; sản phẩm không tất định giữa các tiến trình).
Không sửa vaudit/*. Mỗi ứng viên vá hàm của k1 / k1x / events rồi gỡ.

Tên ứng viên (ghép bằng «+», như ung_vien_k1 / chay_uv):
  M12b_<gap>_<edge>_<win>  hàng 12: gap = z (chuỗi số 0 như cũ) | r85 (bao RMS 10 ms < −85 dBFS); mép tụt / tăng ≥ edge dB trong ≤ win ms
  SIL<v>_<thr>              hàng 15: Silero VAD; v = a (thay) | b (Silero ∩ năng lượng) | c (max với số cũ); thr = ngưỡng xác suất
  SPK<emb>_<t>              hàng 19: đoạn một-người từ pyannote seg 3.0 → nhúng (wes = WeSpeaker ResNet34-LM ONNX | ecapa) → AHC cosine t
  OVa_<thr>_<mind>          hàng 20: seg 3.0, khung chồng khi P(lớp 4–6) > thr, bỏ đoạn chồng ngắn hơn mind giây
  OVsf                      hàng 20: Sortformer 4spk-v2 (NeMo), khung có ≥ 2 người (p > 0,5)
  L16<m|d>_<t>              hàng 16: EfficientAT mn10_as + hồi quy logistic (loai16_efat.py); m: P(hát + nhạc) > t; d: thêm «đọc / phát thanh»

  python experts/P1/coverage/uv_3011.py quet p1set|t1 <uv1,uv2,...>          T1.x P1 / T1.x nhóm, ONLY như cham_chung → k1_axes_q3011<thuoc>_<uv>
  python experts/P1/coverage/uv_3011.py quet that <uv1,...>                    p1_tunhien_v1 dev → q3011_that_<uv>.jsonl
  python experts/P1/coverage/uv_3011.py quet bo:<bộ> <uv1,...>                 p1_nguoi_v1 | p1_noichong_v2 | p1_loai_v1 | p1_k1bosung_v1 → q3011_<bộ>_<uv>.jsonl/.md
  python experts/P1/coverage/uv_3011.py chon19 <wes|ecapa>                     quét t trên p1_nguoi_v1 (bộ chọn của hàng 19) → q3011_chon19_<emb>.json
  python experts/P1/coverage/uv_3011.py selftest
GPU: đặt K1_GPU=1 (k1_gpu.bat, TF32 tắt). Mô hình phụ: P1_MODELS (mặc định <ROOT>/.tmp_research/models).
"""
from __future__ import annotations

import collections
import copy
import functools
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chay_uv  # noqa: E402,F401  (đăng ký S1b / V4b / B4 / k1moi vào ung_vien_k1.ap)
import cham_chung as CC  # noqa: E402
import ung_vien_k1 as U  # noqa: E402

ROOT, V6, RES = CC.ROOT, CC.V6, CC.RES
MODELS = os.environ.get("P1_MODELS", os.path.join(ROOT, ".tmp_research", "models"))
DEV = "cuda" if os.environ.get("K1_GPU") == "1" else "cpu"
_AP = U.ap
_MEMO: dict = {}
SEG_HOP, SEG_N, SEG_W = 270, 589, 10 * 16000          # pyannote seg 3.0: 589 khung / 10 s, bước 270 mẫu
SPK_MIN_S, SPK_MIN_FRAC, SPK_OV_LB = 1.0, 0.10, 0.10   # đoạn ≥ 1 s mới nhúng; cụm ≥ max(1 s, 10 % thời lượng); chồng > 10 % → ≥ 2 người
BO = ("p1_nguoi_v1", "p1_noichong_v2", "p1_loai_v1", "p1_k1bosung_v1")


# ------------------------------------------------------------------ nhớ đệm
def _khoa(*xs) -> str:
    h = hashlib.blake2b(digest_size=16)
    for x in xs:
        a = np.ascontiguousarray(x)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _nho(ten: str, fn, n_arr: int = 1):
    @functools.wraps(fn)                                  # giữ __name__: analyse_channel so tên asr_speech_mask
    def f(*a, **kw):
        k = (ten, _khoa(*a[:n_arr]), repr(a[n_arr:]), repr(sorted(kw.items())))
        if k not in _MEMO:
            _MEMO[k] = fn(*a, **kw)
        return copy.deepcopy(_MEMO[k])
    f.goc_chua_nho = fn
    return f


def _nho_speakers(k1):
    """count_speakers ghi .last lên HÀM TOÀN CỤC (có thể là ứng viên đang vá) → lưu và trả lại .last cùng kết quả."""
    goc = k1.count_speakers

    @functools.wraps(goc)
    def count_speakers(y, mask, win=0.03):
        k = ("spk", _khoa(y, mask), win)
        if k not in _MEMO:
            r = goc(y, mask, win)
            _MEMO[k] = (r, copy.deepcopy(getattr(k1.count_speakers, "last", None)))
        r, last = _MEMO[k]
        k1.count_speakers.last = count_speakers.last = copy.deepcopy(last)
        return r
    count_speakers.enc = getattr(goc, "enc", None)
    return count_speakers


def bat_nho() -> None:
    """Một lần mỗi tiến trình, SAU k1_gpu.bat và TRƯỚC mọi ứng viên."""
    from vaudit import events, k1, k1x
    if getattr(k1.asr_speech_mask, "goc_chua_nho", None):
        return
    k1.asr_speech_mask = _nho("asr", k1.asr_speech_mask)
    k1.ast_speech_frames = _nho("ast", k1.ast_speech_frames)
    k1.count_speakers = _nho_speakers(k1)
    events.assess = _nho("ev", events.assess)
    k1x.language_probs = _nho("lid", k1x.language_probs)
    k1x.overlap_share = _nho("ov", k1x.overlap_share)


# ------------------------------------------------------------------ hàng 12: M12b
def _rms_db(y, SR: int) -> tuple:
    """Bao RMS 10 ms, bước 5 ms (dBFS), tính bằng tổng tích luỹ (không tạo ma trận cửa sổ)."""
    nw, nh = int(0.01 * SR), int(0.005 * SR)
    y = np.asarray(y, np.float64)
    k = (len(y) - nw) // nh + 1
    if k < 4:
        return np.zeros(0), nw, nh
    c = np.r_[0.0, np.cumsum(y * y)]
    s = np.arange(k) * nh
    return 10 * np.log10(np.maximum((c[s + nw] - c[s]) / nw, 1e-12)), nw, nh


def _chay(z: np.ndarray) -> list:
    d = np.diff(np.r_[0, z.astype(np.int8), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


MEP_SAN_DB = -90.0                                        # mức nền tham chiếu khi đo mép: dưới −90 dBFS coi như −90


def drop_m12b(k1, gap: str, edge: float, win_ms: float, goc):
    def dropouts(y, sp, lossy, win=0.03):
        SR, fn = k1.SR, int(win * k1.SR)
        rms, nw, nh = _rms_db(y, SR)
        if not len(rms):
            return []
        if gap == "z":
            runs = [(int(a * SR), int(b * SR)) for a, b in goc(y, sp, lossy, win)]
        else:
            runs = []
            for i0, i1 in _chay(rms < -float(gap[1:])):
                a, b = i0 * nh, (i1 - 1) * nh + nw
                if b - a > 0.1 * SR and 0.3 * SR < a and b < len(y) - 0.3 * SR and sp[:a // fn].any() and sp[b // fn + 1:].any():
                    runs.append((a, b))
        w = int(win_ms / 1000 * SR)
        out = []
        for a, b in runs:
            g = max(float(np.median(rms[a // nh:max(a // nh + 1, (b - nw) // nh + 1)])), MEP_SAN_DB)
            tr = rms[max(0, (a - w - nw) // nh):max(1, (a - nw) // nh + 1)]
            sau = rms[b // nh:(b + w) // nh + 1]
            if len(tr) and len(sau) and tr.max() - g >= edge and sau.max() - g >= edge:
                out.append((round(a / SR, 2), round(b / SR, 2)))
        return out
    return dropouts


# ------------------------------------------------------------------ hàng 15: Silero VAD
def _silero():
    if "silero" not in _MEMO:
        from silero_vad import load_silero_vad
        _MEMO["silero"] = load_silero_vad()
    return _MEMO["silero"]


def silero_khung(y, n: int, win: float = 0.03) -> np.ndarray:
    """Xác suất lời nói Silero (khối 512 mẫu = 32 ms) trải ra n khung 30 ms. Nhớ đệm theo tín hiệu."""
    k = ("silero_p", _khoa(y))
    if k not in _MEMO:
        import torch
        m = _silero()
        m.reset_states()
        x = torch.from_numpy(np.asarray(y, np.float32))
        with torch.no_grad():
            _MEMO[k] = m.audio_forward(x, sr=16000).numpy().ravel()
    p = _MEMO[k]
    if not len(p):
        return np.zeros(n)
    return p[np.clip(((np.arange(n) + 0.5) * win / 0.032).astype(int), 0, len(p) - 1)]


def analyse_sil(k1, v: str, thr: float, goc):
    def analyse_channel(y, dur, *a, **kw):
        m, w, r = goc(y, dur, *a, **kw)
        db = k1.frame_db(y)
        s = silero_khung(y, len(db)) > thr
        if v == "b":
            e = k1.speech_mask(db)[0]
            s[:len(e)] &= e[:len(s)]
        sec = float(s.sum() * 0.03)
        if v == "c":
            sec = max(sec, m.get("tieng_noi_s", 0.0))
        m["tieng_noi_s"], m["tieng_noi_do"] = round(sec, 1), f"Silero ({v}, p > {thr})"
        return m, w, r
    return analyse_channel


# ------------------------------------------------------------------ seg 3.0 dùng chung (hàng 19, 20)
def seg_logits(y) -> np.ndarray:
    """Đầu ra powerset 7 lớp của pyannote seg 3.0 cho từng cửa sổ 10 s không chồng → (số cửa sổ, 589, 7). Nhớ đệm."""
    k = ("seg", _khoa(y))
    if k not in _MEMO:
        from vaudit import k1x
        sess = k1x._seg()
        n = len(y)
        x = np.pad(np.asarray(y, np.float32), (0, (-n) % SEG_W)).reshape(-1, 1, SEG_W)
        _MEMO[k] = np.concatenate([sess.run(None, {sess.get_inputs()[0].name: x[i:i + 4]})[0] for i in range(0, len(x), 4)])
    return _MEMO[k]


def _softmax(L: np.ndarray) -> np.ndarray:
    e = np.exp(L - L.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def _bo_ngan(z: np.ndarray, min_khung: int) -> np.ndarray:
    z = z.copy()
    for a, b in _chay(z):
        if b - a < min_khung:
            z[a:b] = False
    return z


def overlap_ova(thr: float, mind: float):
    def overlap_share(y):
        n = len(y)
        p = _softmax(seg_logits(y)).reshape(-1, 7)
        if n % SEG_W:
            p = p[:int(n / SEG_W * SEG_N) + 1]
        speech = p[:, 0] < 0.5
        ov = _bo_ngan(p[:, 4:].sum(1) > thr, int(round(mind * 16000 / SEG_HOP)))
        return {"noi_chong": float(ov.sum() / max(1, speech.sum())), "khung_noi": int(speech.sum())}
    return overlap_share


def _sortformer():
    if "sf" not in _MEMO:
        from nemo.collections.asr.models import SortformerEncLabelModel
        src = os.environ.get("SORTFORMER", "nvidia/diar_streaming_sortformer_4spk-v2")    # tệp .nemo tải sẵn (notebook ô 4) → offline
        m = SortformerEncLabelModel.restore_from(src, map_location=DEV) if src.endswith(".nemo") else SortformerEncLabelModel.from_pretrained(src)
        _MEMO["sf"] = m.to(DEV).eval()
    return _MEMO["sf"]


def overlap_sf():
    import soundfile as sf

    def overlap_share(y):
        k = ("sf_p", _khoa(y))
        if k not in _MEMO:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "x.wav")
                sf.write(p, np.asarray(y, np.float32), 16000)
                out = _sortformer().diarize(audio=[p], batch_size=1, include_tensor_outputs=True)
            pr = out[1][0] if isinstance(out, tuple) else out[0]
            pr = np.asarray(pr.detach().cpu() if hasattr(pr, "detach") else pr, np.float32).squeeze()
            if pr.ndim != 2 or pr.shape[-1] != 4:
                raise ValueError(f"Sortformer: đầu ra không phải (T, 4): {pr.shape}")
            _MEMO[k] = pr
        act = (_MEMO[k] > 0.5).sum(1)
        return {"noi_chong": float((act >= 2).sum() / max(1, (act >= 1).sum())), "khung_noi": int((act >= 1).sum())}
    return overlap_share


# ------------------------------------------------------------------ hàng 19: đếm người theo đoạn một-người
class _Wes:
    """WeSpeaker ResNet34-LM bản ONNX (CC BY 4.0): fbank Kaldi 80 chiều, trừ trung bình, tín hiệu nhân 2^15 (quy ước WeSpeaker)."""

    def __init__(self):
        import glob

        import onnxruntime as ort
        f = sorted(glob.glob(os.path.join(MODELS, "wespeaker-voxceleb-resnet34-LM", "*.onnx")))
        if not f:
            raise FileNotFoundError(f"chưa có ONNX WeSpeaker trong {MODELS}/wespeaker-voxceleb-resnet34-LM")
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.s = ort.InferenceSession(f[0], so, providers=["CPUExecutionProvider"])

    def embed_utterance(self, y):
        import torch
        import torchaudio.compliance.kaldi as kaldi
        x = torch.from_numpy(np.asarray(y, np.float32))[None] * 32768
        fb = kaldi.fbank(x, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0.0, sample_frequency=16000, window_type="hamming")
        fb = (fb - fb.mean(0)).numpy()[None]
        return self.s.run(None, {self.s.get_inputs()[0].name: fb})[0][0]


def _nhung(emb: str):
    k = ("enc", emb)
    if k not in _MEMO:
        _MEMO[k] = _Wes() if emb == "wes" else U._Ecapa(DEV)
    return _MEMO[k]


def doan_mot_nguoi(k1, y, mask, emb: str, win: float = 0.03) -> tuple:
    """[(vector, giây)] cho từng (cửa sổ 10 s, người cục bộ) có ≥ 1 s chỉ-một-người (∩ mặt nạ lời của K1, bỏ khung nhiều số 0); kèm tỉ lệ chồng."""
    k = ("spk_seg", emb, _khoa(y, mask))
    if k in _MEMO:
        return _MEMO[k]
    y = np.asarray(y, np.float32)
    cls = seg_logits(y).argmax(-1)                               # (cửa sổ, 589)
    fn, mask = int(win * k1.SR), np.asarray(mask, bool)
    out, nz = [], 0
    for c in range(cls.shape[0]):
        st = c * SEG_W + np.arange(SEG_N) * SEG_HOP              # mẫu đầu của từng khung
        ok = (st + SEG_HOP <= len(y))
        ok &= mask[np.clip(st // fn, 0, len(mask) - 1)] if len(mask) else False
        for s in (1, 2, 3):
            fr = np.where((cls[c] == s) & ok)[0]
            seg = [y[st[i]:st[i] + SEG_HOP] for i in fr]
            seg = [g for g in seg if np.mean(np.abs(g) < 3e-5) < 0.5]
            nz += len(fr) - len(seg)
            if len(seg) * SEG_HOP >= SPK_MIN_S * k1.SR:
                out.append((_nhung(emb).embed_utterance(np.concatenate(seg)), len(seg) * SEG_HOP / k1.SR))
    tot = cls.ravel()[:int(len(y) / SEG_HOP) + 1]
    ov = float((tot >= 4).sum() / max(1, (tot > 0).sum()))
    _MEMO[k] = (out, ov, nz)
    return _MEMO[k]


def dem_theo_doan(out: list, ov: float, t: float) -> int:
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(out) < 2:
        n = 1
    else:
        E, d = np.array([e for e, _ in out]), np.array([s for _, s in out])
        lab = fcluster(linkage(E, method="average", metric="cosine"), t=t, criterion="distance")
        n = sum(d[lab == c].sum() >= max(SPK_MIN_S, SPK_MIN_FRAC * d.sum()) for c in set(lab))
    return max(1, n, 2 if ov > SPK_OV_LB else 1)


def speakers_seg(k1, emb: str, t: float):
    def count_speakers(y, mask, win=0.03):
        out, ov, nz = doan_mot_nguoi(k1, y, mask, emb, win)
        count_speakers.last = k1.count_speakers.last = {"cua_so": len(out) + (nz > 0), "bo_vi_so_0": int(nz > 0), "noi_chong": round(ov, 3)}
        return dem_theo_doan(out, ov, t)
    return count_speakers


# ------------------------------------------------------------------ hàng 16
def events_l16(nhom: str, t: float, goc):
    import loai16_efat as L
    from vaudit.k1 import reason
    lop = ("hat", "nhac") + (("doc",) if nhom == "d" else ())

    def assess(y):
        M, W, R = goc(y)
        p = L.xac_suat(y)
        s = float(sum(p[c] for c in lop))
        M = {**M, "loai16": {c: round(v, 3) for c, v in p.items()}}
        if s > t and not R:
            R = R + [reason("khong_phai_loi_noi", f"EfficientAT: P({' + '.join(lop)}) = {s:.2f}")]
        return M, W, R
    return assess


# ------------------------------------------------------------------ đăng ký vào ung_vien_k1.ap
def _mot(p: str, k1, k1x, events):
    """Vá MỘT phần tên mới; trả hàm gỡ, hoặc None nếu không phải tên mới."""
    if p.startswith("M12b_"):
        _, gap, e, w = p.split("_")
        cu = k1.dropouts
        k1.dropouts = drop_m12b(k1, gap, float(e), float(w), cu)
        return lambda: setattr(k1, "dropouts", cu)
    if p.startswith("SIL"):
        v, thr = p[3], float(p.split("_")[1])
        cu = k1.analyse_channel
        k1.analyse_channel = analyse_sil(k1, v, thr, cu)
        return lambda: setattr(k1, "analyse_channel", cu)
    if p.startswith("SPK"):
        emb, t = p[3:].split("_")
        cu = k1.count_speakers
        k1.count_speakers = speakers_seg(k1, emb, float(t))
        return lambda: setattr(k1, "count_speakers", cu)
    if p.startswith("OVa_") or p == "OVsf":
        cu = k1x.overlap_share
        k1x.overlap_share = overlap_sf() if p == "OVsf" else overlap_ova(*map(float, p.split("_")[1:]))
        return lambda: setattr(k1x, "overlap_share", cu)
    if p.startswith("L16"):
        import loai16_efat as L                               # nạp ngay: lỗi trong events.assess bị analyse_channel nuốt im lặng
        L.xac_suat(np.zeros(3 * 16000, np.float32))
        cu = events.assess
        events.assess = events_l16(p[3], float(p.split("_")[1]), cu)
        return lambda: setattr(events, "assess", cu)
    return None


def ap(ten: str, k1, dev: str = "cpu"):
    from vaudit import events, k1x
    bat_nho()
    go, cu = [], []
    for p in ten.split("+"):
        g = _mot(p, k1, k1x, events)
        (go if g else cu).append(g or p)
    go1 = _AP("+".join(cu) or "goc", k1, dev)

    def go_het():                                         # gỡ ngược thứ tự vá: phần cũ (vá sau) trước
        go1()
        for g in reversed(go):
            g()
    return go_het


U.ap = ap


# ------------------------------------------------------------------ chạy
def _chuan_bi():
    from vaudit import k1
    if os.environ.get("K1_GPU") == "1":
        import k1_gpu
        k1_gpu.bat(threads=int(os.environ.get("K1_THREADS", "4")))
    bat_nho()
    return k1


def cham_bo(c: dict, r: dict) -> bool | None:
    """Đúng / sai theo hàng của ca; None = ca biên. Hàng nguoi: 1 → nhận không cảnh báo; 2–4 → cảnh báo; ≥ 5 → 04 «quá 4 người»."""
    from vaudit.k1 import REASON, WARN
    import bo_sung_hang as B
    if c["ca_bien"]:
        return None
    if c["hang"] == "loai" and c["mong_doi"] == "accept":       # B.cham bỏ qua mong_doi ở hàng loai (p1_loai_v1 có 55 ca đối chứng nhận)
        return not B.cham(c, r)
    if c["hang"] != "nguoi":
        return B.cham(c, r)
    nn = any(w.startswith(WARN["nhieu_nguoi"]) for w in r.get("warnings", []))
    q4 = r.get("decision") == "04" and any(REASON["qua_4_nguoi"] in x for x in r.get("reasons", []))
    return {"accept": r.get("decision") != "04" and not nn, "canh_bao": r.get("decision") != "04" and nn, "04": q4}[c["mong_doi"]]


def _doc_jl(path: str) -> dict:
    """{file: dòng} của jsonl ghi nối tiếp; bỏ dòng hỏng (phiên bị ngắt giữa lúc ghi) để chạy lại được."""
    out = {}
    if os.path.exists(path):
        for x in open(path, encoding="utf-8"):
            try:
                d = json.loads(x)
                out[d["file"]] = d
            except (json.JSONDecodeError, KeyError):
                print("bỏ dòng hỏng:", x[:80], flush=True)
    return out


def _loi(kenh: dict) -> str | None:
    """Lỗi mô hình mà K1 nuốt (AST sự kiện / AST lời nói): ghi ra để không tính nhầm thành kết quả."""
    return kenh.get("su_kien_am_loi") or kenh.get("tieng_noi_ast_loi") or kenh.get("efat_loi")


def chay_bo(bo: str, uv: str, k1) -> str:
    """Chạy một bộ phụ (extended=True như bo_sung_hang.run) → jsonl nối tiếp + bảng k/n (Wilson) theo ca × ngôn ngữ."""
    import bo_sung_hang as B
    out = os.path.join(RES, f"q3011_{bo}_{uv}.jsonl")
    d = os.path.join(V6, bo)
    cases = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    xong = set(_doc_jl(out))
    with open(out, "a", encoding="utf-8") as fh:
        for i, c in enumerate(x for x in cases if x["file"] not in xong):
            r = k1.check(os.path.join(d, c["file"]), extended=True, events=None)
            kenh = (r.get("measures", {}).get("kenh") or [{}])[0]
            fh.write(json.dumps({"file": c["file"], "decision": r["decision"], "reasons": r["reasons"], "warnings": r["warnings"],
                                 "so_nguoi_noi": kenh.get("so_nguoi_noi"), "noi_chong_pct": kenh.get("noi_chong_pct"),
                                 "loai16": kenh.get("loai16"), "loi_mo_hinh": _loi(kenh)}, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if i % 25 == 0:
                print(bo, uv, i, c["file"], r["decision"], flush=True)
    rows = _doc_jl(out)
    loi = [f for f, v in rows.items() if v.get("loi_mo_hinh")]
    if loi:
        raise RuntimeError(f"{bo} {uv}: {len(loi)} tệp có lỗi mô hình bị K1 nuốt, không tóm: {loi[:3]}")
    g = collections.defaultdict(lambda: [0, 0])
    for c in cases:
        k = cham_bo(c, rows[c["file"]])
        if k is not None:
            for lg in (c.get("lang") or ("vi" if "_vi_" in c["file"] else "en"), "cả hai"):
                g[(c["ca"], c["mong_doi"], lg)][0] += k
                g[(c["ca"], c["mong_doi"], lg)][1] += 1
    L = [f"# {bo} · {uv}", "", "| ca | đáp án | ngôn ngữ | đúng (Wilson 95 %) |", "|---|---|---|---|"]
    L += [f"| {a} | {b} | {lg} | {B.wilson(*v)} |" for (a, b, lg), v in sorted(g.items())]
    tot = [v for (a, b, lg), v in g.items() if lg == "cả hai"]
    L += ["", f"**Tổng:** {B.wilson(sum(v[0] for v in tot), sum(v[1] for v in tot))}"]
    open(out[:-6] + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


def quet(thuoc: str, uvs: list) -> None:
    k1 = _chuan_bi()
    if thuoc == "p1set":
        import k1_axes_p1 as P
        P.install()
    from v6.coverage import k1_axes as K
    hong = []
    for uv in uvs:
        tag = f"q3011{thuoc}_{uv}" if thuoc in ("p1set", "t1") else uv
        if thuoc in ("p1set", "t1") and os.path.exists(os.path.join(RES, f"k1_axes_{tag}.json")):
            print("đã có", tag, "→ bỏ qua", flush=True)
            continue
        try:
            go = U.ap(uv, k1, DEV)
        except Exception as e:  # noqa: BLE001  một ứng viên hỏng không được dừng cả lượt quét
            hong.append((uv, f"{type(e).__name__}: {e}"))
            print("LỖI vá", uv, hong[-1][1], flush=True)
            continue
        try:
            if thuoc in ("p1set", "t1"):
                K.run(only=CC.ONLY, tag=tag)
            elif thuoc == "that":
                _that(uv, k1)
            elif thuoc.startswith("bo:"):
                print(chay_bo(thuoc[3:], uv, k1), flush=True)
            else:
                raise SystemExit(f"thước lạ: {thuoc}")
            print("xong", thuoc, uv, flush=True)
        except Exception as e:  # noqa: BLE001
            hong.append((uv, f"{type(e).__name__}: {e}"))
            print("LỖI chạy", uv, hong[-1][1], flush=True)
        finally:
            go()
    if hong:
        raise SystemExit(f"{len(hong)} ứng viên lỗi: {hong}")


def _that(uv: str, k1) -> None:
    from cham_dieu_kien import fold
    d = os.path.join(V6, CC.BO_THAT)
    out = os.path.join(RES, f"q3011_that_{uv}.jsonl")
    xong = set(_doc_jl(out))
    cs = [c for c in json.load(open(os.path.join(d, "cases.json"), encoding="utf-8")) if fold(c["base"]) <= 2 and c["file"] not in xong]
    with open(out, "a", encoding="utf-8") as fh:
        for i, c in enumerate(cs):
            r = k1.check(os.path.join(d, c["file"]))
            fh.write(json.dumps({"file": c["file"], "mong_doi": c["mong_doi"], "decision": r["decision"], "reasons": r["reasons"],
                                 "warnings": r["warnings"], "loi_mo_hinh": _loi((r.get("measures", {}).get("kenh") or [{}])[0])},
                                ensure_ascii=False, default=str) + "\n")
            fh.flush()
            if i % 50 == 0:
                print(uv, i, len(cs), c["file"], r["decision"], flush=True)


def chon19(emb: str) -> None:
    """Quét t của SPK<emb> trên p1_nguoi_v1 (bộ chọn hàng 19; KHÔNG chọn trên T1.x). Một lượt K1 (ứng viên t giữa) lấy đoạn + nhúng
    vào nhớ đệm; mọi t sau đó chỉ gom cụm lại. Luật chọn (chốt trước): đúng nhiều nhất trên cả 6 ca; hoà → t lớn hơn (ít cảnh báo hơn)."""
    from vaudit.k1 import REASON
    k1 = _chuan_bi()
    d = os.path.join(V6, "p1_nguoi_v1")
    cases = json.load(open(os.path.join(d, "cases.json"), encoding="utf-8"))
    goi = []                                                     # (đoạn + nhúng, tỉ lệ chồng) của từng lần K1 gọi đếm người
    go = U.ap(f"SPK{emb}_0.5", k1, DEV)
    goc_cs = k1.count_speakers
    try:
        def ghi(y, mask, win=0.03):
            goi.append(doan_mot_nguoi(k1, y, mask, emb, win)[:2])
            return goc_cs(y, mask, win)
        ghi.last = None
        k1.count_speakers = ghi
        tep = {}
        for c in cases:
            n0 = len(goi)
            r = k1.check(os.path.join(d, c["file"]), extended=False, events=False)
            tep[c["file"]] = (r, goi[n0:])
    finally:
        k1.count_speakers = goc_cs
        go()
    kq = {}
    for t in np.round(np.arange(0.20, 0.86, 0.05), 2):
        dung = collections.Counter()
        for c in cases:
            r, gs = tep[c["file"]]
            khac = [x for x in r["reasons"] if REASON["qua_4_nguoi"] not in x]
            if khac or not gs:                                   # chặn vì lý do khác / không đếm được người → sai ở mọi t
                continue
            n = max(dem_theo_doan(o, ov, float(t)) for o, ov in gs)
            dung[c["ca"]] += {"accept": n == 1, "canh_bao": 2 <= n <= 4, "04": n > 4}[c["mong_doi"]]
        kq[float(t)] = dict(dung)
    best = max(kq, key=lambda t: (sum(kq[t].values()), t))
    out = {"emb": emb, "n": len(cases), "theo_t": kq, "chon_t": best, "luat": "đúng nhiều nhất trên p1_nguoi_v1; hoà → t lớn hơn"}
    json.dump(out, open(os.path.join(RES, f"q3011_chon19_{emb}.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))


def selftest() -> None:
    from vaudit import k1
    SR = k1.SR
    rng = np.random.default_rng(0)
    # M12b: lời giả 6 s; (1) cắt cứng 0,3 s về 0 ở giữa → giữ; (2) tắt dần 150 ms rồi 0,3 s số 0 (codec ngân) → bỏ với mép 20 dB / 20 ms
    t = np.arange(6 * SR) / SR
    y = (0.1 * rng.standard_normal(len(t)) * (np.sin(2 * np.pi * 3 * t) > -0.6)).astype(np.float64)
    sp = np.ones(len(y) // int(0.03 * SR), bool)
    a1, b1 = int(2.0 * SR), int(2.3 * SR)
    y1 = y.copy()
    y1[a1:b1] = 0
    y2 = y.copy()
    y2[a1 - int(0.15 * SR):a1] *= np.logspace(0, -4, int(0.15 * SR))
    y2[a1:b1] = 0
    f = drop_m12b(k1, "z", 20.0, 20.0, k1.dropouts)
    assert len(f(y1, sp, False)) == 1 and f(y2, sp, False) == [], (f(y1, sp, False), f(y2, sp, False))
    assert k1.dropouts(y2, sp, False) != []                      # bản cũ báo cả ca ngân (lỗi mà M12b sửa)
    g = drop_m12b(k1, "r85", 20.0, 20.0, k1.dropouts)
    y3 = y1.copy()
    y3[a1:b1] = 1e-5 * rng.standard_normal(b1 - a1)            # Opus: đoạn mất là nhiễu ~ −100 dBFS, không phải số 0
    assert k1.dropouts(y3, sp, True) == [] and len(g(y3, sp, True)) == 1, g(y3, sp, True)
    # gom cụm hàng 19: 3 người (vector trực giao) + 1 đoạn ngắn (không tính) ; chồng > 10 % → cận dưới 2
    E = np.eye(4)
    out = [(E[0], 3.0), (E[0] + 0.01, 3.0), (E[1], 3.0), (E[2], 3.0), (E[3], 0.5)]
    assert dem_theo_doan(out, 0.0, 0.5) == 3 and dem_theo_doan(out[:2], 0.2, 0.5) == 2 and dem_theo_doan([], 0.0, 0.5) == 1
    # bỏ đoạn chồng ngắn
    z = np.array([0, 1, 1, 0, 1, 1, 1, 1, 0], bool)
    assert _bo_ngan(z, 3).tolist() == [0, 0, 0, 0, 1, 1, 1, 1, 0]
    # nhớ đệm giữ tên hàm (analyse_channel cần tên asr_speech_mask) và trả bản sao
    h = _nho("x", lambda a: [a.sum()])
    v = h(np.ones(3))
    v.append(9)
    assert h(np.ones(3)) == [3.0]
    w = _nho("y", k1.frame_db)
    assert w.__name__ == "frame_db"
    # chấm bộ phụ: hàng loai có ca đối chứng «accept» (p1_loai_v1) — nhận là đúng, chặn «không phải lời nói» là sai
    lo = {"hang": "loai", "ca_bien": False}
    r04 = {"decision": "04", "reasons": ["04 · “không phải ghi âm lời nói”"], "warnings": []}
    rok = {"decision": "nhan", "reasons": [], "warnings": []}
    assert cham_bo({**lo, "mong_doi": "accept"}, rok) is True and cham_bo({**lo, "mong_doi": "accept"}, r04) is False
    assert cham_bo({**lo, "mong_doi": "04"}, r04) is True and cham_bo({**lo, "mong_doi": "04"}, rok) is False
    ng = {"hang": "nguoi", "ca_bien": False}
    assert cham_bo({**ng, "mong_doi": "canh_bao"}, {**rok, "warnings": ["nhiều người nói — ước lượng 2 giọng"]}) is True
    assert cham_bo({**ng, "mong_doi": "04"}, {"decision": "04", "reasons": ["04 · quá 4 người nói (ước lượng 6 người)"], "warnings": []}) is True
    assert cham_bo({**ng, "mong_doi": "accept"}, {**rok, "warnings": ["nhiều người nói — ước lượng 2 giọng"]}) is False
    # đăng ký: vá rồi gỡ trả lại đúng hàm (nhớ đệm bật trước, như _chuan_bi)
    bat_nho()
    cu = (k1.dropouts, k1.analyse_channel, k1.count_speakers)
    go = ap("M12b_r85_20_10+SILc_0.5+SPKwes_0.5", k1)
    assert k1.dropouts.__name__ == "dropouts" and k1.dropouts is not cu[0] and k1.analyse_channel is not cu[1]
    go()
    assert k1.dropouts is cu[0] and k1.analyse_channel is cu[1] and k1.count_speakers is cu[2]
    print("uv_3011 selftest đạt")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1:]
    if a[0] == "selftest":
        selftest()
    elif a[0] == "quet":
        quet(a[1], a[2].split(","))
    elif a[0] == "chon19":
        chon19(a[1])
    else:
        raise SystemExit(__doc__)
