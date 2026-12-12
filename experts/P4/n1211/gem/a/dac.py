# -*- coding: utf-8 -*-
"""11/12 GEM-A: dac trung moi truong / ngu dieu theo khung 20 ms cho moi id cua OOF nen (9 010 tep natvi + naten), CPU.
  mfcc (T, 13) f16  — librosa n_fft 512 / win 400 / hop 320 (= «MFCC bac thap» cua PP1; khong co cache tang som XLS-R theo khung)
  f0   (T,)    f16  — log F0 librosa.yin 60-400 Hz (phan «pitch» cua PP2)
  v    (T,)    bool — huu thanh = KHONG lang theo ham lang cua Gemini (audit_oof_p4.compute_vad_silence_flags: p85 - 22 dB, khung 20 ms)
T cat / dem theo do dai OOF. -> experts/P4/cache/n1211_gema/dac.pkl"""
import importlib.util, os, pickle, sys, time
import numpy as np
KHO = "/data/work/longvnm/local/VoiceAudit_longvnm"; sys.path.insert(0, KHO)
CD = os.path.join(KHO, "experts/P4/cache/n1211_gema")
OOF = "/data/work/longvnm/local/VA_i8du/experts/P4/oof/h6w6b2m3mulcqg_vft4v.pkl"


def khop(a, T):
    return a[:T] if len(a) >= T else np.concatenate([a, np.repeat(a[-1:], T - len(a), 0)])


def main():
    import librosa, soundfile as sf
    from experts.P4 import common as C
    sp = importlib.util.spec_from_file_location("ga", os.path.join(KHO, "experts/P4/n1211/gem/goc/audit_oof_p4.py")); GA = importlib.util.module_from_spec(sp); sp.loader.exec_module(GA)
    it = C.items_nat(); H = pickle.load(open(OOF, "rb")); out = {}; t0 = time.time()
    for k, i in enumerate(H):
        T = len(H[i]); w = it[i]["wav"]; x, sr = sf.read(w, dtype="float32"); assert sr == 16000 and x.ndim == 1, w
        m = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=13, n_fft=512, hop_length=320, win_length=400).T
        f0 = np.log(librosa.yin(x, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=320))
        v = ~GA.compute_vad_silence_flags(w)
        out[i] = {"mfcc": khop(m, T).astype(np.float16), "f0": khop(f0, T).astype(np.float16), "v": khop(v, T)}
        if k % 500 == 0:
            print(k, len(H), f"{time.time() - t0:.0f} s", flush=True)
    os.makedirs(CD, exist_ok=True); p = os.path.join(CD, "dac.pkl"); pickle.dump(out, open(p + ".tmp", "wb")); os.replace(p + ".tmp", p); print(len(out), "->", p)


if __name__ == "__main__":
    main()
