# h17 tham do 2 (numpy, khong mo hinh): dau vet "bat lien tuc bang rong tai seam" (H0 cua P4) co con khong
# theo cong thuc cat cua bo ngoai, tren natvi (16 kHz) va VietMed (8 kHz -> 16 kHz). Doi chung: cung vi tri tren tep that.
import importlib.util, io, json, os, sys
import numpy as np, librosa, pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

K = "/data/work/longvnm/local/VoiceAudit_longvnm"
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, OUT)
import tham_do as T                                     # dung lai ham xoa() (tho / ky); import khong nap mo hinh
SR = 16000
F = np.fft.rfftfreq(320, 1 / SR)
BANDS = {"300-3400": (F >= 300) & (F < 3400), ">3400": F >= 3400}


def jump(y, s):
    """|Δ log nang luong dai| giua 10 ms ngay truoc va ngay sau mau s (cua so Hann 20 ms tam s-80 / s+80)."""
    w = np.hanning(320)
    a = np.abs(np.fft.rfft(y[s - 240:s + 80] * w)) ** 2; b = np.abs(np.fft.rfft(y[s - 80:s + 240] * w)) ** 2
    return {k: abs(np.log(a[m].sum() + 1e-10) - np.log(b[m].sum() + 1e-10)) for k, m in BANDS.items()}


def main():
    T.rng = np.random.default_rng(170)
    src = []
    m = json.load(open(K + "/data_labels/v6/natvi/manifest.json"))
    re = [e for e in m if e["kind"] == "nguyen_ban" and e["cfg"] == "goc" and e["meta"]["source"] != "vss"]
    for e in [re[k] for k in T.rng.permutation(len(re))[:150]]:
        y = T.tk.doc_wav(os.path.normpath(os.path.join(T.tk.V4, e["wav"])))
        if len(y) > 3 * SR:
            src.append(("natvi", y))
    vm = pq.read_table(K + "/data/real_pilot/vietmed/data/dev-00000-of-00001.parquet").to_pylist()
    for r in [vm[k] for k in T.rng.permutation(len(vm))[:150]]:
        import soundfile as sf
        y, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
        src.append(("vietmed", librosa.resample(y, orig_sr=sr, target_sr=SR)))
    res = {}
    for bo, y in src:
        for kieu in ("tho", "ky"):
            ye, t = T.xoa(y, kieu)
            if ye is None:
                continue
            s = int(round(t * SR))
            if s + 240 > len(ye) or s + 240 > len(y):
                continue
            je, j0 = jump(ye, s), jump(y, s)
            for b in BANDS:
                res.setdefault((bo, kieu, b), []).append((je[b], j0[b]))
    out = {}
    for (bo, kieu, b), v in sorted(res.items()):
        v = np.array(v); auc = roc_auc_score(np.r_[np.ones(len(v)), np.zeros(len(v))], np.r_[v[:, 0], v[:, 1]])
        out[f"{bo}|{kieu}|{b}"] = {"n": len(v), "auc": round(float(auc), 3), "med_sua": round(float(np.median(v[:, 0])), 2), "med_that": round(float(np.median(v[:, 1])), 2)}
        print(bo, kieu, b, out[f"{bo}|{kieu}|{b}"])
    json.dump(out, open(os.path.join(OUT, "ket_qua_numpy.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
