import sys, os, numpy as np, soundfile as sf
sys.path.insert(0, "/data/work/longvnm/local/VoiceAudit_longvnm")
from experts.P4 import common as C
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import stft
L = [("xoa_vi", "v6nat_nen_cuc_bo_ky_0021", 2.82), ("xoa_vi", "v6nat_nguyen_ban_0126", 6.06), ("xoa_vi", "v6nat_nguyen_ban_0412", 6.30), ("xoa_vi", "v6nat_nguyen_ban_0339", 1.38), ("xoa_vi", "v6nat_nguyen_ban_vsasv_0045", 1.00),
     ("ghep_vi", "v6nat_nguyen_ban_0114", 8.42), ("ghep_vi", "v6nat_nen_cuc_bo_ky_0097", 6.08), ("ghep_vi", "v6nat_nguyen_ban_0229", 13.48), ("ghep_vi", "v6nat_nguyen_ban_0141", 0.86), ("ghep_vi", "v6nat_nguyen_ban_0064", 10.66),
     ("xoa_en", "v6naten_nguyen_ban_0538", 0.70), ("xoa_en", "v6naten_nguyen_ban_0423", 1.56), ("xoa_en", "v6naten_nguyen_ban_0268", 2.82)]
items = C.items_nat(); out = sys.argv[1]
for col, i, t in L:
    x, sr = sf.read(items[i]["wav"]); x = x if x.ndim == 1 else x.mean(1)
    a, b = max(0, int((t - 1.0) * sr)), min(len(x), int((t + 1.0) * sr)); y = x[a:b]; tt = np.arange(len(y)) / sr + a / sr
    f, ts, Z = stft(y, sr, nperseg=256, noverlap=224, nfft=512); S = 20 * np.log10(np.abs(Z) + 1e-6)
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), gridspec_kw=dict(height_ratios=[1, 2.2, 1]))
    ax[0].plot(tt, y, lw=.4); ax[0].axvline(t, c="r", lw=.8); ax[0].set_xlim(tt[0], tt[-1]); ax[0].set_title(f"{col} {i} dinh {t:.2f}s sr {sr} kind {items[i]['kind']}")
    ax[1].imshow(S, origin="lower", aspect="auto", extent=[tt[0], tt[-1], 0, sr / 2], vmin=S.max() - 80, vmax=S.max(), cmap="magma"); ax[1].axvline(t, c="c", lw=.6, ls=":")
    z0, z1 = max(0, int((t - .12) * sr) - a), min(len(y), int((t + .12) * sr) - a)
    ax[2].plot(tt[z0:z1], y[z0:z1], lw=.7); ax[2].axvline(t, c="r", lw=.8); ax[2].set_xlim(tt[z0], tt[z1 - 1]); ax[2].set_title("song +-120 ms")
    plt.tight_layout(); plt.savefig(os.path.join(out, f"{col}_{i}.png"), dpi=70); plt.close()
    print(col, i, t, sr, len(x) / sr)
