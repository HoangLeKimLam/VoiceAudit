# Thăm dò h10: độ bất ngờ theo đúng đầu tiền huấn luyện wav2vec2 (contrastive + quantizer) của XLS-R 300M.
# Mỗi cửa 4 s quanh một điểm: 2 lượt che khối 10 khung xen kẽ (≈ 50 % che, như tiền huấn luyện) → mỗi khung có
#   s_t = -log softmax_j cos(c_t, q_j)/0.1 (j = mọi khung cửa, bỏ j có q_j == q_t như neg_is_pos của HF), và cos(c_t, q_t).
import sys, json, time, numpy as np, soundfile as sf, torch
from transformers import Wav2Vec2ForPreTraining
torch.set_num_threads(2)
M = Wav2Vec2ForPreTraining.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else "facebook/wav2vec2-xls-r-300m").eval()
TEMP, BLK = M.config.contrastive_logits_temperature, 10


@torch.no_grad()
def curve(x):
    """x: wav 16 kHz float → (T,) surprisal, (T,) cos dương."""
    x = (x - x.mean()) / (x.std() + 1e-7)                         # chuẩn hoá như feature extractor
    xt = torch.tensor(x, dtype=torch.float32)[None]
    T = M.wav2vec2._get_feat_extract_output_lengths(torch.tensor(len(x))).item()
    s, c = np.zeros(T), np.zeros(T)
    for off in (0, BLK):
        m = ((np.arange(T) // BLK) % 2 == (off // BLK))
        o = M(xt, mask_time_indices=torch.tensor(m)[None])
        P = torch.nn.functional.normalize(o.projected_states[0], dim=-1)
        Q = torch.nn.functional.normalize(o.projected_quantized_states[0], dim=-1)
        lg = P @ Q.T / TEMP                                         # (T, T)
        same = (Q @ Q.T) > 1 - 1e-6
        idx = np.where(m)[0]
        for t in idx:
            l = lg[t].clone(); l[same[t]] = -1e9; l[t] = lg[t, t]
            s[t] = (torch.logsumexp(l, 0) - l[t]).item()
            c[t] = lg[t, t].item() * TEMP
    return s, c


if __name__ == "__main__":
    x, sr = sf.read(sys.argv[2])
    t = time.time(); s, c = curve(x[: 4 * sr]); print(len(s), time.time() - t, s[:20].round(2), c[:20].round(2))
