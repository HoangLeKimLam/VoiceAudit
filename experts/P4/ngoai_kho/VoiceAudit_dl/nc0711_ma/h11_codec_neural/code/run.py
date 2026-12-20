# h11 tham do: phan du tai tao EnCodec 24k + bat ngo token tai moi noi khop dang song (p4_xoakhop_mophong) vs bien VAD tep that.
# Ghi cache npz vao scratchpad/out; khong ghi gi vao kho.
import json, os, sys, time
import numpy as np, soundfile as sf, librosa, torch
from transformers import EncodecModel

torch.set_num_threads(2)
R = '/data/work/longvnm/local/VoiceAudit_longvnm'
V4 = R + '/data_labels/realistic_v4'
OUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/out'
os.makedirs(OUT, exist_ok=True)
N_PER_KIND, BUDGET = int(sys.argv[1]), float(sys.argv[2])   # so tep sua / kieu, gioi han giay

xk = json.load(open(R + '/data_labels/v6/p4_xoakhop_mophong/manifest.json'))
host = {}
for s in ('natvi', 'naten'):
    for e in json.load(open(f'{R}/data_labels/v6/{s}/manifest.json')):
        if e['kind'] == 'nguyen_ban':
            host[e['id']] = e
rng = np.random.default_rng(0)
pick = []
for k in ('xoa_loi', 'ghep_thay', 'ghep_chen'):
    c = [e for e in xk if e['kind'] == k and e['meta']['host_file'] in host]
    pick += [c[i] for i in rng.permutation(len(c))[:N_PER_KIND]]
jobs = []
for e in pick:
    jobs += [(e['id'], e['wav']), (e['meta']['host_file'], host[e['meta']['host_file']]['wav'])]
json.dump([e['id'] for e in pick], open(OUT + '/pick.json', 'w'))

m = EncodecModel.from_pretrained('facebook/encodec_24khz').eval()
MEL = librosa.filters.mel(sr=24000, n_fft=1024, n_mels=80)
hb = librosa.mel_frequencies(80, fmax=12000) > 3400


def lmel(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=320, center=True)) ** 2
    return np.log10(MEL @ S + 1e-7)


t0 = time.time(); aud = 0.0
for i, (fid, w) in enumerate(jobs):
    p = f'{OUT}/{fid}.npz'
    if os.path.exists(p):
        continue
    if time.time() - t0 > BUDGET:
        print('het ngan sach', i, len(jobs)); break
    x, sr = sf.read(os.path.normpath(os.path.join(V4, w)), dtype='float32')
    if x.ndim > 1: x = x.mean(1)
    x24 = librosa.resample(x, orig_sr=sr, target_sr=24000)
    with torch.no_grad():
        v = torch.tensor(x24)[None, None]
        z = m.encoder(v)                                        # (1,128,T) latent 75 Hz
        codes = m.quantizer.encode(z, bandwidth=6.0)            # (8,1,T)
        zq2 = m.quantizer.decode(codes[:2]); zq8 = m.quantizer.decode(codes)
        y2 = m.decoder(zq2)[0, 0].numpy()   # ponytail: chi giai ma 1,5 kbps (6 kbps gap doi thoi gian)
    L = lmel(x24); n = L.shape[1]
    r2 = np.abs(L - lmel(y2[:len(x24)])[:, :n])
    zn = z[0].numpy(); T = zn.shape[1]
    q2 = np.linalg.norm(zn - zq2[0].numpy(), axis=0) / (np.linalg.norm(zn, axis=0) + 1e-6)
    q8 = np.linalg.norm(zn - zq8[0].numpy(), axis=0) / (np.linalg.norm(zn, axis=0) + 1e-6)
    flux = np.r_[0, np.abs(np.diff(L[hb], axis=1)).mean(0)]       # moc DSP don gian: flux bang cao
    np.savez_compressed(p, r2=r2.mean(0), r2h=r2[hb].mean(0), q2=q2, q8=q8,
                        flux=flux, en=L.mean(0), codes=codes[:, 0].numpy().astype(np.int16), dur=len(x) / sr)
    aud += len(x) / sr
    if i % 20 == 0:
        print(i, len(jobs), f'{time.time()-t0:.0f}s rtf={(time.time()-t0)/max(aud,1e-6):.3f}', flush=True)
print('xong', f'{time.time()-t0:.0f}s audio={aud:.0f}s rtf={(time.time()-t0)/max(aud,1e-6):.3f}')
