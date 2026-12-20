import time, torch, soundfile as sf, numpy as np, librosa
from transformers import EncodecModel, MimiModel
torch.set_num_threads(2)
w='/data/work/longvnm/local/VoiceAudit_longvnm/data_labels/v6/p4_xoakhop_mophong/xoa_loi/p4xk_xoa_loi_00000.wav'
x,sr=sf.read(w); print(sr,len(x)/sr)
m=EncodecModel.from_pretrained('facebook/encodec_24khz').eval()
x24=librosa.resample(x.astype(np.float32),orig_sr=sr,target_sr=24000)
t=time.time()
with torch.no_grad():
    v=torch.tensor(x24)[None,None]
    e=m.encode(v,bandwidth=6.0); print(e.audio_codes.shape)
    y=m.decode(e.audio_codes,e.audio_scales)[0]; print(y.shape)
print('encodec rtf',(time.time()-t)/(len(x)/sr))
mm=MimiModel.from_pretrained('kyutai/mimi').eval()
t=time.time()
with torch.no_grad():
    e=mm.encode(torch.tensor(x24)[None,None],num_quantizers=8); print(e.audio_codes.shape)
    y=mm.decode(e.audio_codes)[0]; print(y.shape)
print('mimi rtf',(time.time()-t)/(len(x)/sr))
