import os, time, torch, numpy as np
torch.set_num_threads(2)
from transformers import Wav2Vec2Model
t=time.time()
m = Wav2Vec2Model.from_pretrained("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", cache_dir=os.environ["HF_HOME"]+"/hub").eval()
m.encoder.layers = m.encoder.layers[:12]
print("load", time.time()-t, m.config.num_hidden_layers, m.config.do_stable_layer_norm)
x = torch.randn(4, 32000)
with torch.inference_mode():
    t=time.time(); o = m(x, output_hidden_states=True); print("4x2s", time.time()-t, len(o.hidden_states), o.extract_features.shape, o.hidden_states[0].shape)
