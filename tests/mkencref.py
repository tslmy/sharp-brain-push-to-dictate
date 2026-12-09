"""Write float32 Hugging Face encoder outputs (<clip>.enc) next to every wav in a
directory, for encsnr.py.

usage: mkencref.py <hf-model-dir-or-id> <clips-dir>      (needs torch, transformers, soundfile)
"""
import glob, os, sys
import numpy as np
import soundfile as sf
import torch
from transformers import MoonshineForConditionalGeneration

mid, cdir = sys.argv[1:3]
m = MoonshineForConditionalGeneration.from_pretrained(mid).eval()
for f in sorted(glob.glob(os.path.join(cdir, "*.wav"))):
    a, sr = sf.read(f, dtype="int16")
    assert sr == 16000 and a.ndim == 1, f + ": need 16 kHz mono"
    with torch.no_grad():
        h = m.model.encoder(torch.tensor(a.astype(np.float32) / 32768.0)[None]).last_hidden_state[0]
    h.numpy().astype("<f4").tofile(f[:-4] + ".enc")
    print(f, tuple(h.shape))
